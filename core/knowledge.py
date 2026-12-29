
import hashlib
import os
import shutil
from pathlib import Path
from threading import RLock
from typing import Optional

from langchain_classic.indexes import SQLRecordManager
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    RePhraseQueryRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import LLMChainFilter
from langchain_classic.schema import retriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.document_loaders import BaseLoader
from langchain_core.embeddings import Embeddings
from langchain_core.indexing import index
from loguru import logger

from core.custom_loader import MyCustomLoader
from core.models import (
    get_lc_model_client,
    get_ali_embeddings,
    get_ali_rerank,
)


# 路径统一基于当前项目运行目录

BASE_DIR = Path(__file__).resolve().parent.parent

KNOWLEDGE_DIR = BASE_DIR / "data" / "knowledge"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
RECORD_DB_PATH = BASE_DIR / "db" / "record_manager_cache.db"

# 默认开启低成本模式：
# True：混合检索 + Rerank
# False：查询改写 + LLM 过滤 + Rerank
FAST_MODE = os.getenv(
    "RAG_POLICY_FAST_MODE", "true"
).strip().lower() in {"1", "true", "yes", "on"}


class MyKnowledge:
    """
    知识库管理模块。

    负责：
    1. 保存上传的知识库文件。
    2. 获取知识库文件列表。
    3. 按需创建文档索引。
    4. 构建和缓存混合检索器。
    5. 根据配置构建最终检索器。

    不负责：
    - HTTP 请求处理
    - Gradio UI 更新
    - LLM 最终回答生成
    """

    def __init__(self):
        # 模型延迟初始化，避免 import 时调用模型服务
        self._embeddings: Optional[Embeddings] = None
        self._llm = None
        self._final_retrievers = {}

        # 实例级缓存，避免多个实例共享状态
        self._retrievers = {}
        self._lock = RLock()

        KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        RECORD_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    @property
    def embeddings(self) -> Embeddings:
        """按需初始化 Embedding 模型。"""
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    self._embeddings = get_ali_embeddings()
                    logger.info("Embedding 模型初始化完成")

        return self._embeddings

    @property
    def llm(self):
        """按需初始化 LLM 客户端。"""
        if self._llm is None:
            with self._lock:
                if self._llm is None:
                    self._llm = get_lc_model_client()
                    logger.info("知识库检索 LLM 初始化完成")

        return self._llm

    def upload_knowledge(self, temp_file: str) -> str:
        """
        保存上传文件到知识库目录。

        参数：
            temp_file：上传文件的临时路径。

        返回：
            保存后的文件名。

        注意：
            本方法只负责保存文件，不立即执行向量索引。
            索引在首次获取该知识库检索器时按需创建。
        """
        if not temp_file:
            raise ValueError("上传文件路径不能为空")

        source_path = Path(temp_file).expanduser().resolve()

        if not source_path.exists() or not source_path.is_file():
            raise FileNotFoundError(f"上传文件不存在：{source_path}")

        if source_path.stat().st_size == 0:
            raise ValueError("不能上传空文件")

        # 只取文件名，不允许调用方控制目标目录
        file_name = source_path.name

        if file_name in {"", ".", ".."}:
            raise ValueError("无效的文件名")

        target_path = (KNOWLEDGE_DIR / file_name).resolve()

        # 防止目标路径逃逸出知识库目录
        if target_path.parent != KNOWLEDGE_DIR.resolve():
            raise ValueError("非法的上传文件路径")

        with self._lock:
            if target_path.exists():
                raise FileExistsError(
                    f"知识库中已存在同名文件：{file_name}"
                )

            shutil.copy2(source_path, target_path)

            logger.info(f"知识库文件保存成功：{file_name}")

        return file_name

    def load_knowledge(self) -> list[str]:
        """
        获取知识库文件列表。

        这里只扫描文件，不创建索引、不调用模型。
        """
        KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)

        files = sorted(
            file.name
            for file in KNOWLEDGE_DIR.iterdir()
            if file.is_file()
        )

        logger.info(f"当前知识库文件列表：{files}")

        return files

    def get_retrievers(self, collection: str):
        """
        获取指定知识库的最终检索器。

        首次调用时创建索引和检索器；
        后续调用优先使用缓存。
        """
        if not collection:
            return None

        # 防止传入路径形式的知识库名称
        if Path(collection).name != collection:
            raise ValueError("知识库名称不合法")

        file_path = KNOWLEDGE_DIR / collection

        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(
                f"知识库文件不存在：{collection}"
            )

        collection_name = get_md5(collection)

        cache_key = (collection_name, FAST_MODE)

        with self._lock:
            if cache_key in self._final_retrievers:
                return self._final_retrievers[cache_key]

            if FAST_MODE:
                logger.info("当前使用低成本检索模式")
                final_retriever = ContextualCompressionRetriever(
                    base_compressor=get_ali_rerank(top_n=3),
                    base_retriever=retriever,
                )
            else:
                logger.info("当前使用完整检索模式")

                compression_retriever = ContextualCompressionRetriever(
                    base_compressor=LLMChainFilter.from_llm(self.llm),
                    base_retriever=RePhraseQueryRetriever.from_llm(
                        retriever,
                        self.llm,
                    ),
                )

                final_retriever = ContextualCompressionRetriever(
                    base_compressor=get_ali_rerank(top_n=3),
                    base_retriever=compression_retriever,
                )

            self._final_retrievers[cache_key] = final_retriever
            return final_retriever


def create_indexes(
    collection_name: str,
    loader: BaseLoader,
    embedding_function: Optional[Embeddings] = None,
):
    """
    创建 Chroma 向量索引和 BM25 检索器。

    使用 SQLRecordManager 管理文档索引状态，
    避免重复写入相同文档。
    """
    if not collection_name:
        raise ValueError("collection_name 不能为空")

    if embedding_function is None:
        embedding_function = get_ali_embeddings()

    db = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=str(CHROMA_DIR / collection_name),
    )

    record_manager = SQLRecordManager(
        f"chromadb/{collection_name}",
        db_url=f"sqlite:///{RECORD_DB_PATH.as_posix()}",
    )

    record_manager.create_schema()

    logger.info(f"开始加载并切分知识库：{collection_name}")

    documents = loader.load()

    if not documents:
        raise ValueError(
            f"知识库没有可索引的文本内容：{collection_name}"
        )

    logger.info(f"文档切分数量：{len(documents)}")

    # source 字段用于标识文档来源
    index_result = index(
        documents,
        record_manager,
        db,
        cleanup="full",
        source_id_key="source",
    )

    logger.info(f"文档索引结果：{index_result}")

    # 向量检索：擅长语义匹配
    vector_retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    # BM25 检索：擅长关键词匹配
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 3

    # 融合稀疏检索和稠密检索
    ensemble_retriever = EnsembleRetriever(
        retrievers=[
            vector_retriever,
            bm25_retriever,
        ]
    )

    logger.info(
        f"混合检索器创建完成：{collection_name}"
    )

    return ensemble_retriever


def get_md5(input_string: str) -> str:
    """
    根据知识库文件名生成固定长度的集合标识。
    """
    return hashlib.md5(
        input_string.encode("utf-8")
    ).hexdigest()

