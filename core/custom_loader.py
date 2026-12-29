
from pathlib import Path
from typing import Iterator

from langchain_community.document_loaders import (
    CSVLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.file_utils.filetype import FileType, detect_filetype
from loguru import logger


class MyCustomLoader(BaseLoader):
    """
    统一文档加载器。

    职责：
    1. 识别文档类型并选择对应的 LangChain Loader。
    2. 加载原始文档。
    3. 对文档进行递归切分。
    4. 统一每个文本块的 metadata。

    支持：CSV、TXT、DOC、DOCX、PDF、MD。
    """

    file_type = {
        FileType.CSV: (CSVLoader, {"autodetect_encoding": True}),
        FileType.TXT: (TextLoader, {"autodetect_encoding": True}),
        FileType.DOC: (UnstructuredWordDocumentLoader, {}),
        FileType.DOCX: (UnstructuredWordDocumentLoader, {}),
        FileType.PDF: (PyPDFLoader, {}),
        FileType.MD: (UnstructuredMarkdownLoader, {}),
    }

    def __init__(
        self,
        file_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 200,
    ):
        self.file_path = Path(file_path).expanduser().resolve()

        # 1. 基础文件校验
        if not self.file_path.exists():
            raise FileNotFoundError(f"知识库文件不存在：{self.file_path}")

        if not self.file_path.is_file():
            raise ValueError(f"指定路径不是文件：{self.file_path}")

        if self.file_path.stat().st_size == 0:
            raise ValueError(f"文件内容为空：{self.file_path}")

        # 2. 校验切块参数
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap 必须大于等于 0，且小于 chunk_size"
            )

        # 3. 识别文件类型
        try:
            detected_type = detect_filetype(str(self.file_path))
        except Exception as exc:
            raise ValueError(
                f"无法识别文件类型：{self.file_path.name}"
            ) from exc

        loader_config = self.file_type.get(detected_type)

        if loader_config is None:
            raise ValueError(
                f"暂不支持该文件类型：{detected_type}，"
                f"文件名称：{self.file_path.name}"
            )

        loader_class, loader_params = loader_config

        logger.info(
            f"加载文件：{self.file_path.name}，"
            f"使用加载器：{loader_class.__name__}"
        )

        self.loader: BaseLoader = loader_class(
            str(self.file_path),
            **loader_params,
        )

        # 4. 初始化文本切分器
        self.text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def lazy_load(self) -> Iterator[Document]:
        """
        加载原始文档并逐个产出切分后的 Document。

        保留原始 Loader 的 metadata，例如 PDF 页码。
        """
        try:
            raw_documents = self.loader.load()

            if not raw_documents:
                raise ValueError(
                    f"未能从文件中提取有效文档：{self.file_path.name}"
                )

            chunks = self.text_splitter.split_documents(raw_documents)

            if not chunks:
                raise ValueError(
                    f"文档切分后没有有效文本块：{self.file_path.name}"
                )

            file_name = self.file_path.name
            file_suffix = self.file_path.suffix.lower().lstrip(".")

            for chunk_index, document in enumerate(chunks):
                # 复制 metadata，避免直接修改原始文档的 metadata
                metadata = dict(document.metadata or {})

                # 统一来源字段，供 SQLRecordManager 索引管理使用
                metadata.update({
                    "source": str(self.file_path),
                    "file_name": file_name,
                    "file_type": file_suffix,
                    "chunk_index": chunk_index,
                })

                # PDF Loader 通常会提供 page 字段，这里保留原始页码
                yield Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )

            logger.info(
                f"文档加载完成：{file_name}，"
                f"切分数量：{len(chunks)}"
            )

        except Exception:
            logger.exception(
                f"文档加载或切分失败：{self.file_path.name}"
            )
            raise
