
import os

from langchain_community.document_compressors import DashScopeRerank
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_openai import ChatOpenAI


ALI_TONGYI_API_KEY_OS_VAR_NAME = "DASHSCOPE_API_KEY"

ALI_TONGYI_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

ALI_TONGYI_MAX_MODEL = "qwen-max"
ALI_TONGYI_DEEPSEEK_R1 = "deepseek-r1"
ALI_TONGYI_DEEPSEEK_V3 = "deepseek-v3"
ALI_TONGYI_REASONER_MODEL = "qvq-max-latest"

ALI_TONGYI_EMBEDDING_MODEL = "text-embedding-v3"
ALI_TONGYI_RERANK_MODEL = "gte-rerank-v2"


def get_api_key() -> str:
    """在调用时读取 API Key，避免模块导入时提前固定配置。"""
    api_key = os.getenv(ALI_TONGYI_API_KEY_OS_VAR_NAME)

    if not api_key:
        raise ValueError(
            f"环境变量 {ALI_TONGYI_API_KEY_OS_VAR_NAME} 未配置"
        )

    return api_key


def get_lc_model_client(
    api_key: str | None = None,
    base_url: str = ALI_TONGYI_URL,
    model: str = ALI_TONGYI_MAX_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 8000,
    verbose: bool = False,
    debug: bool = False,
):
    """创建 LangChain ChatOpenAI 模型客户端。"""
    resolved_api_key = api_key or get_api_key()

    if verbose:
        print(
            f"模型平台：{base_url}，"
            f"模型：{model}，"
            f"温度：{temperature}"
        )

    # 不输出 API Key，避免敏感凭证进入日志
    if debug:
        print(
            f"模型调试信息：model={model}, "
            f"temperature={temperature}, "
            f"max_tokens={max_tokens}"
        )

    return ChatOpenAI(
        api_key=resolved_api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_ali_embeddings():
    """创建 DashScope Embedding 模型。"""
    return DashScopeEmbeddings(
        model=ALI_TONGYI_EMBEDDING_MODEL,
        dashscope_api_key=get_api_key(),
    )


def get_ali_rerank(top_n: int = 10):
    """创建 DashScope Rerank 模型。"""
    return DashScopeRerank(
        model=ALI_TONGYI_RERANK_MODEL,
        dashscope_api_key=get_api_key(),
        top_n=top_n,
    )
