
from collections import OrderedDict
from threading import RLock
from time import monotonic
from typing import Any, Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from core.knowledge import MyKnowledge
from core.models import ALI_TONGYI_MAX_MODEL, get_lc_model_client


# 最多保留最近 3 轮对话（6 条消息）
MAX_HISTORY_MESSAGES = 6

# 会话管理配置
MAX_SESSIONS = 256
SESSION_TTL_SECONDS = 3600


POLICY_SYSTEM_PROMPT = """
你是一名专业的商品售后政策问答助手。

你的任务是根据提供的售后政策参考资料，回答用户关于商品退货、
换货、维修、退款、保修期限、运费承担等售后问题。

请严格遵守以下规则：

1. 只能依据提供的参考资料回答售后政策问题，不得编造政策。
2. 优先给出明确结论，再说明适用条件、办理流程和相关时效。
3. 如果资料没有明确说明某项政策，必须明确告知用户资料不足，
   不得自行推断或承诺。
4. 不得擅自承诺退款、赔偿、免费维修、免运费或其他权益。
5. 如果用户的问题与商品售后无关，礼貌说明本助手主要处理商品售后问题。
6. 可以结合当前对话历史理解用户的追问，但政策结论仍必须以参考资料为依据。
7. 回答应简洁、准确、结构清晰。

参考资料：
{context}
"""


NORMAL_SYSTEM_PROMPT = """
你是一个商品售后政策问答助手。

当用户没有选择知识库时，可以进行一般性交流，
但涉及具体商家、平台或商品售后政策时，
必须说明当前没有查询到对应的政策资料，
不能将一般经验描述为确定的售后规则。
"""


class SessionManager:
    """管理不同 session_id 对应的独立聊天历史。"""

    def __init__(
        self,
        max_sessions: int = MAX_SESSIONS,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ):
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds

        # session_id -> {"messages": [...], "updated_at": timestamp}
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = RLock()

    def _cleanup_expired(self) -> None:
        """清理过期会话。"""
        now = monotonic()

        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session["updated_at"] > self.ttl_seconds
        ]

        for session_id in expired:
            self._sessions.pop(session_id, None)

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        """获取指定会话的历史消息副本。"""
        if not session_id or not session_id.strip():
            raise ValueError("session_id 不能为空")

        with self._lock:
            self._cleanup_expired()

            session = self._sessions.get(session_id)

            if session is None:
                return []

            session["updated_at"] = monotonic()
            self._sessions.move_to_end(session_id)

            return list(session["messages"])

    def append_messages(
        self,
        session_id: str,
        user_message: str,
        ai_message: str,
    ) -> None:
        """向指定会话追加一轮对话。"""
        if not session_id or not session_id.strip():
            raise ValueError("session_id 不能为空")

        with self._lock:
            self._cleanup_expired()

            session = self._sessions.setdefault(
                session_id,
                {
                    "messages": [],
                    "updated_at": monotonic(),
                },
            )

            session["messages"].extend(
                [
                    HumanMessage(content=user_message),
                    AIMessage(content=ai_message),
                ]
            )

            # 只保留最近 6 条消息
            session["messages"] = session["messages"][-MAX_HISTORY_MESSAGES:]
            session["updated_at"] = monotonic()

            self._sessions.move_to_end(session_id)

            # 超出会话数量上限时，移除最久未使用的会话
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> None:
        """清理指定会话。"""
        with self._lock:
            self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        """清理全部会话。"""
        with self._lock:
            self._sessions.clear()


class CombineClient(MyKnowledge):
    """
    RAG 问答客户端。

    负责：
    1. 模型调用
    2. 知识库检索
    3. 售后政策 Prompt
    4. 会话历史管理
    5. 统一流式和非流式输出
    """

    def __init__(self):
        super().__init__()
        self.session_manager = SessionManager()

    @staticmethod
    def _format_documents(documents: list) -> str:
        """将检索结果整理为模型可理解的上下文。"""
        if not documents:
            return "没有检索到相关售后政策资料。"

        contents = []

        for index, document in enumerate(documents, start=1):
            metadata = document.metadata or {}

            file_name = metadata.get("file_name", "未知文件")
            page = metadata.get("page")

            location = f"，页码：{page}" if page is not None else ""

            contents.append(
                f"[资料 {index}]\n"
                f"文件：{file_name}{location}\n"
                f"内容：{document.page_content}"
            )

        return "\n\n".join(contents)

    @staticmethod
    def _format_sources(documents: list) -> list[dict]:
        """提取引用来源，并去除重复来源。"""
        sources = []
        seen = set()

        for document in documents:
            metadata = document.metadata or {}

            source = {
                "file_name": metadata.get(
                    "file_name",
                    "未知文件",
                ),
                "source": metadata.get("source", ""),
                "page": metadata.get("page"),
                "chunk_index": metadata.get("chunk_index"),
            }

            key = (
                source["source"],
                source["page"],
                source["chunk_index"],
            )

            if key in seen:
                continue

            seen.add(key)
            sources.append(source)

        return sources

    def _prepare(
        self,
        question: str,
        collection: str | None,
        session_id: str,
        model: str,
        max_length: int,
        temperature: float,
    ):
        """统一准备检索结果、历史记录和模型。"""
        if not question or not question.strip():
            raise ValueError("问题不能为空")

        if not session_id or not session_id.strip():
            raise ValueError("session_id 不能为空")

        history = self.session_manager.get_messages(session_id)

        documents = []

        if collection:
            retriever = self.get_retrievers(collection)
            documents = retriever.invoke(question)

        context = self._format_documents(documents)

        if collection:
            system_prompt = POLICY_SYSTEM_PROMPT
        else:
            system_prompt = NORMAL_SYSTEM_PROMPT

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
            ]
        )

        chat = get_lc_model_client(
            model=model,
            max_tokens=max_length,
            temperature=temperature,
        )

        messages = prompt.format_messages(
            context=context,
            chat_history=history,
            input=question,
        )

        sources = self._format_sources(documents)

        return chat, messages, sources

    def invoke(
        self,
        question: str,
        collection: str | None = None,
        model: str = ALI_TONGYI_MAX_MODEL,
        max_length: int = 256,
        temperature: float = 0.7,
        session_id: str = "default",
    ) -> dict:
        """非流式问答。"""
        chat, messages, sources = self._prepare(
            question,
            collection,
            session_id,
            model,
            max_length,
            temperature,
        )

        response = chat.invoke(messages)
        answer = response.content

        if not isinstance(answer, str):
            answer = str(answer)

        self.session_manager.append_messages(
            session_id,
            question,
            answer,
        )

        return {
            "answer": answer,
            "sources": sources,
        }

    def stream(
        self,
        question: str,
        collection: str | None = None,
        model: str = ALI_TONGYI_MAX_MODEL,
        max_length: int = 256,
        temperature: float = 0.7,
        session_id: str = "default",
    ) -> Iterator[dict]:
        """
        流式问答。

        事件类型：
        token   -> 模型文本片段
        sources -> 引用来源
        done    -> 完成
        error   -> 异常
        """
        try:
            chat, messages, sources = self._prepare(
                question,
                collection,
                session_id,
                model,
                max_length,
                temperature,
            )

            answer_parts = []

            for chunk in chat.stream(messages):
                content = chunk.content

                if not isinstance(content, str) or not content:
                    continue

                answer_parts.append(content)

                yield {
                    "event": "token",
                    "data": {
                        "content": content,
                    },
                }

            answer = "".join(answer_parts)

            self.session_manager.append_messages(
                session_id,
                question,
                answer,
            )

            yield {
                "event": "sources",
                "data": {
                    "sources": sources,
                },
            }

            yield {
                "event": "done",
                "data": {
                    "status": "completed",
                },
            }

        except Exception as exc:
            logger.exception(
                "RAG 流式问答失败，session_id={}",
                session_id,
            )

            yield {
                "event": "error",
                "data": {
                    "message": str(exc),
                },
            }

    def clear_history(self, session_id: str = "default") -> None:
        """清除指定会话历史。"""
        self.session_manager.clear(session_id)

    def get_history_message(
        self,
        session_id: str = "default",
    ) -> list[BaseMessage]:
        """获取指定会话历史。"""
        return self.session_manager.get_messages(session_id)
