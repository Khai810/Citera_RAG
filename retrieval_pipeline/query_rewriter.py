from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from llm_factory import get_llm

_PREFIX_CLEAN_RE = re.compile(
    r"^(?:câu hỏi độc lập|câu hỏi viết lại|câu hỏi tìm kiếm|"
    r"standalone question|standalone query|rewritten query|search query)\s*[:\-]\s*",
    flags=re.IGNORECASE,
)

QUERY_REWRITE_SYSTEM_PROMPT = """Bạn là bộ viết lại câu hỏi truy xuất tài liệu (Query Rewriter).
Nhiệm vụ: Dựa vào LỊCH SỬ HỘI THOẠI và CÂU HỎI MỚI của người dùng, hãy viết lại câu hỏi mới
thành MỘT câu hỏi độc lập, đầy đủ chủ ngữ và ngữ cảnh để đem đi tìm kiếm tài liệu.

Quy tắc bắt buộc:
1. Thay thế các đại từ mơ hồ ("nó", "cái đó", "mô hình trên", "phương pháp này", "it", "that"...)
   bằng đúng tên thực thể, thuật ngữ, mã hiệu hoặc chủ đề đang nói tới trong lịch sử.
2. Nếu câu hỏi mới ĐÃ rõ nghĩa độc lập hoặc chuyển sang chủ đề hoàn toàn khác,
   hãy giữ nguyên câu hỏi mới.
3. KHÔNG tự trả lời câu hỏi, KHÔNG bịa thêm thông tin không có trong hội thoại.
4. Giữ nguyên ngôn ngữ của câu hỏi mới.
5. CHỈ xuất ra duy nhất câu hỏi sau khi viết lại trên 1 dòng, không giải thích,
   không đặt trong dấu ngoặc kép."""


@dataclass(frozen=True)
class QueryRewriteResult:
    original_query: str
    standalone_query: str
    was_rewritten: bool
    latency_ms: float


@dataclass
class ConversationMemory:
    """Sliding-window conversational buffer storing the last `max_messages` turns."""

    max_messages: int = field(default_factory=lambda: settings.memory_window)
    _messages: list[dict[str, str]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self._messages) == 0

    def __len__(self) -> int:
        return len(self._messages)

    def add_user_message(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        self._messages.append({"role": "user", "content": cleaned})
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        self._messages.append({"role": "assistant", "content": cleaned})
        self._trim()

    def add_turn(self, question: str, answer: str) -> None:
        """Append one completed (user, assistant) exchange and trim to window."""
        self.add_user_message(question)
        self.add_assistant_message(answer)

    def recent_messages(self, limit: int | None = None) -> list[dict[str, str]]:
        cap = max(0, limit if limit is not None else self.max_messages)
        if cap == 0:
            return []
        return list(self._messages[-cap:])

    def clear(self) -> None:
        self._messages.clear()

    def _trim(self) -> None:
        cap = max(1, self.max_messages)
        if len(self._messages) > cap:
            self._messages = self._messages[-cap:]


def format_chat_history(
    chat_history: Sequence[dict[str, str]],
    max_messages: int | None = None,
    max_chars_per_msg: int = 400,
) -> str:
    """Format recent chat history messages into a compact transcript."""
    cap = max(1, max_messages if max_messages is not None else settings.memory_window)
    recent = list(chat_history)[-cap:]
    lines: list[str] = []

    for msg in recent:
        role = str(msg.get("role", "user")).strip().lower()
        content = " ".join(str(msg.get("content", "")).split())
        if not content:
            continue
        if len(content) > max_chars_per_msg:
            content = content[:max_chars_per_msg].rstrip() + "..."
        speaker = "Người dùng" if role in {"user", "human"} else "Trợ lý"
        lines.append(f"{speaker}: {content}")

    return "\n".join(lines)


def _clean_rewritten_query(raw_output: str, fallback: str) -> str:
    lines = [ln.strip() for ln in raw_output.strip().splitlines() if ln.strip()]
    if not lines:
        return fallback

    candidate = _PREFIX_CLEAN_RE.sub("", lines[0]).strip()
    candidate = candidate.strip("\"'`“”‘’").strip()
    candidate = _PREFIX_CLEAN_RE.sub("", candidate).strip()
    return candidate if candidate else fallback


def rewrite_query(
    question: str,
    chat_history: Sequence[dict[str, str]] | None = None,
    llm: BaseChatModel | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_messages: int | None = None,
) -> QueryRewriteResult:
    """Rewrite a follow-up question into a standalone query; skip on first turn."""
    cleaned_q = question.strip()
    if not cleaned_q or not chat_history:
        return QueryRewriteResult(
            original_query=cleaned_q,
            standalone_query=cleaned_q,
            was_rewritten=False,
            latency_ms=0.0,
        )

    formatted_history = format_chat_history(
        chat_history, max_messages=max_messages, max_chars_per_msg=400
    )
    if not formatted_history:
        return QueryRewriteResult(
            original_query=cleaned_q,
            standalone_query=cleaned_q,
            was_rewritten=False,
            latency_ms=0.0,
        )

    t0 = time.perf_counter()
    effective_model = model or (settings.rewrite_model or None)

    try:
        client = llm or get_llm(
            provider=provider,
            model=effective_model,
            temperature=0.0,
            streaming=False,
        )
        user_prompt = (
            f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n{formatted_history}\n\n"
            f"CÂU HỎI MỚI: {cleaned_q}\n\n"
            "CÂU HỎI ĐỘC LẬP:"
        )
        response = client.invoke(
            [
                SystemMessage(content=QUERY_REWRITE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        raw_text = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        standalone = _clean_rewritten_query(raw_text, fallback=cleaned_q)
    except Exception:
        standalone = cleaned_q

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    changed = standalone.lower() != cleaned_q.lower()

    return QueryRewriteResult(
        original_query=cleaned_q,
        standalone_query=standalone,
        was_rewritten=changed,
        latency_ms=elapsed_ms,
    )
