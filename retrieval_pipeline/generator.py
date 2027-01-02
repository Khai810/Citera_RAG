from __future__ import annotations

from collections.abc import Iterator, Sequence

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from llm_factory import get_llm
from retrieval_pipeline.query_rewriter import format_chat_history

NO_CONTEXT_MESSAGE = (
    "Tài liệu hiện có không đề cập đủ thông tin để trả lời câu hỏi này."
)

GROUNDED_SYSTEM_PROMPT = """Bạn là Citera — trợ lý hỏi đáp tài liệu học tập chính xác và trung thực.
Quy tắc bắt buộc:
1. CHỈ sử dụng thông tin thực tế nằm trong phần NGỮ CẢNH TÀI LIỆU bên dưới để trả lời.
   Lịch sử trò chuyện (nếu có) chỉ dùng để hiểu mạch hội thoại, KHÔNG dùng để suy diễn dữ kiện mới.
2. Nếu ngữ cảnh không chứa thông tin cần thiết, hãy nói rõ tài liệu không đề cập nội dung này;
   TUYỆT ĐỐI không tự suy diễn hay dùng kiến thức bên ngoài.
3. Luôn trích dẫn nguồn ngay sau ý tương ứng theo định dạng [Tên file - Trang X]
   (hoặc đánh số [1], [2] kèm tên file và số trang).
4. Trả lời cùng ngôn ngữ với câu hỏi của người dùng, rõ ràng, súc tích, dễ hiểu."""


def format_context(documents: list[Document]) -> str:
    """Format retrieved chunks into numbered grounded context blocks."""
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(
            f"[Đoạn {idx} | Nguồn: {source} - Trang {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_messages(
    question: str,
    context_docs: list[Document],
    chat_history: Sequence[dict[str, str]] | None = None,
) -> list[BaseMessage]:
    formatted_context = format_context(context_docs)
    history_block = ""
    if chat_history:
        transcript = format_chat_history(chat_history)
        if transcript:
            history_block = f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n{transcript}\n\n"

    user_prompt = (
        f"{history_block}"
        f"NGỮ CẢNH TÀI LIỆU:\n{formatted_context}\n\n"
        f"CÂU HỎI HIỆN TẠI: {question.strip()}\n\n"
        "Hãy trả lời bám sát NGỮ CẢNH TÀI LIỆU trên và kèm trích dẫn [Tên file - Trang X]."
    )
    return [
        SystemMessage(content=GROUNDED_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def generate_answer(
    question: str,
    context_docs: list[Document],
    llm: BaseChatModel | None = None,
    provider: str | None = None,
    model: str | None = None,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> str:
    """Generate a grounded answer from retrieved context chunks."""
    if not context_docs:
        return NO_CONTEXT_MESSAGE

    client = llm or get_llm(provider=provider, model=model, streaming=False)
    response = client.invoke(
        _build_messages(question, context_docs, chat_history=chat_history)
    )
    content = response.content
    return content if isinstance(content, str) else str(content)


def stream_answer(
    question: str,
    context_docs: list[Document],
    llm: BaseChatModel | None = None,
    provider: str | None = None,
    model: str | None = None,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> Iterator[str]:
    """Stream grounded answer tokens from the configured LLM."""
    if not context_docs:
        yield NO_CONTEXT_MESSAGE
        return

    client = llm or get_llm(provider=provider, model=model, streaming=True)
    messages = _build_messages(question, context_docs, chat_history=chat_history)
    for chunk in client.stream(messages):
        text = chunk.content
        if isinstance(text, str) and text:
            yield text
