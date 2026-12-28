from __future__ import annotations

from collections.abc import Iterator

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from llm_factory import get_llm

NO_CONTEXT_MESSAGE = (
    "Tài liệu hiện có không đề cập đủ thông tin để trả lời câu hỏi này."
)

GROUNDED_SYSTEM_PROMPT = """Bạn là Citera — trợ lý hỏi đáp tài liệu học tập chính xác và trung thực.
Quy tắc bắt buộc:
1. CHỈ sử dụng thông tin nằm trong phần NGỮ CẢNH TÀI LIỆU bên dưới để trả lời.
2. Nếu ngữ cảnh không chứa thông tin cần thiết, hãy nói rõ tài liệu không đề cập nội dung này;
   TUYỆT ĐỐI không tự suy diễn hay dùng kiến thức bên ngoài.
3. Luôn trích dẫn nguồn ngay sau ý tương ứng theo định dạng [Tên file - Trang X].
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


def _build_messages(question: str, context_docs: list[Document]) -> list[BaseMessage]:
    formatted_context = format_context(context_docs)
    user_prompt = (
        f"NGỮ CẢNH TÀI LIỆU:\n{formatted_context}\n\n"
        f"CÂU HỎI: {question.strip()}\n\n"
        "Hãy trả lời bám sát ngữ cảnh trên và kèm trích dẫn [Tên file - Trang X]."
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
) -> str:
    """Generate a grounded answer from retrieved context chunks."""
    if not context_docs:
        return NO_CONTEXT_MESSAGE

    client = llm or get_llm(provider=provider, model=model, streaming=False)
    response = client.invoke(_build_messages(question, context_docs))
    content = response.content
    return content if isinstance(content, str) else str(content)


def stream_answer(
    question: str,
    context_docs: list[Document],
    llm: BaseChatModel | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """Stream grounded answer tokens from the configured LLM."""
    if not context_docs:
        yield NO_CONTEXT_MESSAGE
        return

    client = llm or get_llm(provider=provider, model=model, streaming=True)
    for chunk in client.stream(_build_messages(question, context_docs)):
        text = chunk.content
        if isinstance(text, str) and text:
            yield text
