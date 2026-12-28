from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings


def _make_chunk_id(source: str, page: int, chunk_index: int, content: str) -> str:
    digest = hashlib.sha256(
        f"{source}:{page}:{chunk_index}:{content}".encode("utf-8")
    ).hexdigest()
    return f"{source}-p{page}-c{chunk_index}-{digest[:12]}"


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split documents into overlapping text chunks with deterministic chunk IDs."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=(
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        ),
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_documents(documents)
    chunks: list[Document] = []

    for idx, chunk in enumerate(raw_chunks):
        metadata = dict(chunk.metadata)
        source = str(metadata.get("source", "unknown"))
        page = int(metadata.get("page", 1))
        metadata["chunk_index"] = idx
        metadata["chunk_id"] = _make_chunk_id(source, page, idx, chunk.page_content)
        chunks.append(Document(page_content=chunk.page_content, metadata=metadata))

    return chunks
