"""Retrieval pipeline package for Citera."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from retrieval_pipeline.generator import generate_answer, stream_answer
from retrieval_pipeline.retriever import retrieve_documents


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    sources: list[Document]


def ask_question(
    question: str,
    top_k: int | None = None,
    provider: str | None = None,
    model: str | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> RAGResponse:
    """Execute the Phase 1 MVP retrieval + grounded generation flow."""
    sources = retrieve_documents(
        query=question,
        top_k=top_k,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    answer = generate_answer(
        question=question,
        context_docs=sources,
        llm=llm,
        provider=provider,
        model=model,
    )
    return RAGResponse(question=question, answer=answer, sources=sources)


__all__ = [
    "RAGResponse",
    "ask_question",
    "generate_answer",
    "retrieve_documents",
    "stream_answer",
]
