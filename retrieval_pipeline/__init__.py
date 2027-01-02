"""Retrieval pipeline package for Citera."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from config import settings
from retrieval_pipeline.generator import (
    NO_CONTEXT_MESSAGE,
    generate_answer,
    stream_answer,
)
from retrieval_pipeline.logger import log_query_event
from retrieval_pipeline.query_rewriter import (
    ConversationMemory,
    QueryRewriteResult,
    rewrite_query,
)
from retrieval_pipeline.retriever import (
    RetrievalDiagnostics,
    retrieve_documents,
    retrieve_with_diagnostics,
    rrf_merge_and_deduplicate,
)


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    sources: list[Document]
    rewritten_query: str = ""
    was_rewritten: bool = False
    refused: bool = False
    diagnostics: RetrievalDiagnostics | None = None


def ask_question(
    question: str,
    top_k: int | None = None,
    threshold: float | None = None,
    mode: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    rerank_provider: str | None = None,
    chat_history: Sequence[dict[str, str]] | None = None,
    memory: ConversationMemory | None = None,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    rewrite_llm: BaseChatModel | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    bm25_index_path: Path | None = None,
    logs_path: Path | None = None,
) -> RAGResponse:
    """Execute Phase 4 Query Rewriting + Hybrid Retrieval + Threshold + Grounded Answer."""
    effective_history: Sequence[dict[str, str]] | None = (
        chat_history
        if chat_history is not None
        else (memory.recent_messages() if memory is not None else None)
    )

    rewrite_res = rewrite_query(
        question=question,
        chat_history=effective_history,
        llm=rewrite_llm or llm,
        provider=provider,
        model=model,
    )

    diag = retrieve_with_diagnostics(
        query=rewrite_res.standalone_query,
        original_query=question,
        top_k=top_k,
        threshold=threshold,
        mode=mode,
        rerank_provider=rerank_provider,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
        bm25_index_path=bm25_index_path,
    )
    sources = diag.final_documents
    refused = len(sources) == 0

    t_gen_0 = time.perf_counter()
    if refused:
        answer = NO_CONTEXT_MESSAGE
    else:
        answer = generate_answer(
            question=question,
            context_docs=sources,
            llm=llm,
            provider=provider,
            model=model,
            chat_history=effective_history,
        )
    gen_ms = (time.perf_counter() - t_gen_0) * 1000.0

    if memory is not None and not refused:
        memory.add_turn(question=question, answer=answer)

    try:
        log_query_event(
            diagnostics=diag,
            llm_provider=provider or settings.llm_provider,
            embed_provider=settings.embed_provider,
            refused=refused,
            was_rewritten=rewrite_res.was_rewritten,
            rewrite_ms=rewrite_res.latency_ms,
            generation_ms=gen_ms,
            logs_path=logs_path,
            persist_directory=persist_directory,
        )
    except OSError:
        pass

    return RAGResponse(
        question=question,
        answer=answer,
        sources=sources,
        rewritten_query=rewrite_res.standalone_query,
        was_rewritten=rewrite_res.was_rewritten,
        refused=refused,
        diagnostics=diag,
    )


__all__ = [
    "ConversationMemory",
    "QueryRewriteResult",
    "RAGResponse",
    "RetrievalDiagnostics",
    "ask_question",
    "generate_answer",
    "log_query_event",
    "retrieve_documents",
    "retrieve_with_diagnostics",
    "rewrite_query",
    "rrf_merge_and_deduplicate",
    "stream_answer",
]
