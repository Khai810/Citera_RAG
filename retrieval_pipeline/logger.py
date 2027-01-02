from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import settings
from retrieval_pipeline.retriever import RetrievalDiagnostics


def resolve_logs_path(
    logs_path: Path | None = None,
    persist_directory: Path | None = None,
) -> Path:
    """Resolve JSONL query log path (isolated inside persist_directory when testing)."""
    if logs_path is not None:
        return Path(logs_path)
    if persist_directory is not None:
        return Path(persist_directory) / "queries.jsonl"
    return Path(settings.logs_path)


def log_query_event(
    diagnostics: RetrievalDiagnostics,
    llm_provider: str | None = None,
    embed_provider: str | None = None,
    refused: bool = False,
    was_rewritten: bool = False,
    rewrite_ms: float = 0.0,
    generation_ms: float = 0.0,
    logs_path: Path | None = None,
    persist_directory: Path | None = None,
) -> Path:
    """Append a structured observability record for one RAG query to queries.jsonl."""
    target = resolve_logs_path(logs_path=logs_path, persist_directory=persist_directory)
    target.parent.mkdir(parents=True, exist_ok=True)

    kept_ids = {
        str(doc.metadata.get("chunk_id", "")) for doc in diagnostics.final_documents
    }
    top_candidates: list[dict[str, Any]] = []
    for doc in diagnostics.all_ranked_candidates[:10]:
        cid = str(doc.metadata.get("chunk_id", ""))
        top_candidates.append(
            {
                "chunk_id": cid,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "bm25_rank": doc.metadata.get("bm25_rank"),
                "vector_rank": doc.metadata.get("vector_rank"),
                "rrf_score": doc.metadata.get("rrf_score"),
                "rerank_score": doc.metadata.get("rerank_score"),
                "kept": cid in kept_ids,
            }
        )

    retrieval_total = float(diagnostics.latency_ms.get("retrieval_total", 0.0))
    latency = {
        "rewrite": round(rewrite_ms, 2),
        **diagnostics.latency_ms,
        "generation": round(generation_ms, 2),
        "total": round(rewrite_ms + retrieval_total + generation_ms, 2),
    }

    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "original_query": diagnostics.original_query,
        "rewritten_query": diagnostics.search_query,
        "was_rewritten": was_rewritten,
        "mode": diagnostics.mode,
        "llm_provider": (llm_provider or settings.llm_provider).strip().lower(),
        "embed_provider": (embed_provider or settings.embed_provider).strip().lower(),
        "reranker_used": diagnostics.reranker_used,
        "threshold": diagnostics.threshold,
        "refused": refused,
        "counts": {
            "bm25_hits": diagnostics.bm25_hits,
            "vector_hits": diagnostics.vector_hits,
            "merged_unique": diagnostics.merged_unique,
            "passed_threshold": diagnostics.passed_threshold,
            "final_chunks": len(diagnostics.final_documents),
        },
        "latency_ms": latency,
        "top_candidates": top_candidates,
    }

    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return target
