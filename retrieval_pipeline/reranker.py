from __future__ import annotations

import functools
import importlib.util
import math
from typing import Any

from langchain_core.documents import Document

from config import settings


def _has_valid_api_key(key: str) -> bool:
    cleaned = key.strip()
    return bool(cleaned) and not cleaned.lower().startswith("your_")


def _local_cross_encoder_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


@functools.lru_cache(maxsize=2)
def _load_local_cross_encoder(model_name: str) -> Any:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def calibrated_rrf_score(doc: Document, rrf_k: int = 60) -> float:
    """Compute a calibrated [0.0, 1.0] relevance score from cosine, BM25, and RRF."""
    cos_raw = float(doc.metadata.get("cosine_similarity", 0.0))
    cos_pos = max(0.0, min(1.0, cos_raw))

    bm25_raw = float(doc.metadata.get("bm25_score", 0.0))
    bm25_rel = bm25_raw / (bm25_raw + 1.0) if bm25_raw > 0.0 else 0.0

    rrf_raw = float(doc.metadata.get("rrf_score", 0.0))
    max_rrf = 2.0 / float(rrf_k + 1)
    rrf_norm = min(1.0, rrf_raw / max_rrf) if max_rrf > 0.0 else 0.0

    strongest = max(cos_pos, bm25_rel)
    weakest = min(cos_pos, bm25_rel)
    agreement_bonus = 0.10 * rrf_norm if strongest > 0.15 else 0.0
    return round(min(1.0, 0.75 * strongest + 0.25 * weakest + agreement_bonus), 6)


def _score_with_rrf(
    candidates: list[Document],
    rrf_k: int,
    backend_label: str,
) -> list[Document]:
    scored: list[Document] = []
    for doc in candidates:
        meta = dict(doc.metadata)
        meta["rerank_score"] = calibrated_rrf_score(doc, rrf_k=rrf_k)
        meta["reranker_used"] = backend_label
        scored.append(Document(page_content=doc.page_content, metadata=meta))

    scored.sort(
        key=lambda d: (
            float(d.metadata.get("rerank_score", 0.0)),
            float(d.metadata.get("rrf_score", 0.0)),
        ),
        reverse=True,
    )
    return scored


def _rerank_with_cohere(
    query: str,
    candidates: list[Document],
    cohere_client: Any | None = None,
) -> list[Document]:
    if cohere_client is None:
        import cohere

        client = cohere.ClientV2(api_key=settings.cohere_api_key)
    else:
        client = cohere_client
    texts = [doc.page_content for doc in candidates]
    response = client.rerank(
        model=settings.cohere_rerank_model,
        query=query,
        documents=texts,
        top_n=len(texts),
    )

    scored: list[Document] = []
    for item in response.results:
        orig = candidates[int(item.index)]
        meta = dict(orig.metadata)
        meta["rerank_score"] = float(item.relevance_score)
        meta["reranker_used"] = "cohere"
        scored.append(Document(page_content=orig.page_content, metadata=meta))

    scored.sort(key=lambda d: float(d.metadata["rerank_score"]), reverse=True)
    return scored


def _rerank_with_local_cross_encoder(
    query: str,
    candidates: list[Document],
    cross_encoder: Any | None = None,
) -> list[Document]:
    encoder = cross_encoder or _load_local_cross_encoder(settings.local_rerank_model)
    pairs = [(query, doc.page_content) for doc in candidates]
    raw_scores = [float(s) for s in encoder.predict(pairs)]
    needs_sigmoid = any(s < 0.0 or s > 1.0 for s in raw_scores)

    scored: list[Document] = []
    for doc, raw in zip(candidates, raw_scores):
        prob = _sigmoid(raw) if needs_sigmoid else raw
        meta = dict(doc.metadata)
        meta["rerank_score"] = round(prob, 6)
        meta["reranker_used"] = "local_cross_encoder"
        scored.append(Document(page_content=doc.page_content, metadata=meta))

    scored.sort(key=lambda d: float(d.metadata["rerank_score"]), reverse=True)
    return scored


def rerank_documents(
    query: str,
    candidates: list[Document],
    provider: str | None = None,
    rrf_k: int | None = None,
    cohere_client: Any | None = None,
    cross_encoder: Any | None = None,
) -> tuple[list[Document], str]:
    """Rerank merged RRF candidates with automatic fallback when offline/unconfigured."""
    if not candidates:
        return [], "none"

    selected = (provider or settings.rerank_provider).strip().lower()
    effective_rrf_k = rrf_k if rrf_k is not None else settings.rrf_k

    if selected == "cohere":
        if cohere_client is not None or _has_valid_api_key(settings.cohere_api_key):
            try:
                return _rerank_with_cohere(query, candidates, cohere_client), "cohere"
            except Exception:
                pass
        if cross_encoder is not None or _local_cross_encoder_available():
            try:
                return (
                    _rerank_with_local_cross_encoder(query, candidates, cross_encoder),
                    "local_cross_encoder_fallback",
                )
            except Exception:
                pass
        return (
            _score_with_rrf(candidates, effective_rrf_k, "rrf_fallback"),
            "rrf_fallback",
        )

    if selected == "local":
        if cross_encoder is not None or _local_cross_encoder_available():
            try:
                return (
                    _rerank_with_local_cross_encoder(query, candidates, cross_encoder),
                    "local_cross_encoder",
                )
            except Exception:
                pass
        return (
            _score_with_rrf(candidates, effective_rrf_k, "rrf_fallback"),
            "rrf_fallback",
        )

    # Explicit "rrf", "none", or "ollama" (lightweight local setup)
    return _score_with_rrf(candidates, effective_rrf_k, "rrf"), "rrf"
