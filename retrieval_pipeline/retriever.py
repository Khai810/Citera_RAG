from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import settings
from ingestion_pipeline.bm25_store import resolve_bm25_path, search_bm25_index
from ingestion_pipeline.embedder import get_embeddings, get_vector_store
from retrieval_pipeline.reranker import rerank_documents


@dataclass(frozen=True)
class RetrievalDiagnostics:
    original_query: str
    search_query: str
    mode: str
    reranker_used: str
    threshold: float
    bm25_hits: int
    vector_hits: int
    merged_unique: int
    passed_threshold: int
    latency_ms: dict[str, float]
    all_ranked_candidates: list[Document]
    final_documents: list[Document]


def _chunk_key(doc: Document) -> str:
    cid = doc.metadata.get("chunk_id")
    if cid:
        return str(cid)
    return hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _search_vector_branch(
    query: str,
    top_k: int,
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> list[Document]:
    """Query ChromaDB and attach exact scale-invariant cosine similarity & L2 distance."""
    embed_client = embeddings or get_embeddings()
    vector_store = get_vector_store(
        embeddings=embed_client,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    collection = vector_store._collection
    total_count = collection.count()
    if total_count == 0:
        return []

    q_vec = [float(x) for x in embed_client.embed_query(query)]
    n_results = min(max(1, top_k), total_count)

    raw = collection.query(
        query_embeddings=[q_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances", "embeddings"],
    )

    docs_list = (raw.get("documents") or [[]])[0]
    metas_list = (raw.get("metadatas") or [[]])[0]
    dists_list = (raw.get("distances") or [[]])[0]
    embs_raw = raw.get("embeddings")
    embs_list = embs_raw[0] if embs_raw is not None and len(embs_raw) > 0 else []

    results: list[Document] = []
    for idx, text in enumerate(docs_list):
        if text is None:
            continue
        meta = dict(metas_list[idx] or {})
        dist = float(dists_list[idx]) if idx < len(dists_list) else 0.0
        meta["vector_distance"] = dist
        meta["vector_rank"] = idx + 1

        if idx < len(embs_list) and embs_list[idx] is not None:
            doc_vec = [float(x) for x in embs_list[idx]]
            meta["cosine_similarity"] = round(_cosine_similarity(q_vec, doc_vec), 6)
        else:
            # Fallback approximation if embeddings were omitted
            meta["cosine_similarity"] = round(max(0.0, 1.0 - dist / 2.0), 6)

        results.append(Document(page_content=str(text), metadata=meta))

    return results


def rrf_merge_and_deduplicate(
    bm25_docs: list[Document],
    vector_docs: list[Document],
    rrf_k: int = 60,
) -> list[Document]:
    """Fuse sparse BM25 and dense Vector rankings via Reciprocal Rank Fusion (RRF)."""
    merged_by_key: dict[str, Document] = {}
    rrf_scores: dict[str, float] = {}

    for rank, doc in enumerate(bm25_docs, start=1):
        key = _chunk_key(doc)
        meta = dict(doc.metadata)
        meta["bm25_rank"] = rank
        merged_by_key[key] = Document(page_content=doc.page_content, metadata=meta)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / float(rrf_k + rank))

    for rank, doc in enumerate(vector_docs, start=1):
        key = _chunk_key(doc)
        if key in merged_by_key:
            existing = merged_by_key[key]
            combined_meta = dict(existing.metadata)
            for field in ("vector_distance", "cosine_similarity"):
                if field in doc.metadata:
                    combined_meta[field] = doc.metadata[field]
            combined_meta["vector_rank"] = rank
            merged_by_key[key] = Document(
                page_content=existing.page_content, metadata=combined_meta
            )
        else:
            meta = dict(doc.metadata)
            meta["vector_rank"] = rank
            merged_by_key[key] = Document(page_content=doc.page_content, metadata=meta)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / float(rrf_k + rank))

    fused: list[Document] = []
    for key, doc in merged_by_key.items():
        meta = dict(doc.metadata)
        meta["rrf_score"] = round(rrf_scores[key], 6)
        fused.append(Document(page_content=doc.page_content, metadata=meta))

    fused.sort(key=lambda d: float(d.metadata["rrf_score"]), reverse=True)
    return fused


def retrieve_with_diagnostics(
    query: str,
    original_query: str | None = None,
    top_k: int | None = None,
    top_k_bm25: int | None = None,
    top_k_vector: int | None = None,
    threshold: float | None = None,
    mode: str | None = None,
    rerank_provider: str | None = None,
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    bm25_index_path: Path | None = None,
    cohere_client: Any | None = None,
    cross_encoder: Any | None = None,
) -> RetrievalDiagnostics:
    """Run Hybrid (BM25 + Vector + RRF + Rerank + Threshold) retrieval with metrics."""
    cleaned_query = query.strip()
    orig_q = (original_query or query).strip()
    effective_mode = (mode or settings.retrieval_mode).strip().lower()
    effective_threshold = (
        threshold if threshold is not None else settings.rerank_threshold
    )
    effective_k_final = max(1, top_k if top_k is not None else settings.top_k_final)
    effective_k_bm25 = max(
        effective_k_final, top_k_bm25 if top_k_bm25 is not None else settings.top_k_bm25
    )
    effective_k_vec = max(
        effective_k_final,
        top_k_vector if top_k_vector is not None else settings.top_k_vector,
    )

    if not cleaned_query:
        return RetrievalDiagnostics(
            original_query=orig_q,
            search_query="",
            mode=effective_mode,
            reranker_used="none",
            threshold=effective_threshold,
            bm25_hits=0,
            vector_hits=0,
            merged_unique=0,
            passed_threshold=0,
            latency_ms={"bm25": 0.0, "vector": 0.0, "rerank": 0.0, "retrieval_total": 0.0},
            all_ranked_candidates=[],
            final_documents=[],
        )

    t_start = time.perf_counter()

    # 1. Sparse BM25 branch (skipped if mode == "vector")
    t_bm25_0 = time.perf_counter()
    if effective_mode == "vector":
        bm25_docs: list[Document] = []
    else:
        target_bm25 = resolve_bm25_path(
            bm25_index_path=bm25_index_path,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
        bm25_docs = search_bm25_index(
            query=cleaned_query,
            top_k=effective_k_bm25,
            index_path=target_bm25,
        )
    bm25_ms = (time.perf_counter() - t_bm25_0) * 1000.0

    # 2. Dense ChromaDB Vector branch
    t_vec_0 = time.perf_counter()
    vector_docs = _search_vector_branch(
        query=cleaned_query,
        top_k=effective_k_vec,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    vec_ms = (time.perf_counter() - t_vec_0) * 1000.0

    # 3. RRF Fusion & Deduplication
    fused_candidates = rrf_merge_and_deduplicate(
        bm25_docs=bm25_docs,
        vector_docs=vector_docs,
        rrf_k=settings.rrf_k,
    )

    # 4. Cross-Encoder Reranking (with automatic fallback)
    t_rerank_0 = time.perf_counter()
    ranked_docs, reranker_used = rerank_documents(
        query=cleaned_query,
        candidates=fused_candidates,
        provider=rerank_provider,
        rrf_k=settings.rrf_k,
        cohere_client=cohere_client,
        cross_encoder=cross_encoder,
    )
    rerank_ms = (time.perf_counter() - t_rerank_0) * 1000.0

    # 5. Relevance Threshold Filtering
    passing = [
        doc
        for doc in ranked_docs
        if float(doc.metadata.get("rerank_score", 0.0)) >= effective_threshold
    ]
    final_docs = passing[:effective_k_final]
    total_ms = (time.perf_counter() - t_start) * 1000.0

    return RetrievalDiagnostics(
        original_query=orig_q,
        search_query=cleaned_query,
        mode=effective_mode,
        reranker_used=reranker_used,
        threshold=effective_threshold,
        bm25_hits=len(bm25_docs),
        vector_hits=len(vector_docs),
        merged_unique=len(fused_candidates),
        passed_threshold=len(passing),
        latency_ms={
            "bm25": round(bm25_ms, 2),
            "vector": round(vec_ms, 2),
            "rerank": round(rerank_ms, 2),
            "retrieval_total": round(total_ms, 2),
        },
        all_ranked_candidates=ranked_docs,
        final_documents=final_docs,
    )


def retrieve_documents(
    query: str,
    top_k: int | None = None,
    threshold: float | None = None,
    mode: str | None = None,
    rerank_provider: str | None = None,
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    bm25_index_path: Path | None = None,
) -> list[Document]:
    """Retrieve top-k chunks passing hybrid fusion, reranking, and threshold filter."""
    diag = retrieve_with_diagnostics(
        query=query,
        top_k=top_k,
        threshold=threshold,
        mode=mode,
        rerank_provider=rerank_provider,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
        bm25_index_path=bm25_index_path,
    )
    return diag.final_documents
