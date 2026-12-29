from __future__ import annotations

import importlib.util
import pickle
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from config import settings

_WORD_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_HAS_UNDERTHESEA = importlib.util.find_spec("underthesea") is not None


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for BM25 with optional Vietnamese compound-word segmentation."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if _HAS_UNDERTHESEA:
        try:
            from underthesea import word_tokenize

            segmented = str(word_tokenize(cleaned, format="text"))
            return _WORD_TOKEN_RE.findall(segmented.lower())
        except Exception:
            pass

    return _WORD_TOKEN_RE.findall(cleaned.lower())


def resolve_bm25_path(
    bm25_index_path: Path | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> Path:
    """Determine where to store the BM25 pickle index."""
    if bm25_index_path is not None:
        return Path(bm25_index_path)
    if persist_directory is not None:
        col = collection_name or settings.chroma_collection_name
        safe_col = "".join(c if c.isalnum() or c in {"_", "-"} else "_" for c in col)
        return Path(persist_directory) / f"{safe_col}_bm25.pkl"
    return Path(settings.bm25_index_path)


def load_bm25_payload(index_path: Path | None = None) -> dict[str, Any]:
    """Load persisted BM25 index payload from disk."""
    target = Path(index_path or settings.bm25_index_path)
    if not target.exists():
        return {"docs_by_id": {}, "tokens_by_id": {}, "chunk_ids": [], "bm25": None}

    with target.open("rb") as handle:
        data = pickle.load(handle)
        if isinstance(data, dict):
            return data
    return {"docs_by_id": {}, "tokens_by_id": {}, "chunk_ids": [], "bm25": None}


def reset_bm25_index(index_path: Path) -> None:
    """Remove persisted BM25 index file from disk if it exists."""
    if index_path.exists():
        index_path.unlink()


def sync_bm25_index(
    index_path: Path,
    new_chunks: list[Document],
    deleted_sources: list[str] | None = None,
    reset: bool = False,
) -> int:
    """Incrementally update BM25 corpus, rebuild BM25L index, and persist to disk."""
    from rank_bm25 import BM25L

    if reset:
        docs_by_id: dict[str, Document] = {}
        tokens_by_id: dict[str, list[str]] = {}
    else:
        payload = load_bm25_payload(index_path)
        docs_by_id = dict(payload.get("docs_by_id", {}))
        tokens_by_id = dict(payload.get("tokens_by_id", {}))

    if deleted_sources:
        removed_set = set(deleted_sources)
        stale_ids = [
            cid
            for cid, doc in docs_by_id.items()
            if str(doc.metadata.get("source", "")) in removed_set
        ]
        for cid in stale_ids:
            docs_by_id.pop(cid, None)
            tokens_by_id.pop(cid, None)

    for chunk in new_chunks:
        cid = str(chunk.metadata["chunk_id"])
        docs_by_id[cid] = chunk
        tokens_by_id[cid] = tokenize_for_bm25(chunk.page_content)

    ordered_ids = sorted(docs_by_id.keys())
    tokenized_corpus = [tokens_by_id[cid] for cid in ordered_ids]
    bm25_obj = BM25L(tokenized_corpus) if any(tokenized_corpus) else None

    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as handle:
        pickle.dump(
            {
                "docs_by_id": docs_by_id,
                "tokens_by_id": tokens_by_id,
                "chunk_ids": ordered_ids,
                "bm25": bm25_obj,
            },
            handle,
        )
    tmp_path.replace(index_path)
    return len(ordered_ids)


def search_bm25_index(
    query: str,
    top_k: int | None = None,
    index_path: Path | None = None,
) -> list[Document]:
    """Query the persisted BM25 index and return top-k chunks with bm25_score."""
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    payload = load_bm25_payload(index_path)
    bm25_obj = payload.get("bm25")
    chunk_ids: list[str] = payload.get("chunk_ids", [])
    docs_by_id: dict[str, Document] = payload.get("docs_by_id", {})

    if bm25_obj is None or not chunk_ids:
        return []

    scores = bm25_obj.get_scores(query_tokens)
    effective_k = max(1, top_k if top_k is not None else settings.top_k_bm25)

    ranked_indices = sorted(
        range(len(scores)), key=lambda idx: float(scores[idx]), reverse=True
    )

    results: list[Document] = []
    for idx in ranked_indices[:effective_k]:
        score = float(scores[idx])
        if score <= 0.0:
            continue
        cid = chunk_ids[idx]
        doc = docs_by_id.get(cid)
        if doc is None:
            continue
        meta = dict(doc.metadata)
        meta["bm25_score"] = score
        results.append(Document(page_content=doc.page_content, metadata=meta))

    return results
