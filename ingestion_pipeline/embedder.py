from __future__ import annotations

import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import settings

_RETRYABLE_KEYWORDS = (
    "429",
    "rate limit",
    "ratelimit",
    "too many requests",
    "quota",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "502",
    "503",
    "504",
    "connection reset",
)


def get_embeddings(provider: str | None = None) -> Embeddings:
    """Initialize an Embeddings client based on EMBED_PROVIDER."""
    selected = (provider or settings.embed_provider).strip().lower()

    if selected == "cohere":
        from langchain_cohere import CohereEmbeddings

        if not settings.cohere_api_key:
            raise ValueError("Missing COHERE_API_KEY in environment (.env).")
        return CohereEmbeddings(
            model=settings.cohere_embed_model,
            cohere_api_key=settings.cohere_api_key,
        )

    if selected == "local":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.local_embed_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    if selected == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not settings.gemini_api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment (.env).")
        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embed_model,
            google_api_key=settings.gemini_api_key,
        )

    if selected == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )

    raise ValueError(
        f"Unsupported EMBED_PROVIDER='{selected}'. "
        "Choose from 'cohere', 'local', 'gemini', or 'ollama'."
    )


def reset_vector_store(
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete the existing ChromaDB collection (useful when switching embedding models)."""
    import chromadb

    db_path = Path(persist_directory or settings.chroma_db_path)
    if not db_path.exists():
        return

    client = chromadb.PersistentClient(path=str(db_path))
    target_collection = collection_name or settings.chroma_collection_name
    existing = {col.name for col in client.list_collections()}
    if target_collection in existing:
        client.delete_collection(target_collection)


def delete_chunks_by_sources(
    sources: list[str],
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete all ChromaDB chunks belonging to modified or removed source files."""
    if not sources:
        return

    import chromadb

    db_path = Path(persist_directory or settings.chroma_db_path)
    if not db_path.exists():
        return

    client = chromadb.PersistentClient(path=str(db_path))
    target_collection = collection_name or settings.chroma_collection_name
    existing = {col.name for col in client.list_collections()}
    if target_collection not in existing:
        return

    collection = client.get_collection(target_collection)
    collection.delete(where={"source": {"$in": list(sources)}})


def get_vector_store(
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Open or create the persistent local ChromaDB collection."""
    db_path = Path(persist_directory or settings.chroma_db_path)
    db_path.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name or settings.chroma_collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(db_path),
    )


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(keyword in msg for keyword in _RETRYABLE_KEYWORDS)


def _add_batch_with_retry(
    vector_store: Chroma,
    batch: list[Document],
    ids: list[str],
    max_retries: int,
    base_delay: float,
) -> None:
    """Upsert one batch with exponential backoff on HTTP 429 / transient rate limits."""
    attempt = 0
    backoff_base = max(0.5, base_delay if base_delay > 0 else 1.0)

    while True:
        try:
            vector_store.add_documents(documents=batch, ids=ids)
            return
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            wait_seconds = backoff_base * (2**attempt)
            time.sleep(wait_seconds)
            attempt += 1


def embed_and_store_chunks(
    chunks: list[Document],
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    batch_size: int | None = None,
    batch_delay: float | None = None,
    max_retries: int | None = None,
) -> int:
    """Embed chunks in throttled batches with 429 retry and upsert into ChromaDB."""
    if not chunks:
        return 0

    vector_store = get_vector_store(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    effective_batch_size = max(1, batch_size or settings.embed_batch_size)
    effective_delay = (
        batch_delay if batch_delay is not None else settings.embed_batch_delay
    )
    effective_retries = (
        max_retries if max_retries is not None else settings.embed_max_retries
    )

    stored_count = 0
    total_batches = (len(chunks) + effective_batch_size - 1) // effective_batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * effective_batch_size
        batch = chunks[start : start + effective_batch_size]
        ids = [str(doc.metadata["chunk_id"]) for doc in batch]

        _add_batch_with_retry(
            vector_store=vector_store,
            batch=batch,
            ids=ids,
            max_retries=effective_retries,
            base_delay=effective_delay,
        )
        stored_count += len(batch)

        if batch_idx < total_batches - 1 and effective_delay > 0:
            time.sleep(effective_delay)

    return stored_count
