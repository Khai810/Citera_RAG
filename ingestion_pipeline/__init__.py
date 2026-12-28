"""Ingestion pipeline package for Citera."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from ingestion_pipeline.chunker import split_documents
from ingestion_pipeline.embedder import embed_and_store_chunks, reset_vector_store
from ingestion_pipeline.loader import load_documents


def run_ingestion_pipeline(
    data_dir: Path | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    embeddings: Embeddings | None = None,
    batch_delay: float | None = None,
    reset: bool = False,
) -> dict[str, int]:
    """Run the end-to-end Phase 1 MVP ingestion pipeline."""
    if reset:
        reset_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

    documents = load_documents(data_dir=data_dir)
    unique_files = {str(doc.metadata.get("source", "")) for doc in documents}
    chunks = split_documents(documents)

    stored_chunks = embed_and_store_chunks(
        chunks=chunks,
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
        batch_delay=batch_delay,
    )

    return {
        "files": len(unique_files),
        "pages": len(documents),
        "chunks": stored_chunks,
    }


__all__ = [
    "embed_and_store_chunks",
    "load_documents",
    "run_ingestion_pipeline",
    "split_documents",
]
