"""Ingestion pipeline package for Citera."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import settings
from ingestion_pipeline.bm25_store import (
    reset_bm25_index,
    resolve_bm25_path,
    search_bm25_index,
    sync_bm25_index,
)
from ingestion_pipeline.chunker import split_documents
from ingestion_pipeline.embedder import (
    delete_chunks_by_sources,
    embed_and_store_chunks,
    get_embeddings,
    reset_vector_store,
)
from ingestion_pipeline.loader import list_supported_files, load_documents
from ingestion_pipeline.tracker import (
    build_sync_plan,
    clear_manifest,
    resolve_manifest_path,
    save_manifest,
)


def run_ingestion_pipeline(
    data_dir: Path | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
    bm25_index_path: Path | None = None,
    embeddings: Embeddings | None = None,
    batch_delay: float | None = None,
    parser_backend: str | None = None,
    chunker_mode: str | None = None,
    reset: bool = False,
) -> dict[str, int]:
    """Run the Phase 2 incremental ingestion pipeline (SHA-256 + ChromaDB + BM25)."""
    db_path = Path(persist_directory or settings.chroma_db_path)
    col_name = collection_name or settings.chroma_collection_name
    manifest_path = resolve_manifest_path(db_path, col_name)
    target_bm25_path = resolve_bm25_path(
        bm25_index_path=bm25_index_path,
        persist_directory=persist_directory,
        collection_name=col_name,
    )

    if reset:
        reset_vector_store(persist_directory=db_path, collection_name=col_name)
        clear_manifest(manifest_path)
        reset_bm25_index(target_bm25_path)

    all_files = list_supported_files(data_dir=data_dir)
    plan = build_sync_plan(all_files, manifest_path)

    if plan.sources_to_delete:
        delete_chunks_by_sources(
            sources=plan.sources_to_delete,
            persist_directory=db_path,
            collection_name=col_name,
        )

    documents: list[Document] = []
    chunks: list[Document] = []
    stored_chunks = 0

    if plan.files_to_ingest:
        embed_client = embeddings or get_embeddings()
        documents = load_documents(
            files=plan.files_to_ingest,
            parser_backend=parser_backend,
            file_hashes=plan.current_hashes,
        )
        chunks = split_documents(
            documents=documents,
            embeddings=embed_client,
            mode=chunker_mode,
        )
        stored_chunks = embed_and_store_chunks(
            chunks=chunks,
            embeddings=embed_client,
            persist_directory=db_path,
            collection_name=col_name,
            batch_delay=batch_delay,
        )

    bm25_total = sync_bm25_index(
        index_path=target_bm25_path,
        new_chunks=chunks,
        deleted_sources=plan.sources_to_delete,
        reset=reset,
    )
    save_manifest(manifest_path, plan.current_hashes)

    return {
        "files": len(all_files),
        "added_files": len(plan.added_files),
        "modified_files": len(plan.modified_files),
        "skipped_files": len(plan.unchanged_files),
        "deleted_files": len(plan.deleted_sources),
        "pages": len(documents),
        "chunks": stored_chunks,
        "bm25_chunks": bm25_total,
    }


__all__ = [
    "delete_chunks_by_sources",
    "embed_and_store_chunks",
    "list_supported_files",
    "load_documents",
    "run_ingestion_pipeline",
    "search_bm25_index",
    "split_documents",
]
