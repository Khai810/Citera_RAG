from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import settings
from ingestion_pipeline.embedder import get_vector_store


def retrieve_documents(
    query: str,
    top_k: int | None = None,
    embeddings: Embeddings | None = None,
    persist_directory: Path | None = None,
    collection_name: str | None = None,
) -> list[Document]:
    """Retrieve top-k semantically similar chunks from ChromaDB."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    vector_store = get_vector_store(
        embeddings=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    effective_k = max(1, top_k if top_k is not None else settings.top_k_final)
    results_with_scores = vector_store.similarity_search_with_score(
        cleaned_query, k=effective_k
    )

    retrieved: list[Document] = []
    for doc, score in results_with_scores:
        metadata = dict(doc.metadata)
        metadata["vector_distance"] = float(score)
        retrieved.append(Document(page_content=doc.page_content, metadata=metadata))

    return retrieved
