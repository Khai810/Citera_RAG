from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    # Embedding & Reranking
    # EMBED_PROVIDER hỗ trợ: "cohere", "local", "gemini", "ollama"
    embed_provider: str = os.getenv("EMBED_PROVIDER", "cohere").strip().lower()
    rerank_provider: str = os.getenv("RERANK_PROVIDER", "cohere").strip().lower()
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "").strip()
    cohere_embed_model: str = os.getenv("COHERE_EMBED_MODEL", "embed-multilingual-v3.0").strip()
    gemini_embed_model: str = os.getenv(
        "GEMINI_EMBED_MODEL", "models/text-embedding-004"
    ).strip()
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    local_embed_model: str = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-m3").strip()
    local_rerank_model: str = os.getenv("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip()

    # Paths & Collection
    train_data_path: Path = Path(os.getenv("TRAIN_DATA_PATH", "./TrainData"))
    chroma_db_path: Path = Path(os.getenv("CHROMA_DB_PATH", "./chroma_db"))
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "citera_docs").strip()
    bm25_index_path: Path = Path(os.getenv("BM25_INDEX_PATH", "./bm25_index/index.pkl"))
    logs_path: Path = Path(os.getenv("LOGS_PATH", "./logs/queries.jsonl"))

    # Chunking parameters (MVP RecursiveCharacterTextSplitter)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval parameters
    top_k_bm25: int = int(os.getenv("TOP_K_BM25", "15"))
    top_k_vector: int = int(os.getenv("TOP_K_VECTOR", "15"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    rerank_threshold: float = float(os.getenv("RERANK_THRESHOLD", "0.35"))
    memory_window: int = int(os.getenv("MEMORY_WINDOW", "10"))

    # Ingestion batching
    embed_batch_size: int = int(os.getenv("EMBED_BATCH_SIZE", "25"))
    embed_batch_delay: float = float(os.getenv("EMBED_BATCH_DELAY", "1.0"))


settings = Settings()
