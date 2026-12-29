from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from ingestion_pipeline import run_ingestion_pipeline
from retrieval_pipeline import (
    ask_question,
    retrieve_with_diagnostics,
    rrf_merge_and_deduplicate,
)
from retrieval_pipeline.generator import NO_CONTEXT_MESSAGE
from retrieval_pipeline.reranker import rerank_documents
from tests.test_mvp_pipeline import KeywordHashEmbeddings


class CountingChatModel(BaseChatModel):
    """Chat model stub tracking invocation count to verify threshold early-stop."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        object.__setattr__(self, "calls", self.calls + 1)
        msg = AIMessage(content="Grounded answer [doc - Trang 1]")
        return ChatResult(generations=[ChatGeneration(message=msg)])


class BlindUniformEmbeddings(Embeddings):
    """Embeddings returning identical vectors so only BM25 can differentiate exact codes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 1.0, 0.0, 0.0]


def test_rrf_merge_deduplicates_and_boosts_dual_branch_agreement() -> None:
    bm25_docs = [
        Document(
            page_content="Dual hit chunk",
            metadata={"chunk_id": "c_dual", "bm25_score": 6.5, "source": "a.pdf"},
        ),
        Document(
            page_content="BM25 only chunk",
            metadata={"chunk_id": "c_bm25", "bm25_score": 3.2, "source": "a.pdf"},
        ),
    ]
    vec_docs = [
        Document(
            page_content="Dual hit chunk",
            metadata={
                "chunk_id": "c_dual",
                "cosine_similarity": 0.82,
                "vector_distance": 0.36,
                "source": "a.pdf",
            },
        ),
        Document(
            page_content="Vector only chunk",
            metadata={
                "chunk_id": "c_vec",
                "cosine_similarity": 0.71,
                "vector_distance": 0.58,
                "source": "b.pdf",
            },
        ),
    ]

    fused = rrf_merge_and_deduplicate(bm25_docs, vec_docs, rrf_k=60)
    assert len(fused) == 3  # 4 inputs -> 3 unique chunk_ids
    top = fused[0]
    assert top.metadata["chunk_id"] == "c_dual"
    assert top.metadata["bm25_rank"] == 1
    assert top.metadata["vector_rank"] == 1
    assert top.metadata["bm25_score"] == 6.5
    assert top.metadata["cosine_similarity"] == 0.82
    assert top.metadata["rrf_score"] > fused[1].metadata["rrf_score"]


def test_reranker_cohere_local_logits_and_automatic_fallback() -> None:
    candidates = [
        Document(
            page_content="First candidate",
            metadata={"chunk_id": "c1", "cosine_similarity": 0.6, "rrf_score": 0.03},
        ),
        Document(
            page_content="Second candidate (true answer)",
            metadata={"chunk_id": "c2", "cosine_similarity": 0.5, "rrf_score": 0.02},
        ),
    ]

    # 1. Cohere client reorders c2 above c1
    mock_cohere = MagicMock()
    mock_cohere.rerank.return_value = SimpleNamespace(
        results=[
            SimpleNamespace(index=1, relevance_score=0.93),
            SimpleNamespace(index=0, relevance_score=0.21),
        ]
    )
    cohere_ranked, backend = rerank_documents(
        "query", candidates, provider="cohere", cohere_client=mock_cohere
    )
    assert backend == "cohere"
    assert cohere_ranked[0].metadata["chunk_id"] == "c2"
    assert cohere_ranked[0].metadata["rerank_score"] == 0.93

    # 2. Cohere 429 error falls back to local cross-encoder (with raw logits -> sigmoid)
    failing_cohere = MagicMock()
    failing_cohere.rerank.side_effect = RuntimeError("HTTP 429 quota exceeded")

    mock_cross_encoder = MagicMock()
    mock_cross_encoder.predict.return_value = [-2.5, 3.0]  # raw logits outside [0, 1]

    fb_ranked, fb_backend = rerank_documents(
        "query",
        candidates,
        provider="cohere",
        cohere_client=failing_cohere,
        cross_encoder=mock_cross_encoder,
    )
    assert fb_backend == "local_cross_encoder_fallback"
    assert fb_ranked[0].metadata["chunk_id"] == "c2"
    assert 0.9 < fb_ranked[0].metadata["rerank_score"] <= 1.0
    assert 0.0 <= fb_ranked[1].metadata["rerank_score"] < 0.2

    # 3. Both unavailable -> graceful calibrated RRF fallback
    rrf_ranked, rrf_backend = rerank_documents(
        "query", candidates, provider="cohere", cohere_client=failing_cohere
    )
    assert rrf_backend == "rrf_fallback"
    assert rrf_ranked[0].metadata["chunk_id"] == "c1"


def test_hybrid_bm25_rescues_exact_code_when_dense_vector_is_blind(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "TrainData"
    db_dir = tmp_path / "chroma_db"
    data_dir.mkdir()

    (data_dir / "manual.md").write_text(
        "# Troubleshooting\nError code ERR_X99_KERNEL indicates tensor shape mismatch.",
        encoding="utf-8",
    )
    (data_dir / "other.md").write_text(
        "# General\n unrelated overview of project schedule and milestones.",
        encoding="utf-8",
    )

    blind_embeddings = BlindUniformEmbeddings()
    run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="blind_vec",
        embeddings=blind_embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )

    # Vector-only mode has cosine=0.0 on everything -> fails threshold
    vec_only = retrieve_with_diagnostics(
        query="ERR_X99_KERNEL",
        mode="vector",
        rerank_provider="rrf",
        threshold=0.35,
        embeddings=blind_embeddings,
        persist_directory=db_dir,
        collection_name="blind_vec",
    )
    assert vec_only.final_documents == []

    # Hybrid mode rescues ERR_X99_KERNEL via BM25 branch!
    hybrid = retrieve_with_diagnostics(
        query="ERR_X99_KERNEL",
        mode="hybrid",
        rerank_provider="rrf",
        threshold=0.35,
        embeddings=blind_embeddings,
        persist_directory=db_dir,
        collection_name="blind_vec",
    )
    assert len(hybrid.final_documents) == 1
    assert hybrid.final_documents[0].metadata["source"] == "manual.md"


def test_threshold_early_stop_blocks_out_of_scope_and_writes_jsonl_log(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "TrainData"
    db_dir = tmp_path / "chroma_db"
    logs_file = tmp_path / "logs" / "queries.jsonl"
    data_dir.mkdir()

    (data_dir / "cnn.md").write_text(
        "# Deep Learning\nConvolutional neural networks extract spatial feature maps.",
        encoding="utf-8",
    )

    embeddings = KeywordHashEmbeddings()
    run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="guard_test",
        embeddings=embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )

    llm = CountingChatModel()

    # 1. Out-of-scope query must fail threshold (0.35) and NEVER invoke the LLM
    out_res = ask_question(
        question="recipe for baking sourdough bread with yeast",
        threshold=0.35,
        rerank_provider="rrf",
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="guard_test",
        logs_path=logs_file,
    )
    assert out_res.refused is True
    assert out_res.answer == NO_CONTEXT_MESSAGE
    assert out_res.sources == []
    assert llm.calls == 0

    # 2. In-scope query passes threshold and invokes the LLM once
    in_res = ask_question(
        question="How do convolutional neural networks extract spatial feature maps?",
        threshold=0.35,
        rerank_provider="rrf",
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="guard_test",
        logs_path=logs_file,
    )
    assert in_res.refused is False
    assert len(in_res.sources) == 1
    assert llm.calls == 1

    # 3. Verify structured JSONL observability logs
    lines = logs_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec_refused = json.loads(lines[0])
    rec_answered = json.loads(lines[1])

    assert rec_refused["refused"] is True
    assert rec_refused["counts"]["passed_threshold"] == 0
    assert rec_answered["refused"] is False
    assert rec_answered["counts"]["passed_threshold"] == 1
    assert "retrieval_total" in rec_answered["latency_ms"]
    assert len(rec_answered["top_candidates"]) >= 1
