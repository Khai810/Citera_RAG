from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from ingestion_pipeline import load_documents, run_ingestion_pipeline, split_documents
from retrieval_pipeline import ask_question, retrieve_documents, stream_answer
from retrieval_pipeline.generator import NO_CONTEXT_MESSAGE, generate_answer


def _write_minimal_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a valid uncompressed multi-page PDF with Helvetica text streams."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_obj_ids = [4 + i * 2 for i in range(len(page_texts))]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_texts)} >>".encode(
            "ascii"
        )
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, text in enumerate(page_texts):
        page_id = 4 + idx * 2
        content_id = page_id + 1
        escaped = (
            text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(buf))


class KeywordHashEmbeddings(Embeddings):
    """Deterministic lightweight embeddings for offline unit testing."""

    dim: int = 32

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [tok.strip(".,?!:;()[]").lower() for tok in text.split()]
        for tok in tokens:
            if not tok:
                continue
            slot = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[slot] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class StubGroundedChatModel(BaseChatModel):
    """Offline chat model stub echoing citation metadata from prompt context."""

    @property
    def _llm_type(self) -> str:
        return "stub-grounded-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)
        reply = (
            f"Grounded answer based on prompt ({len(prompt_text)} chars) "
            "[lecture.pdf - Trang 2]"
        )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


def test_pdf_and_text_loader_extracts_metadata(tmp_path: Path) -> None:
    pdf_path = tmp_path / "lecture.pdf"
    _write_minimal_pdf(
        pdf_path,
        [
            "Chapter 1: Gradient descent optimizes neural network weights.",
            "Chapter 2: Transformer self-attention computes query key value scores.",
        ],
    )
    notes_path = tmp_path / "notes.md"
    notes_path.write_text("# Notes\nChromaDB stores vector embeddings locally.", encoding="utf-8")

    docs = load_documents(data_dir=tmp_path)
    assert len(docs) == 3

    pdf_docs = [d for d in docs if d.metadata["source"] == "lecture.pdf"]
    assert [d.metadata["page"] for d in pdf_docs] == [1, 2]
    assert "Transformer" in pdf_docs[1].page_content


def test_split_documents_assigns_deterministic_chunk_ids(tmp_path: Path) -> None:
    notes = tmp_path / "long.txt"
    notes.write_text("Sentence about RAG architecture. " * 40, encoding="utf-8")

    docs = load_documents(data_dir=tmp_path)
    chunks_first = split_documents(docs, chunk_size=120, chunk_overlap=20)
    chunks_second = split_documents(docs, chunk_size=120, chunk_overlap=20)

    assert len(chunks_first) > 1
    assert [c.metadata["chunk_id"] for c in chunks_first] == [
        c.metadata["chunk_id"] for c in chunks_second
    ]


def test_end_to_end_mvp_ingestion_retrieval_and_generation(tmp_path: Path) -> None:
    data_dir = tmp_path / "TrainData"
    db_dir = tmp_path / "chroma_db"
    data_dir.mkdir()

    _write_minimal_pdf(
        data_dir / "lecture.pdf",
        [
            "Linear regression predicts continuous numeric outputs using least squares.",
            "Transformer attention mechanism uses query key and value matrices.",
        ],
    )

    embeddings = KeywordHashEmbeddings()
    stats = run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="test_mvp",
        embeddings=embeddings,
        batch_delay=0.0,
    )
    assert stats["files"] == 1
    assert stats["pages"] == 2
    assert stats["chunks"] == 2
    assert stats["added_files"] == 1

    # Re-running ingestion on unchanged file must skip re-embedding via SHA-256 tracker
    second_stats = run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="test_mvp",
        embeddings=embeddings,
        batch_delay=0.0,
    )
    assert second_stats["skipped_files"] == 1
    assert second_stats["chunks"] == 0
    retrieved = retrieve_documents(
        query="query key value matrices in Transformer attention",
        top_k=2,
        threshold=0.0,
        embeddings=embeddings,
        persist_directory=db_dir,
        collection_name="test_mvp",
    )
    assert len(retrieved) == 2
    assert retrieved[0].metadata["source"] == "lecture.pdf"
    assert retrieved[0].metadata["page"] == 2
    assert isinstance(retrieved[0].metadata["vector_distance"], float)

    llm = StubGroundedChatModel()
    rag_res = ask_question(
        question="How does Transformer attention work?",
        top_k=1,
        embeddings=embeddings,
        llm=llm,
        persist_directory=db_dir,
        collection_name="test_mvp",
    )
    assert "[lecture.pdf - Trang 2]" in rag_res.answer
    assert len(rag_res.sources) == 1

    streamed = "".join(stream_answer("Explain Transformer", rag_res.sources, llm=llm))
    assert "[lecture.pdf - Trang 2]" in streamed


def test_empty_context_refuses_without_calling_llm() -> None:
    assert generate_answer("Any question?", context_docs=[], llm=None) == NO_CONTEXT_MESSAGE
    assert "".join(stream_answer("Any question?", context_docs=[], llm=None)) == NO_CONTEXT_MESSAGE
