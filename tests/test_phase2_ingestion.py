from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document

from ingestion_pipeline import (
    load_documents,
    run_ingestion_pipeline,
    search_bm25_index,
    split_documents,
)
from ingestion_pipeline.bm25_store import resolve_bm25_path
from ingestion_pipeline.embedder import _add_batch_with_retry
from retrieval_pipeline import retrieve_documents
from tests.test_mvp_pipeline import KeywordHashEmbeddings


def _write_minimal_docx(path: Path) -> None:
    """Create a valid minimal .docx archive with a Heading, paragraph, and table."""
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Chuong 3: Ket qua thuc nghiem</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Mo hinh CNN ket hop Transformer dat do chinh xac cao tren tap ki hieu.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Model</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Accuracy</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>CNN-Baseline</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>91.4%</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>CNN-Transformer</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>96.8%</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", document_xml)


def test_docx_loader_preserves_headings_and_markdown_tables(tmp_path: Path) -> None:
    docx_file = tmp_path / "report.docx"
    _write_minimal_docx(docx_file)

    docs = load_documents(data_dir=tmp_path, parser_backend="fast")
    assert len(docs) == 1
    content = docs[0].page_content
    assert "# Chuong 3: Ket qua thuc nghiem" in content
    assert "| Model | Accuracy |" in content
    assert "| --- | --- |" in content
    assert "| CNN-Transformer | 96.8% |" in content
    assert docs[0].metadata["file_hash"]


def test_chunker_preserves_tables_repeats_headers_and_adds_prefix() -> None:
    rows = "\n".join(
        f"| Layer_{idx} | Output_shape_{idx} | Params_{idx * 100} |" for idx in range(1, 35)
    )
    md = (
        "# Architecture\n\n"
        "## Model Layers\n\n"
        "Overview of network layers.\n\n"
        "| Layer | Shape | Params |\n"
        "| --- | --- | --- |\n"
        f"{rows}"
    )
    doc = Document(page_content=md, metadata={"source": "spec.md", "page": 3})

    # Small chunk_size forces the large table to split across multiple table chunks
    chunks = split_documents(
        [doc],
        chunk_size=180,
        chunk_overlap=20,
        mode="semantic",
        embeddings=KeywordHashEmbeddings(),
        add_contextual_prefix=True,
    )

    table_chunks = [c for c in chunks if c.metadata.get("is_table") is True]
    assert len(table_chunks) >= 2
    for t_chunk in table_chunks:
        assert "[Tài liệu: spec.md | Mục: Architecture > Model Layers | Trang 3]" in (
            t_chunk.page_content
        )
        # Every split part of the table must retain the Markdown table header
        assert "| Layer | Shape | Params |\n| --- | --- | --- |" in t_chunk.page_content


def test_semantic_chunking_separates_distinct_topics() -> None:
    topic_a = (
        "Gradient descent updates weights using backpropagation derivatives. "
        "Learning rate controls gradient step optimization."
    )
    topic_b = (
        "SQLite relational database transactions ensure ACID durability. "
        "B-tree indexes speed up SQL table queries."
    )
    doc = Document(
        page_content=f"{topic_a} {topic_b}",
        metadata={"source": "study.txt", "page": 1},
    )
    chunks = split_documents(
        [doc],
        chunk_size=220,
        chunk_overlap=20,
        embeddings=KeywordHashEmbeddings(),
        mode="semantic",
        similarity_threshold=0.5,
    )
    assert len(chunks) >= 2


def test_incremental_sha256_sync_and_bm25_persistence(tmp_path: Path) -> None:
    data_dir = tmp_path / "TrainData"
    db_dir = tmp_path / "chroma_db"
    data_dir.mkdir()

    file_a = data_dir / "alpha.md"
    file_b = data_dir / "beta.md"
    file_a.write_text("# Alpha\nUniqueTokenAlpha neural architecture.", encoding="utf-8")
    file_b.write_text("# Beta\nUniqueTokenBeta quantum computing.", encoding="utf-8")

    embeddings = KeywordHashEmbeddings()
    bm25_path = resolve_bm25_path(persist_directory=db_dir, collection_name="p2_sync")

    # 1. Initial ingest
    s1 = run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="p2_sync",
        embeddings=embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )
    assert s1["added_files"] == 2
    assert s1["skipped_files"] == 0
    assert s1["bm25_chunks"] == 2
    assert bm25_path.exists()

    # BM25 disk search finds exact keyword
    bm25_hits = search_bm25_index("UniqueTokenBeta", top_k=2, index_path=bm25_path)
    assert len(bm25_hits) == 1
    assert bm25_hits[0].metadata["source"] == "beta.md"

    # 2. Second run without changes skips everything
    s2 = run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="p2_sync",
        embeddings=embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )
    assert s2["added_files"] == 0
    assert s2["modified_files"] == 0
    assert s2["skipped_files"] == 2
    assert s2["chunks"] == 0
    assert s2["bm25_chunks"] == 2

    # 3. Modify alpha.md and delete beta.md
    file_a.write_text("# Alpha v2\nUpdatedAlphaToken vision transformer.", encoding="utf-8")
    file_b.unlink()

    s3 = run_ingestion_pipeline(
        data_dir=data_dir,
        persist_directory=db_dir,
        collection_name="p2_sync",
        embeddings=embeddings,
        batch_delay=0.0,
        parser_backend="fast",
    )
    assert s3["modified_files"] == 1
    assert s3["deleted_files"] == 1
    assert s3["bm25_chunks"] == 1

    # Deleted file must be gone from both BM25 and ChromaDB
    assert search_bm25_index("UniqueTokenBeta", top_k=2, index_path=bm25_path) == []
    updated_hits = search_bm25_index("UpdatedAlphaToken", top_k=2, index_path=bm25_path)
    assert len(updated_hits) == 1

    chroma_docs = retrieve_documents(
        query="vision transformer",
        top_k=5,
        embeddings=embeddings,
        persist_directory=db_dir,
        collection_name="p2_sync",
    )
    assert all(d.metadata["source"] == "alpha.md" for d in chroma_docs)


def test_retry_backoff_recovers_from_transient_429() -> None:
    mock_store = MagicMock()
    mock_store.add_documents.side_effect = [
        RuntimeError("HTTP 429 Too Many Requests - rate limit exceeded"),
        RuntimeError("503 temporarily unavailable"),
        None,
    ]
    batch = [Document(page_content="test", metadata={"chunk_id": "c1"})]

    _add_batch_with_retry(
        vector_store=mock_store,
        batch=batch,
        ids=["c1"],
        max_retries=3,
        base_delay=0.01,
    )
    assert mock_store.add_documents.call_count == 3
