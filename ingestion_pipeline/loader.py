from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from config import settings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def load_pdf_file(file_path: Path) -> list[Document]:
    """Read a PDF file page-by-page and attach 1-based page metadata."""
    reader = PdfReader(str(file_path))
    documents: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = raw_text.strip()
        if not cleaned_text:
            continue

        documents.append(
            Document(
                page_content=cleaned_text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path.resolve()),
                    "page": page_num,
                },
            )
        )

    return documents


def load_text_file(file_path: Path) -> list[Document]:
    """Read a UTF-8 plain text or Markdown file as a single-page Document."""
    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path.resolve()),
                "page": 1,
            },
        )
    ]


def load_documents(data_dir: Path | None = None) -> list[Document]:
    """Load all supported study materials (.pdf, .txt, .md) from a directory."""
    target_dir = Path(data_dir or settings.train_data_path)
    if not target_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {target_dir}")

    files = sorted(
        path
        for path in target_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    all_docs: list[Document] = []
    for file_path in files:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            all_docs.extend(load_pdf_file(file_path))
        elif ext in {".txt", ".md"}:
            all_docs.extend(load_text_file(file_path))

    return all_docs
