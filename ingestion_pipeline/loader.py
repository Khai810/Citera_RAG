from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from config import settings
from ingestion_pipeline.tracker import compute_file_sha256

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docling_available() -> bool:
    return importlib.util.find_spec("docling") is not None


def load_with_docling(file_path: Path, file_hash: str = "") -> list[Document]:
    """Parse PDF or DOCX into layout-preserving Markdown using Docling."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    doc = result.document

    num_pages_fn = getattr(doc, "num_pages", None)
    total_pages = num_pages_fn() if callable(num_pages_fn) else 0

    documents: list[Document] = []
    if isinstance(total_pages, int) and total_pages > 0:
        for page_no in range(1, total_pages + 1):
            try:
                md = doc.export_to_markdown(page_no=page_no).strip()
            except TypeError:
                md = ""
                break
            if md:
                documents.append(
                    Document(
                        page_content=md,
                        metadata={
                            "source": file_path.name,
                            "file_path": str(file_path.resolve()),
                            "page": page_no,
                            "file_hash": file_hash,
                            "parser": "docling",
                        },
                    )
                )
        if documents:
            return documents

    full_md = doc.export_to_markdown().strip()
    if not full_md:
        return []

    return [
        Document(
            page_content=full_md,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path.resolve()),
                "page": 1,
                "file_hash": file_hash,
                "parser": "docling",
            },
        )
    ]


def load_pdf_file(file_path: Path, file_hash: str = "") -> list[Document]:
    """Read a PDF file page-by-page using pypdf and attach 1-based page metadata."""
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
                    "file_hash": file_hash,
                    "parser": "pypdf",
                },
            )
        )

    return documents


def _extract_docx_paragraph(elem: ET.Element) -> tuple[str, bool]:
    """Convert a Word `<w:p>` element into Markdown heading/list/text + page-break flag."""
    has_page_break = False
    for br in elem.iter(f"{_WORD_NS}br"):
        if br.attrib.get(f"{_WORD_NS}type") == "page":
            has_page_break = True
    if elem.find(f".//{_WORD_NS}lastRenderedPageBreak") is not None:
        has_page_break = True

    texts = [node.text for node in elem.iter(f"{_WORD_NS}t") if node.text]
    line = "".join(texts).strip()
    if not line:
        return "", has_page_break

    p_pr = elem.find(f"{_WORD_NS}pPr")
    prefix = ""
    if p_pr is not None:
        p_style = p_pr.find(f"{_WORD_NS}pStyle")
        style_val = (
            p_style.attrib.get(f"{_WORD_NS}val", "") if p_style is not None else ""
        )
        lower_style = style_val.lower()
        if lower_style == "title":
            prefix = "# "
        elif lower_style.startswith("heading"):
            digits = "".join(ch for ch in lower_style if ch.isdigit())
            level = min(6, max(1, int(digits))) if digits else 2
            prefix = "#" * level + " "
        elif p_pr.find(f"{_WORD_NS}numPr") is not None:
            prefix = "- "

    return f"{prefix}{line}", has_page_break


def _extract_docx_table(tbl_elem: ET.Element) -> str:
    """Convert a Word `<w:tbl>` element into a GitHub-Flavored Markdown table."""
    rows: list[list[str]] = []
    for tr in tbl_elem.findall(f"{_WORD_NS}tr"):
        cells: list[str] = []
        for tc in tr.findall(f"{_WORD_NS}tc"):
            para_texts: list[str] = []
            for p in tc.findall(f"{_WORD_NS}p"):
                run_text = "".join(
                    node.text for node in p.iter(f"{_WORD_NS}t") if node.text
                ).strip()
                if run_text:
                    para_texts.append(run_text)
            cell_str = " ".join(para_texts).replace("|", "\\|").strip()
            cells.append(cell_str)
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    normalized = [r + [""] * (col_count - len(r)) for r in rows]

    header = "| " + " | ".join(normalized[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, separator, *body])


def load_docx_file(file_path: Path, file_hash: str = "") -> list[Document]:
    """Parse a DOCX file into structured Markdown preserving headings, lists, and tables."""
    with zipfile.ZipFile(file_path) as archive:
        if "word/document.xml" not in archive.namelist():
            return []
        xml_bytes = archive.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    body = root.find(f"{_WORD_NS}body")
    if body is None:
        return []

    pages: list[list[str]] = [[]]
    for child in body:
        if child.tag == f"{_WORD_NS}p":
            md_line, page_break = _extract_docx_paragraph(child)
            if page_break and pages[-1]:
                pages.append([])
            if md_line:
                pages[-1].append(md_line)
        elif child.tag == f"{_WORD_NS}tbl":
            md_table = _extract_docx_table(child)
            if md_table:
                pages[-1].append(md_table)

    documents: list[Document] = []
    for page_num, blocks in enumerate(pages, start=1):
        content = "\n\n".join(blocks).strip()
        if not content:
            continue
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path.resolve()),
                    "page": page_num,
                    "file_hash": file_hash,
                    "parser": "docx_xml",
                },
            )
        )

    return documents


def load_text_file(file_path: Path, file_hash: str = "") -> list[Document]:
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
                "file_hash": file_hash,
                "parser": "text",
            },
        )
    ]


def list_supported_files(data_dir: Path | None = None) -> list[Path]:
    """Return sorted supported files (.pdf, .docx, .txt, .md) inside data_dir."""
    target_dir = Path(data_dir or settings.train_data_path)
    if not target_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {target_dir}")

    return sorted(
        path
        for path in target_dir.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_single_file(
    file_path: Path,
    parser_backend: str | None = None,
    file_hash: str | None = None,
) -> list[Document]:
    """Load one file using Docling (when enabled/available) or fast structured parser."""
    ext = file_path.suffix.lower()
    digest = file_hash or compute_file_sha256(file_path)

    if ext in {".txt", ".md"}:
        return load_text_file(file_path, file_hash=digest)

    backend = (parser_backend or settings.parser_backend).strip().lower()
    if backend not in {"auto", "docling", "fast"}:
        raise ValueError(
            f"Unsupported PARSER_BACKEND='{backend}'. Use 'auto', 'docling', or 'fast'."
        )

    if backend == "docling":
        if not _docling_available():
            raise RuntimeError(
                "PARSER_BACKEND='docling' requires the `docling` package to be installed."
            )
        return load_with_docling(file_path, file_hash=digest)

    if backend == "auto" and _docling_available():
        try:
            docs = load_with_docling(file_path, file_hash=digest)
            if docs:
                return docs
        except Exception:
            pass

    if ext == ".pdf":
        return load_pdf_file(file_path, file_hash=digest)
    if ext == ".docx":
        return load_docx_file(file_path, file_hash=digest)
    return []


def load_documents(
    data_dir: Path | None = None,
    files: list[Path] | None = None,
    parser_backend: str | None = None,
    file_hashes: dict[str, str] | None = None,
) -> list[Document]:
    """Load supported study materials (.pdf, .docx, .txt, .md)."""
    target_files = files if files is not None else list_supported_files(data_dir=data_dir)
    hashes = file_hashes or {}

    all_docs: list[Document] = []
    for file_path in target_files:
        all_docs.extend(
            load_single_file(
                file_path=file_path,
                parser_backend=parser_backend,
                file_hash=hashes.get(file_path.name),
            )
        )

    return all_docs
