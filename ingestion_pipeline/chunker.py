from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+(?:\s*:?-{3,}:?\s*)?\|?\s*$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…\n])\s+")


@dataclass(frozen=True)
class _MarkdownBlock:
    kind: str  # "prose" | "table"
    text: str
    section: str


def _make_chunk_id(source: str, page: int, chunk_index: int, content: str) -> str:
    digest = hashlib.sha256(
        f"{source}:{page}:{chunk_index}:{content}".encode("utf-8")
    ).hexdigest()
    return f"{source}-p{page}-c{chunk_index}-{digest[:12]}"


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _is_table_start(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    header_line = lines[idx].strip()
    sep_line = lines[idx + 1].strip()
    return "|" in header_line and bool(_TABLE_SEP_RE.match(sep_line))


def _parse_markdown_blocks(text: str, initial_section: str = "") -> list[_MarkdownBlock]:
    """Split Markdown content into prose and table blocks while tracking headings."""
    lines = text.splitlines()
    headings: dict[int, str] = {}
    active_section = initial_section

    blocks: list[_MarkdownBlock] = []
    prose_buf: list[str] = []
    prose_section = active_section

    def flush_prose() -> None:
        nonlocal prose_buf
        joined = "\n".join(prose_buf).strip()
        if joined:
            blocks.append(
                _MarkdownBlock(kind="prose", text=joined, section=prose_section)
            )
        prose_buf = []

    idx = 0
    while idx < len(lines):
        line = lines[idx]

        # Check for Markdown heading
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            flush_prose()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            headings = {lvl: val for lvl, val in headings.items() if lvl < level}
            headings[level] = title
            active_section = " > ".join(headings[k] for k in sorted(headings))
            prose_section = active_section
            prose_buf.append(line)
            idx += 1
            continue

        # Check for Markdown table block
        if _is_table_start(lines, idx):
            flush_prose()
            table_lines = [lines[idx], lines[idx + 1]]
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                table_lines.append(lines[idx])
                idx += 1
            blocks.append(
                _MarkdownBlock(
                    kind="table",
                    text="\n".join(table_lines).strip(),
                    section=active_section,
                )
            )
            prose_section = active_section
            continue

        if not prose_buf:
            prose_section = active_section
        prose_buf.append(line)
        idx += 1

    flush_prose()
    return blocks


def _chunk_table_block(table_text: str, max_table_chars: int) -> list[str]:
    """Preserve Markdown tables whole, or split by rows repeating the header."""
    if len(table_text) <= max_table_chars:
        return [table_text]

    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_text]

    header_prefix = f"{lines[0]}\n{lines[1]}"
    data_rows = lines[2:]

    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_prefix)

    for row in data_rows:
        projected = current_len + 1 + len(row)
        if current_rows and projected > max_table_chars:
            chunks.append(header_prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_prefix) + 1 + len(row)
        else:
            current_rows.append(row)
            current_len = projected

    if current_rows:
        chunks.append(header_prefix + "\n" + "\n".join(current_rows))

    return chunks


def _semantic_split_prose(
    text: str,
    embeddings: Embeddings,
    chunk_size: int,
    chunk_overlap: int,
    similarity_threshold: float,
) -> list[str]:
    """Group sentences by embedding cosine similarity while respecting chunk_size."""
    if len(text) <= chunk_size:
        return [text]

    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    units: list[str] = []
    for sent in raw_sentences:
        if len(sent) > chunk_size:
            units.extend(fallback_splitter.split_text(sent))
        else:
            units.append(sent)

    if len(units) <= 1:
        return units or [text]

    vectors = embeddings.embed_documents(units)
    min_chunk_chars = max(60, chunk_size // 5)

    grouped: list[str] = []
    current_units: list[str] = [units[0]]
    current_len = len(units[0])

    for idx in range(1, len(units)):
        unit = units[idx]
        sim = _cosine_similarity(vectors[idx - 1], vectors[idx])
        projected_len = current_len + 1 + len(unit)

        should_split = projected_len > chunk_size or (
            sim < similarity_threshold and current_len >= min_chunk_chars
        )
        if should_split:
            grouped.append(" ".join(current_units).strip())
            current_units = [unit]
            current_len = len(unit)
        else:
            current_units.append(unit)
            current_len = projected_len

    if current_units:
        grouped.append(" ".join(current_units).strip())

    return [g for g in grouped if g]


def format_contextual_prefix(source: str, page: int, section: str = "") -> str:
    """Create a contextual header prefix to ground each chunk before embedding."""
    if section:
        return f"[Tài liệu: {source} | Mục: {section} | Trang {page}]"
    return f"[Tài liệu: {source} | Trang {page}]"


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embeddings: Embeddings | None = None,
    mode: str | None = None,
    similarity_threshold: float | None = None,
    add_contextual_prefix: bool | None = None,
) -> list[Document]:
    """Split documents with table preservation, semantic grouping, and contextual prefixes."""
    if not documents:
        return []

    effective_size = chunk_size if chunk_size is not None else settings.chunk_size
    effective_overlap = (
        chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    )
    effective_mode = (mode or settings.chunker_mode).strip().lower()
    effective_sim = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.semantic_similarity_threshold
    )
    use_prefix = (
        add_contextual_prefix
        if add_contextual_prefix is not None
        else settings.enable_contextual_prefix
    )

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_size,
        chunk_overlap=effective_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    max_table_chars = max(effective_size * 2, 1200)

    chunks: list[Document] = []
    active_section_by_source: dict[str, str] = {}

    for doc in documents:
        base_meta = dict(doc.metadata)
        source = str(base_meta.get("source", "unknown"))
        page = int(base_meta.get("page", 1))
        carry_section = str(
            base_meta.get("section") or active_section_by_source.get(source, "")
        )

        blocks = _parse_markdown_blocks(doc.page_content, initial_section=carry_section)
        if blocks:
            active_section_by_source[source] = blocks[-1].section

        for block in blocks:
            if block.kind == "table":
                piece_texts = _chunk_table_block(block.text, max_table_chars=max_table_chars)
                is_table = True
            elif effective_mode == "semantic" and embeddings is not None:
                piece_texts = _semantic_split_prose(
                    text=block.text,
                    embeddings=embeddings,
                    chunk_size=effective_size,
                    chunk_overlap=effective_overlap,
                    similarity_threshold=effective_sim,
                )
                is_table = False
            else:
                piece_texts = recursive_splitter.split_text(block.text)
                is_table = False

            for piece in piece_texts:
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue

                if use_prefix and not cleaned_piece.startswith("[Tài liệu:"):
                    header = format_contextual_prefix(source, page, block.section)
                    final_content = f"{header}\n{cleaned_piece}"
                else:
                    final_content = cleaned_piece

                idx = len(chunks)
                meta = dict(base_meta)
                meta["section"] = block.section
                meta["is_table"] = is_table
                meta["chunk_index"] = idx
                meta["chunk_id"] = _make_chunk_id(source, page, idx, final_content)
                chunks.append(Document(page_content=final_content, metadata=meta))

    return chunks
