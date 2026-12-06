"""Document validation and text extraction for PDF, DOCX, and TXT files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pymupdf
from docx import Document as DocxDocument

from config import ALLOWED_EXTENSIONS, get_settings


@dataclass
class ExtractedPage:
    """Represents extracted text for a single page (1-indexed)."""

    page_number: int
    text: str
    char_count: int = 0

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class ExtractedDocument:
    """Complete extracted document preserving page boundaries."""

    filename: str
    file_type: str
    pages: List[ExtractedPage] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.text.strip())

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_upload_file(filename: str, size_bytes: int, max_size_mb: Optional[int] = None) -> str:
    """Validate file extension and size; returns normalized extension (e.g. '.pdf')."""
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: {allowed}")

    if size_bytes <= 0:
        raise ValueError(f"File '{filename}' is empty (0 bytes).")

    limit_mb = max_size_mb if max_size_mb is not None else get_settings().max_upload_size_mb
    limit_bytes = limit_mb * 1024 * 1024
    if size_bytes > limit_bytes:
        raise ValueError(
            f"File '{filename}' exceeds maximum allowed size of {limit_mb} MB "
            f"({size_bytes / (1024 * 1024):.2f} MB)."
        )
    return ext


def extract_pdf(file_path: Path, filename: Optional[str] = None) -> ExtractedDocument:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    display_name = filename or file_path.name
    pages: List[ExtractedPage] = []
    pdf_meta: Dict[str, str] = {}

    with pymupdf.open(str(file_path)) as doc:
        raw_meta = doc.metadata or {}
        pdf_meta = {str(k): str(v) for k, v in raw_meta.items() if v}
        for idx, page in enumerate(doc):
            raw_text = page.get_text("text") or ""
            cleaned = _clean_text(raw_text)
            pages.append(ExtractedPage(page_number=idx + 1, text=cleaned))

    non_empty = [p for p in pages if p.text.strip()]
    if not non_empty:
        raise ValueError(f"No extractable text found in PDF '{display_name}'.")

    return ExtractedDocument(
        filename=display_name,
        file_type="pdf",
        pages=pages,
        metadata=pdf_meta,
    )


def extract_docx(file_path: Path, filename: Optional[str] = None) -> ExtractedDocument:
    """Extract text from a DOCX file, honoring explicit page breaks or logical pagination."""
    display_name = filename or file_path.name
    doc = DocxDocument(str(file_path))

    page_buffers: List[List[str]] = [[]]
    words_in_current_page = 0
    approx_words_per_page = 450

    for para in doc.paragraphs:
        # Check for explicit Word page breaks inside paragraph XML
        has_page_break = False
        xml_str = para._element.xml
        if 'w:type="page"' in xml_str or "lastRenderedPageBreak" in xml_str:
            has_page_break = True

        text = _clean_text(para.text)
        if has_page_break and page_buffers[-1]:
            page_buffers.append([])
            words_in_current_page = 0

        if text:
            page_buffers[-1].append(text)
            words_in_current_page += len(text.split())
            if words_in_current_page >= approx_words_per_page:
                page_buffers.append([])
                words_in_current_page = 0

    for table in doc.tables:
        table_lines: List[str] = []
        for row in table.rows:
            cells = [_clean_text(cell.text) for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                table_lines.append(row_text)
        if table_lines:
            page_buffers[-1].append("\n".join(table_lines))

    pages = [
        ExtractedPage(page_number=i + 1, text=_clean_text("\n\n".join(buf)))
        for i, buf in enumerate(page_buffers)
        if _clean_text("\n\n".join(buf))
    ]
    if not pages:
        raise ValueError(f"No extractable text found in DOCX '{display_name}'.")

    return ExtractedDocument(
        filename=display_name,
        file_type="docx",
        pages=pages,
        metadata={},
    )


def extract_txt(file_path: Path, filename: Optional[str] = None) -> ExtractedDocument:
    """Extract text from a TXT file, splitting on form feeds or logical ~2500-char pages."""
    display_name = filename or file_path.name
    raw_bytes = file_path.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("latin-1", errors="replace")

    if "\f" in raw_text:
        segments = raw_text.split("\f")
        pages = [
            ExtractedPage(page_number=idx + 1, text=_clean_text(seg))
            for idx, seg in enumerate(segments)
            if _clean_text(seg)
        ]
    else:
        cleaned = _clean_text(raw_text)
        if not cleaned:
            raise ValueError(f"No extractable text found in TXT '{display_name}'.")

        paragraphs = cleaned.split("\n\n")
        pages_text: List[str] = []
        current: List[str] = []
        current_len = 0
        max_page_chars = 2500

        for para in paragraphs:
            if current and current_len + len(para) > max_page_chars:
                pages_text.append("\n\n".join(current))
                current = [para]
                current_len = len(para)
            else:
                current.append(para)
                current_len += len(para) + 2

        if current:
            pages_text.append("\n\n".join(current))

        pages = [ExtractedPage(page_number=idx + 1, text=t) for idx, t in enumerate(pages_text)]

    if not pages:
        raise ValueError(f"No extractable text found in TXT '{display_name}'.")

    return ExtractedDocument(
        filename=display_name,
        file_type="txt",
        pages=pages,
        metadata={},
    )


def extract_document(file_path: Path, original_filename: Optional[str] = None) -> ExtractedDocument:
    """Validate and extract text from PDF, DOCX, or TXT while preserving page numbers."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    display_name = original_filename or path.name
    ext = validate_upload_file(display_name, path.stat().st_size)

    if ext == ".pdf":
        return extract_pdf(path, filename=display_name)
    if ext == ".docx":
        return extract_docx(path, filename=display_name)
    if ext == ".txt":
        return extract_txt(path, filename=display_name)
    raise ValueError(f"Unsupported file extension: {ext}")
