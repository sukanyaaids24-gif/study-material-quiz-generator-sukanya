"""Document chunking with strict source filename and page number metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from rag.document_loader import ExtractedDocument


@dataclass
class DocumentChunk:
    """A text chunk linked to an exact source file and page number."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str
    citation: str

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "citation": self.citation,
        }


def format_citation(filename: str, page_number: int) -> str:
    """Format a citation strictly as [Source: filename.pdf, Page: 5]."""
    return f"[Source: {filename}, Page: {page_number}]"


def chunk_document(
    document: ExtractedDocument,
    *,
    doc_id: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[DocumentChunk]:
    """Split each page of an ExtractedDocument into overlapping chunks with citations."""
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if overlap >= size:
        overlap = max(0, size // 5)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[DocumentChunk] = []
    global_idx = 0
    for page in document.pages:
        page_text = page.text.strip()
        if not page_text:
            continue
        pieces = splitter.split_text(page_text)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            citation = format_citation(document.filename, page.page_number)
            chunk_id = f"{doc_id}__p{page.page_number}__c{global_idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    filename=document.filename,
                    file_type=document.file_type,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=cleaned,
                    citation=citation,
                )
            )
            global_idx += 1

    return chunks
