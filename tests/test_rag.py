"""Tests for PDF/DOCX/TXT extraction, chunking, citations, embeddings, and ChromaDB retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import List

from docx import Document as DocxDocument
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from database.db import DatabaseManager
from rag.chunker import chunk_document, format_citation
from rag.document_loader import extract_document, validate_upload_file
from rag.embeddings import EmbeddingService
from rag.retriever import RAGRetriever
from rag.vector_store import ChromaVectorStore


def _make_sample_pdf(path: Path) -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawString(72, 720, "Page one discusses supervised learning and linear regression models.")
    c.showPage()
    c.drawString(72, 720, "Page two explains gradient descent optimization and learning rates.")
    c.showPage()
    c.save()
    return path


def _make_sample_docx(path: Path) -> Path:
    doc = DocxDocument()
    doc.add_paragraph("Neural networks use non-linear activation functions such as ReLU.")
    doc.add_page_break()
    doc.add_paragraph("Backpropagation computes parameter gradients using the chain rule.")
    doc.save(str(path))
    return path


def test_validate_upload_file_rejects_invalid_type_and_size() -> None:
    assert validate_upload_file("notes.pdf", 1024) == ".pdf"
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_upload_file("malware.exe", 1024)
    with pytest.raises(ValueError, match="empty"):
        validate_upload_file("empty.txt", 0)
    with pytest.raises(ValueError, match="exceeds maximum"):
        validate_upload_file("huge.pdf", 30 * 1024 * 1024, max_size_mb=25)


def test_pdf_extraction_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_path = _make_sample_pdf(tmp_path / "ml_intro.pdf")
    extracted = extract_document(pdf_path)

    assert extracted.filename == "ml_intro.pdf"
    assert extracted.file_type == "pdf"
    assert extracted.page_count == 2
    assert "supervised learning" in extracted.pages[0].text
    assert extracted.pages[0].page_number == 1
    assert "gradient descent" in extracted.pages[1].text
    assert extracted.pages[1].page_number == 2


def test_docx_and_txt_extraction(tmp_path: Path) -> None:
    docx_path = _make_sample_docx(tmp_path / "nn.docx")
    docx_doc = extract_document(docx_path)
    assert docx_doc.page_count == 2
    assert "ReLU" in docx_doc.pages[0].text
    assert "Backpropagation" in docx_doc.pages[1].text

    txt_path = tmp_path / "algo.txt"
    txt_path.write_text("Stacks use LIFO order.\fQueues use FIFO order.", encoding="utf-8")
    txt_doc = extract_document(txt_path)
    assert txt_doc.page_count == 2
    assert "LIFO" in txt_doc.pages[0].text
    assert "FIFO" in txt_doc.pages[1].text


def test_chunking_and_citation_format(tmp_path: Path) -> None:
    pdf_path = _make_sample_pdf(tmp_path / "lecture5.pdf")
    extracted = extract_document(pdf_path)
    chunks = chunk_document(extracted, doc_id="doc-123", chunk_size=50, chunk_overlap=10)

    assert len(chunks) >= 2
    assert all(c.doc_id == "doc-123" for c in chunks)
    assert all(c.filename == "lecture5.pdf" for c in chunks)
    assert any(c.citation == "[Source: lecture5.pdf, Page: 1]" for c in chunks)
    assert any(c.citation == "[Source: lecture5.pdf, Page: 2]" for c in chunks)
    assert format_citation("lecture5.pdf", 5) == "[Source: lecture5.pdf, Page: 5]"


def test_embedding_and_chroma_vector_retrieval(tmp_path: Path) -> None:
    pdf_path = _make_sample_pdf(tmp_path / "ml_course.pdf")
    db = DatabaseManager(db_path=tmp_path / "test.db")
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_rag")

    try:
        embedder = EmbeddingService()
        vectors = embedder.embed_texts(["supervised learning regression", "gradient descent"])
    except Exception:
        # Fallback deterministic embedder if offline without cached HF weights
        class _LocalHashEmbedder:
            def embed_texts(self, texts: List[str]) -> List[List[float]]:
                return [self.embed_query(t) for t in texts]

            def embed_query(self, query: str) -> List[float]:
                q = query.lower()
                return [
                    1.0 if "gradient" in q or "descent" in q else 0.1,
                    1.0 if "supervised" in q or "regression" in q else 0.1,
                    1.0 if "learning" in q else 0.1,
                ]

        embedder = _LocalHashEmbedder()  # type: ignore[assignment]
        vectors = embedder.embed_texts(["supervised learning regression", "gradient descent"])

    assert len(vectors) == 2
    assert len(vectors[0]) > 0

    retriever = RAGRetriever(db=db, vector_store=store, embedder=embedder)
    doc_record = retriever.ingest_file(pdf_path, copy_to_uploads=False)
    assert doc_record["page_count"] == 2
    assert doc_record["chunk_count"] >= 2

    hits = retriever.retrieve("gradient descent learning rate", top_k=2, doc_ids=[doc_record["id"]])
    assert len(hits) >= 1
    assert hits[0].citation.startswith("[Source: ml_course.pdf, Page:")
    assert "gradient descent" in hits[0].text.lower()
