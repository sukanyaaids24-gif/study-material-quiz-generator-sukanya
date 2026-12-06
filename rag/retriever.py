"""End-to-end RAG ingestion and evidence retrieval."""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import get_settings
from database.db import DatabaseManager, get_db
from rag.chunker import DocumentChunk, chunk_document, format_citation
from rag.document_loader import extract_document
from rag.embeddings import EmbeddingService, get_embedding_service
from rag.vector_store import ChromaVectorStore


@dataclass
class RetrievedPassage:
    """A retrieved passage with verified source citation and similarity score."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    citation: str
    similarity: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "text": self.text,
            "citation": self.citation,
            "similarity": self.similarity,
        }


class RAGRetriever:
    """Coordinates document ingestion, embedding, storage, and grounded retrieval."""

    def __init__(
        self,
        *,
        db: Optional[DatabaseManager] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        embedder: Optional[EmbeddingService] = None,
    ) -> None:
        self.settings = get_settings()
        self.db = db or get_db()
        self.vector_store = vector_store or ChromaVectorStore()
        self.embedder = embedder or get_embedding_service()

    def ingest_file(
        self,
        file_path: Path,
        *,
        original_filename: Optional[str] = None,
        copy_to_uploads: bool = True,
    ) -> Dict[str, Any]:
        """Extract, chunk, embed, store in ChromaDB, and record in SQLite."""
        src_path = Path(file_path)
        display_name = original_filename or src_path.name
        doc_id = str(uuid.uuid4())

        extracted = extract_document(src_path, original_filename=display_name)
        stored_path = src_path
        if copy_to_uploads:
            self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{doc_id}_{Path(display_name).name}"
            stored_path = self.settings.upload_dir / safe_name
            if src_path.resolve() != stored_path.resolve():
                shutil.copy2(src_path, stored_path)

        chunks: List[DocumentChunk] = chunk_document(extracted, doc_id=doc_id)
        if not chunks:
            raise ValueError(f"Document '{display_name}' yielded 0 text chunks.")

        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)

        record = self.db.add_document(
            doc_id=doc_id,
            filename=extracted.filename,
            file_type=extracted.file_type,
            file_size_bytes=stored_path.stat().st_size,
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            file_path=str(stored_path),
            metadata={
                "total_chars": extracted.total_chars,
                "pdf_metadata": extracted.metadata,
                "pages": [{"page_number": p.page_number, "char_count": p.char_count} for p in extracted.pages],
            },
        )
        return record

    def delete_document(self, doc_id: str) -> bool:
        doc = self.db.get_document(doc_id)
        if not doc:
            return False
        self.vector_store.delete_by_doc_id(doc_id)
        file_p = Path(doc["file_path"])
        if file_p.exists() and self.settings.upload_dir.resolve() in file_p.resolve().parents:
            file_p.unlink(missing_ok=True)
        return self.db.delete_document(doc_id)

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        doc_ids: Optional[List[str]] = None,
        min_similarity: float = 0.0,
    ) -> List[RetrievedPassage]:
        """Retrieve relevant passages grounded in stored documents."""
        k = top_k if top_k is not None else self.settings.top_k_retrieval
        query_emb = self.embedder.embed_query(query)
        raw_hits = self.vector_store.query(query_embedding=query_emb, top_k=k, doc_ids=doc_ids)

        passages: List[RetrievedPassage] = []
        for hit in raw_hits:
            sim = float(hit.get("similarity", 0.0))
            if sim < min_similarity:
                continue
            meta = hit.get("metadata") or {}
            filename = str(meta.get("filename", "unknown"))
            page_number = int(meta.get("page_number", 1))
            citation = str(meta.get("citation") or format_citation(filename, page_number))
            passages.append(
                RetrievedPassage(
                    chunk_id=str(hit.get("chunk_id", "")),
                    doc_id=str(meta.get("doc_id", "")),
                    filename=filename,
                    page_number=page_number,
                    text=str(hit.get("text", "")),
                    citation=citation,
                    similarity=sim,
                )
            )
        return passages

    @staticmethod
    def format_evidence_block(passages: List[RetrievedPassage | Dict[str, Any]]) -> str:
        """Render retrieved passages with explicit source citations for agent prompts."""
        if not passages:
            return "NO RETRIEVED PASSAGES FOUND."

        blocks: List[str] = []
        for idx, item in enumerate(passages, start=1):
            p = item.to_dict() if isinstance(item, RetrievedPassage) else item
            blocks.append(
                f"--- Evidence #{idx} | {p['citation']} | Similarity: {p.get('similarity', 0.0):.3f} ---\n"
                f"{p['text']}"
            )
        return "\n\n".join(blocks)
