"""ChromaDB vector storage wrapper for document chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from config import get_settings
from rag.chunker import DocumentChunk


class ChromaVectorStore:
    """Persistent ChromaDB collection storing chunk text, metadata, and embeddings."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir else settings.chroma_persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[c.to_metadata() for c in chunks],
        )
        return len(chunks)

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 8,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        total = self._collection.count()
        if total == 0:
            return []

        where_filter: Optional[Dict[str, Any]] = None
        if doc_ids:
            if len(doc_ids) == 1:
                where_filter = {"doc_id": doc_ids[0]}
            else:
                where_filter = {"doc_id": {"$in": doc_ids}}

        n_results = min(max(top_k, 1), total)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]
        ids = (raw.get("ids") or [[]])[0]

        results: List[Dict[str, Any]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist)) if dist is not None else 0.0
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": meta or {},
                    "distance": float(dist) if dist is not None else 1.0,
                    "similarity": round(similarity, 4),
                }
            )
        return results

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._collection.count()
