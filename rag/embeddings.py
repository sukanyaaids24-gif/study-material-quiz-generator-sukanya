"""Local embedding generation using Sentence Transformers."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from sentence_transformers import SentenceTransformer

from config import get_settings

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}
_CACHE_LOCK = threading.Lock()


class EmbeddingService:
    """Wrapper around SentenceTransformer for consistent normalized embeddings."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or get_settings().embedding_model

    def _get_model(self) -> SentenceTransformer:
        with _CACHE_LOCK:
            if self.model_name not in _MODEL_CACHE:
                try:
                    _MODEL_CACHE[self.model_name] = SentenceTransformer(
                        self.model_name, local_files_only=True
                    )
                except Exception:
                    _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
            return _MODEL_CACHE[self.model_name]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> List[float]:
        if not query or not query.strip():
            raise ValueError("Query text for embedding cannot be empty.")
        return self.embed_texts([query.strip()])[0]


def get_embedding_service(model_name: Optional[str] = None) -> EmbeddingService:
    """Return an EmbeddingService instance."""
    return EmbeddingService(model_name=model_name)
