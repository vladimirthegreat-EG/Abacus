"""Embedding generation using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default model — fast, 384-dim, good for retrieval
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingEngine:
    """Generate embeddings for text chunks using sentence-transformers."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded (dim=%d)", self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Embed a list of texts, returning an (N, dim) array."""
        if not texts:
            return np.array([])
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 100)

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        return self.model.encode([text])[0]
