"""Sentence-embedding wrapper used for both document chunks and user queries."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from .. import config


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype="float32")
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()


@lru_cache(maxsize=1)
def get_default_embedder() -> Embedder:
    """Process-wide singleton so the embedding model is loaded only once."""
    return Embedder()
