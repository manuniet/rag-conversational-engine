"""Top-k semantic retrieval with a minimum-score cutoff."""
from __future__ import annotations

from dataclasses import dataclass

from .. import config
from ..embeddings.embedder import Embedder
from .vector_store import IndexedChunk, VectorStore


@dataclass
class RetrievedChunk:
    chunk: IndexedChunk
    score: float


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        top_k: int = config.TOP_K,
        score_threshold: float = config.RETRIEVAL_SCORE_THRESHOLD,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        query_embedding = self.embedder.encode([query])[0]
        results = self.vector_store.search(query_embedding, self.top_k)
        return [
            RetrievedChunk(chunk=chunk, score=score)
            for chunk, score in results
            if score >= self.score_threshold
        ]
