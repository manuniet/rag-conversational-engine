"""FAISS-backed vector store for chunk embeddings."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section_title: str
    text: str


class VectorStore:
    """Wraps a FAISS flat inner-product index.

    Embeddings are expected to already be L2-normalized (see Embedder), so
    inner product is equivalent to cosine similarity.
    """

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.json"

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[IndexedChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[IndexedChunk]) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of embeddings must match number of chunks")
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[IndexedChunk, float]]:
        if self.index.ntotal == 0:
            return []
        query = query_embedding.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results: list[tuple[IndexedChunk, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / self.INDEX_FILENAME))
        metadata = [asdict(chunk) for chunk in self.chunks]
        (directory / self.METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        index = faiss.read_index(str(directory / cls.INDEX_FILENAME))
        metadata = json.loads((directory / cls.METADATA_FILENAME).read_text(encoding="utf-8"))
        store = cls(dimension=index.d)
        store.index = index
        store.chunks = [IndexedChunk(**item) for item in metadata]
        return store
