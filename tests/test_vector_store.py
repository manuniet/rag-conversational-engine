from __future__ import annotations

import numpy as np

from rag_engine.retrieval.vector_store import IndexedChunk, VectorStore


def _make_chunk(chunk_id: str, doc_id: str = "doc") -> IndexedChunk:
    return IndexedChunk(
        chunk_id=chunk_id, doc_id=doc_id, chunk_index=0, section_title="", text=f"text {chunk_id}"
    )


def test_search_returns_nearest_neighbor_first():
    store = VectorStore(dimension=3)
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype="float32",
    )
    chunks = [_make_chunk("a"), _make_chunk("b"), _make_chunk("c")]
    store.add(embeddings, chunks)

    query = np.array([0.9, 0.1, 0.0], dtype="float32")
    results = store.search(query, top_k=2)

    assert len(results) == 2
    assert results[0][0].chunk_id == "a"
    assert results[0][1] > results[1][1]


def test_search_on_empty_store_returns_empty_list():
    store = VectorStore(dimension=3)
    results = store.search(np.array([1.0, 0.0, 0.0], dtype="float32"), top_k=5)
    assert results == []


def test_save_and_load_round_trip(tmp_path):
    store = VectorStore(dimension=2)
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    chunks = [_make_chunk("x"), _make_chunk("y")]
    store.add(embeddings, chunks)

    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)

    assert loaded.dimension == 2
    assert [c.chunk_id for c in loaded.chunks] == ["x", "y"]
    results = loaded.search(np.array([1.0, 0.0], dtype="float32"), top_k=1)
    assert results[0][0].chunk_id == "x"
