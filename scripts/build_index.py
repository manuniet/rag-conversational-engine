"""Builds the FAISS index from data/knowledge_base and saves it to data/index.

Usage: python scripts/build_index.py
"""
from __future__ import annotations

from rag_engine import config
from rag_engine.embeddings.embedder import get_default_embedder
from rag_engine.indexing import build_vector_store


def main() -> None:
    embedder = get_default_embedder()
    print(f"Loading documents from {config.KNOWLEDGE_BASE_DIR} ...")
    store, chunk_counts = build_vector_store(embedder)

    print("\nChunk counts per document:")
    for doc_id, count in chunk_counts.items():
        print(f"  {doc_id}: {count} chunks")
    print(f"\nTotal chunks indexed: {len(store.chunks)}")

    store.save(config.INDEX_DIR)
    print(f"Saved FAISS index to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
