"""Glue between ingestion, embeddings, and the vector store: builds the FAISS
index from the knowledge base, or loads a previously built one from disk.
"""
from __future__ import annotations

from pathlib import Path

from . import config
from .embeddings.embedder import Embedder
from .ingestion.chunker import chunk_document
from .ingestion.loader import load_markdown_documents
from .retrieval.vector_store import IndexedChunk, VectorStore


def build_vector_store(
    embedder: Embedder,
    knowledge_base_dir: Path = config.KNOWLEDGE_BASE_DIR,
) -> tuple[VectorStore, dict[str, int]]:
    documents = load_markdown_documents(knowledge_base_dir)
    if not documents:
        raise FileNotFoundError(f"No .md documents found in {knowledge_base_dir}")

    all_chunks = []
    chunk_counts: dict[str, int] = {}
    for doc in documents:
        doc_chunks = chunk_document(
            doc,
            target_words=config.CHUNK_TARGET_WORDS,
            overlap_words=config.CHUNK_OVERLAP_WORDS,
            max_words=config.CHUNK_MAX_WORDS,
            embed_fn=embedder.encode,
            similarity_threshold=config.SEMANTIC_MERGE_SIMILARITY_THRESHOLD,
        )
        all_chunks.extend(doc_chunks)
        chunk_counts[doc.doc_id] = len(doc_chunks)

    embeddings = embedder.encode([c.text for c in all_chunks])

    store = VectorStore(dimension=embedder.dimension)
    indexed_chunks = [
        IndexedChunk(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            chunk_index=c.chunk_index,
            section_title=c.section_title,
            text=c.text,
        )
        for c in all_chunks
    ]
    store.add(embeddings, indexed_chunks)
    return store, chunk_counts


def load_or_build_vector_store(
    embedder: Embedder,
    index_dir: Path = config.INDEX_DIR,
    knowledge_base_dir: Path = config.KNOWLEDGE_BASE_DIR,
) -> VectorStore:
    if (index_dir / VectorStore.INDEX_FILENAME).exists():
        return VectorStore.load(index_dir)
    store, _ = build_vector_store(embedder, knowledge_base_dir)
    store.save(index_dir)
    return store
