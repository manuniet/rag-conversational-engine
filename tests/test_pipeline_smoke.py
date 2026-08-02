"""End-to-end smoke test: builds a real index and runs one real model.

Skipped by default because it downloads/loads an actual Hugging Face model
(a few GB) and is slow. Run explicitly with:

    RUN_SMOKE_TESTS=1 pytest tests/test_pipeline_smoke.py
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SMOKE_TESTS") != "1",
    reason="set RUN_SMOKE_TESTS=1 to run this slow, model-downloading smoke test",
)


def test_chat_returns_grounded_answer_with_sources():
    from rag_engine import config
    from rag_engine.embeddings.embedder import get_default_embedder
    from rag_engine.indexing import load_or_build_vector_store
    from rag_engine.llm.hf_backend import get_llm_backend
    from rag_engine.pipeline import RAGConversationEngine
    from rag_engine.retrieval.retriever import Retriever

    embedder = get_default_embedder()
    vector_store = load_or_build_vector_store(embedder)
    retriever = Retriever(vector_store=vector_store, embedder=embedder)
    backend = get_llm_backend(config.DEFAULT_MODEL_KEY)
    engine = RAGConversationEngine(llm_backend=backend, retriever=retriever)

    result = engine.chat("smoke-test", "What is the fee for funding a payment with a credit card?")

    assert result.answer.strip()
    assert any(s["doc_id"] == "fees_and_limits" for s in result.sources)
