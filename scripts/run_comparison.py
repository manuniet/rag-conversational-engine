"""Runs the same sample prompts through every configured model and prints the
answers side by side -- a quick demonstration of the dissertation's
"Comparative analysis of at least two language model implementations"
objective, without running the full evaluation suite in eval/run_eval.py.

Usage: python scripts/run_comparison.py
"""
from __future__ import annotations

from rag_engine import config
from rag_engine.embeddings.embedder import get_default_embedder
from rag_engine.indexing import load_or_build_vector_store
from rag_engine.llm.hf_backend import get_llm_backend, unload_llm_backend
from rag_engine.pipeline import RAGConversationEngine
from rag_engine.retrieval.retriever import Retriever

SAMPLE_QUESTIONS = [
    "How long do I have to file a dispute after a transaction?",
    "What is the fee for funding a payment with a credit card?",
    "How does two-factor authentication protect my account?",
    "What is the standard API rate limit and what happens if I exceed it?",
]


def main() -> None:
    embedder = get_default_embedder()
    vector_store = load_or_build_vector_store(embedder)
    retriever = Retriever(vector_store=vector_store, embedder=embedder)

    answers_by_model: dict[str, list[str]] = {}
    latency_by_model: dict[str, list[float]] = {}

    for model_key in config.LLM_MODELS:
        print(f"\nLoading {model_key} ({config.LLM_MODELS[model_key]}) ...")
        backend = get_llm_backend(model_key)
        engine = RAGConversationEngine(llm_backend=backend, retriever=retriever)

        answers, latencies = [], []
        for question in SAMPLE_QUESTIONS:
            session_id = f"compare-{model_key}"
            result = engine.chat(session_id, question)
            engine.reset_session(session_id)
            answers.append(result.answer)
            latencies.append(result.latency_ms)

        answers_by_model[model_key] = answers
        latency_by_model[model_key] = latencies
        unload_llm_backend(model_key)

    for i, question in enumerate(SAMPLE_QUESTIONS):
        print("\n" + "=" * 80)
        print(f"Q: {question}")
        for model_key in config.LLM_MODELS:
            print(f"\n--- {model_key} ({latency_by_model[model_key][i]:.0f} ms) ---")
            print(answers_by_model[model_key][i])


if __name__ == "__main__":
    main()
