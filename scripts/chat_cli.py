"""Interactive terminal chat against the RAG conversational engine.

Usage:
    python scripts/chat_cli.py --model qwen2.5-1.5b
    python scripts/chat_cli.py --model tinyllama-1.1b

Type 'exit' or 'quit' to leave, '/reset' to clear conversation memory.
"""
from __future__ import annotations

import argparse
import uuid

from rag_engine import config
from rag_engine.embeddings.embedder import get_default_embedder
from rag_engine.indexing import load_or_build_vector_store
from rag_engine.llm.hf_backend import get_llm_backend
from rag_engine.pipeline import RAGConversationEngine
from rag_engine.retrieval.retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the RAG conversational engine")
    parser.add_argument(
        "--model", choices=list(config.LLM_MODELS), default=config.DEFAULT_MODEL_KEY
    )
    args = parser.parse_args()

    print("Loading embedder and vector index ...")
    embedder = get_default_embedder()
    vector_store = load_or_build_vector_store(embedder)
    retriever = Retriever(vector_store=vector_store, embedder=embedder)

    print(f"Loading model '{args.model}' ({config.LLM_MODELS[args.model]}) ...")
    backend = get_llm_backend(args.model)
    engine = RAGConversationEngine(llm_backend=backend, retriever=retriever)

    session_id = str(uuid.uuid4())
    print(f"\nReady. Chatting with {args.model}. Type 'exit' to quit, '/reset' to clear memory.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break
        if query.lower() == "/reset":
            engine.reset_session(session_id)
            print("(conversation memory cleared)\n")
            continue

        result = engine.chat(session_id, query)
        print(f"\nAssistant: {result.answer}")
        if result.sources:
            tags = ", ".join(f"{s['doc_id']} ({s['score']:.2f})" for s in result.sources)
            print(f"Sources: {tags}")
        print(f"[{result.latency_ms:.0f} ms]\n")


if __name__ == "__main__":
    main()
