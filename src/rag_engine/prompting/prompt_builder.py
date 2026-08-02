"""Combines retrieved knowledge, conversation history, and the current user
query into the structured prompt sent to the LLM -- the dissertation's
"Prompt Construction and Context Integration" stage.
"""
from __future__ import annotations

from ..retrieval.retriever import RetrievedChunk


def format_context(retrieved_chunks: list[RetrievedChunk]) -> str:
    if not retrieved_chunks:
        return ""
    return "\n\n".join(f"[{rc.chunk.doc_id}] {rc.chunk.text}" for rc in retrieved_chunks)


def build_messages(
    system_prompt: str,
    retrieved_chunks: list[RetrievedChunk],
    history_context: str,
    user_query: str,
) -> list[dict[str, str]]:
    sections: list[str] = []

    context_block = format_context(retrieved_chunks)
    if context_block:
        sections.append(f"Retrieved Knowledge:\n{context_block}")
    else:
        sections.append(
            "Retrieved Knowledge:\n(no relevant knowledge base passages were found)"
        )

    if history_context:
        sections.append(f"Conversation History:\n{history_context}")

    sections.append(f"Current User Question:\n{user_query}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
