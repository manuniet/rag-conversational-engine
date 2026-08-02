"""RAGConversationEngine: orchestrates one full conversational turn.

retrieve -> build structured prompt (retrieved knowledge + history + query)
-> generate -> update memory (with rolling summarization). This is the
top-level object every script (CLI, Streamlit, evaluation) talks to.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import config
from .llm.base import LLMBackend
from .memory.conversation_memory import ConversationMemory
from .prompting.prompt_builder import build_messages, format_context
from .retrieval.retriever import Retriever


@dataclass
class ChatResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    context_text: str = ""


class RAGConversationEngine:
    def __init__(
        self,
        llm_backend: LLMBackend,
        retriever: Retriever,
        memory: ConversationMemory | None = None,
        system_prompt: str = config.SYSTEM_PROMPTS.chat,
    ):
        self.llm_backend = llm_backend
        self.retriever = retriever
        self.memory = memory or ConversationMemory()
        self.system_prompt = system_prompt

    def chat(self, session_id: str, query: str) -> ChatResult:
        start = time.perf_counter()

        previous_user_query = self.memory.last_user_query(session_id)
        retrieval_query = f"{previous_user_query} {query}" if previous_user_query else query
        retrieved = self.retriever.retrieve(retrieval_query)
        context_text = format_context(retrieved)

        if not retrieved:
            # Small instruction-tuned models often ignore "say you don't
            # know" guidance and free-associate from their system-prompt
            # persona instead of admitting they lack grounding. Rather than
            # rely on the LLM to comply, short-circuit generation entirely
            # once nothing clears the retrieval score threshold.
            answer = config.NO_CONTEXT_RESPONSE
        else:
            history_context = self.memory.get_context(session_id)
            messages = build_messages(self.system_prompt, retrieved, history_context, query)
            answer = self.llm_backend.generate(messages)

        latency_ms = (time.perf_counter() - start) * 1000

        self.memory.add_turn(session_id, "user", query)
        self.memory.add_turn(session_id, "assistant", answer)
        self.memory.maybe_summarize(session_id, summarize_fn=self._summarize)

        sources = [
            {
                "doc_id": rc.chunk.doc_id,
                "section_title": rc.chunk.section_title,
                "score": round(rc.score, 4),
            }
            for rc in retrieved
        ]
        return ChatResult(
            answer=answer, sources=sources, latency_ms=latency_ms, context_text=context_text
        )

    def reset_session(self, session_id: str) -> None:
        self.memory.reset(session_id)

    def _summarize(self, conversation_text: str) -> str:
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPTS.summarize},
            {"role": "user", "content": conversation_text},
        ]
        return self.llm_backend.generate(messages, max_new_tokens=120, temperature=0.0)
