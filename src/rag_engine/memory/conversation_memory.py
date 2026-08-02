"""Per-session conversational memory: a verbatim buffer window plus a rolling
LLM-generated summary of older turns once the history grows past a threshold.

This realizes the dissertation's "Conversation Memory Management" stage:
contextual continuity across turns without letting the prompt grow without
bound as a conversation gets long.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from .. import config

SummarizeFn = Callable[[str], str]


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str


class ConversationMemory:
    def __init__(
        self,
        max_verbatim_turns: int = config.MAX_VERBATIM_TURNS,
        summary_trigger_turns: int = config.SUMMARY_TRIGGER_TURNS,
    ):
        self.max_verbatim_turns = max_verbatim_turns
        self.summary_trigger_turns = summary_trigger_turns
        self._turns: dict[str, list[Turn]] = defaultdict(list)
        self._summaries: dict[str, str] = defaultdict(str)

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        self._turns[session_id].append(Turn(role=role, content=content))

    def last_user_query(self, session_id: str) -> str | None:
        """Most recent user turn, used to contextualize retrieval for
        elliptical follow-ups (e.g. "what about for business accounts?")
        that have no useful meaning on their own.
        """
        for turn in reversed(self._turns[session_id]):
            if turn.role == "user":
                return turn.content
        return None

    def maybe_summarize(self, session_id: str, summarize_fn: SummarizeFn) -> None:
        """Collapse older turns into a rolling summary once history exceeds
        `summary_trigger_turns`, keeping only the most recent
        `max_verbatim_turns` verbatim. `summarize_fn` is injected so this
        module stays independent of any specific LLM backend.
        """
        turns = self._turns[session_id]
        if len(turns) <= self.summary_trigger_turns:
            return

        to_summarize = turns[: -self.max_verbatim_turns]
        remaining = turns[-self.max_verbatim_turns :]

        text_to_summarize = self._format_turns(to_summarize)
        if self._summaries[session_id]:
            text_to_summarize = (
                f"Previous summary: {self._summaries[session_id]}\n\n{text_to_summarize}"
            )

        self._summaries[session_id] = summarize_fn(text_to_summarize)
        self._turns[session_id] = remaining

    def get_context(self, session_id: str) -> str:
        parts: list[str] = []
        if self._summaries[session_id]:
            parts.append(f"Summary of earlier conversation: {self._summaries[session_id]}")
        recent = self._turns[session_id][-self.max_verbatim_turns :]
        if recent:
            parts.append(self._format_turns(recent))
        return "\n\n".join(parts)

    def reset(self, session_id: str) -> None:
        self._turns.pop(session_id, None)
        self._summaries.pop(session_id, None)

    @staticmethod
    def _format_turns(turns: list[Turn]) -> str:
        return "\n".join(f"{turn.role.capitalize()}: {turn.content}" for turn in turns)
