from __future__ import annotations

from rag_engine.memory.conversation_memory import ConversationMemory


def test_get_context_formats_recent_turns():
    memory = ConversationMemory(max_verbatim_turns=4, summary_trigger_turns=10)
    memory.add_turn("s1", "user", "hello")
    memory.add_turn("s1", "assistant", "hi there")

    context = memory.get_context("s1")
    assert "User: hello" in context
    assert "Assistant: hi there" in context


def test_get_context_empty_for_unknown_session():
    memory = ConversationMemory()
    assert memory.get_context("unknown") == ""


def test_maybe_summarize_triggers_past_threshold_and_keeps_recent_verbatim():
    memory = ConversationMemory(max_verbatim_turns=2, summary_trigger_turns=4)
    for i in range(6):
        memory.add_turn("s1", "user" if i % 2 == 0 else "assistant", f"turn {i}")

    summarize_calls = []

    def fake_summarize(text: str) -> str:
        summarize_calls.append(text)
        return "SUMMARY"

    memory.maybe_summarize("s1", fake_summarize)

    assert len(summarize_calls) == 1
    context = memory.get_context("s1")
    assert "Summary of earlier conversation: SUMMARY" in context
    # only the last 2 turns should remain verbatim
    assert "turn 4" in context
    assert "turn 5" in context
    assert "turn 0" not in context


def test_maybe_summarize_does_not_trigger_below_threshold():
    memory = ConversationMemory(max_verbatim_turns=2, summary_trigger_turns=4)
    memory.add_turn("s1", "user", "only one turn")

    called = False

    def fake_summarize(text: str) -> str:
        nonlocal called
        called = True
        return "SUMMARY"

    memory.maybe_summarize("s1", fake_summarize)
    assert called is False
    assert "Summary of earlier conversation" not in memory.get_context("s1")


def test_reset_clears_turns_and_summary():
    memory = ConversationMemory()
    memory.add_turn("s1", "user", "hello")
    memory.reset("s1")
    assert memory.get_context("s1") == ""


def test_last_user_query_returns_most_recent_user_turn():
    memory = ConversationMemory()
    memory.add_turn("s1", "user", "first question")
    memory.add_turn("s1", "assistant", "first answer")
    memory.add_turn("s1", "user", "second question")

    assert memory.last_user_query("s1") == "second question"


def test_last_user_query_none_when_no_turns():
    memory = ConversationMemory()
    assert memory.last_user_query("unknown") is None
