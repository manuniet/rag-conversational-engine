from __future__ import annotations

from rag_engine import config
from rag_engine.pipeline import RAGConversationEngine
from rag_engine.retrieval.retriever import RetrievedChunk
from rag_engine.retrieval.vector_store import IndexedChunk


class StubBackend:
    model_key = "stub"

    def __init__(self):
        self.calls: list[list[dict]] = []

    def generate(self, messages, max_new_tokens=None, temperature=None):
        self.calls.append(messages)
        return "stub answer"


class StubRetriever:
    def __init__(self, results: list[RetrievedChunk]):
        self._results = results

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        return self._results


def _make_retrieved_chunk(doc_id: str, score: float) -> RetrievedChunk:
    chunk = IndexedChunk(
        chunk_id=f"{doc_id}::0", doc_id=doc_id, chunk_index=0, section_title="", text="some text"
    )
    return RetrievedChunk(chunk=chunk, score=score)


def test_chat_short_circuits_when_nothing_is_retrieved():
    backend = StubBackend()
    engine = RAGConversationEngine(llm_backend=backend, retriever=StubRetriever([]))

    result = engine.chat("s1", "who is the founder of spaceX")

    assert result.answer == config.NO_CONTEXT_RESPONSE
    assert result.sources == []
    assert backend.calls == []  # the LLM should never be invoked


def test_chat_calls_llm_when_chunks_are_retrieved():
    backend = StubBackend()
    retrieved = [_make_retrieved_chunk("fees_and_limits", 0.6)]
    engine = RAGConversationEngine(llm_backend=backend, retriever=StubRetriever(retrieved))

    result = engine.chat("s1", "what is the credit card funding fee")

    assert result.answer == "stub answer"
    assert result.sources == [{"doc_id": "fees_and_limits", "section_title": "", "score": 0.6}]
    assert len(backend.calls) == 1


def test_short_circuit_response_is_still_recorded_in_memory():
    backend = StubBackend()
    engine = RAGConversationEngine(llm_backend=backend, retriever=StubRetriever([]))

    engine.chat("s1", "tell me a joke")

    assert config.NO_CONTEXT_RESPONSE in engine.memory.get_context("s1")
