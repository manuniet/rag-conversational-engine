"""Streamlit demo UI for the RAG conversational engine: model selector,
live chat, retrieved sources, and per-turn latency. Useful for live demos
and dissertation report screenshots.

Usage: python -m streamlit run webapp/app.py
"""
from __future__ import annotations

import uuid

import streamlit as st

from rag_engine import config
from rag_engine.embeddings.embedder import get_default_embedder
from rag_engine.indexing import load_or_build_vector_store
from rag_engine.llm.hf_backend import get_llm_backend, unload_llm_backend
from rag_engine.memory.conversation_memory import ConversationMemory
from rag_engine.pipeline import RAGConversationEngine
from rag_engine.retrieval.retriever import Retriever

st.set_page_config(page_title="RAG Conversational Engine", page_icon="💬")
st.title("Context-Aware Conversational Engine (RAG)")
st.caption(
    "Dissertation prototype (AIMLCZG628T) -- a retrieval-augmented enterprise support assistant"
)


@st.cache_resource(show_spinner="Loading embedding model and vector index...")
def get_retriever() -> Retriever:
    embedder = get_default_embedder()
    vector_store = load_or_build_vector_store(embedder)
    return Retriever(vector_store=vector_store, embedder=embedder)


model_key = st.sidebar.selectbox("Model", list(config.LLM_MODELS.keys()))
st.sidebar.caption(f"Hugging Face model: `{config.LLM_MODELS[model_key]}`")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "loaded_model_key" not in st.session_state:
    st.session_state.loaded_model_key = None

# Only one model stays loaded at a time -- the GPU on a typical laptop can't
# hold both compared models in VRAM simultaneously.
if st.session_state.loaded_model_key != model_key:
    if st.session_state.loaded_model_key is not None:
        unload_llm_backend(st.session_state.loaded_model_key)
    with st.spinner(f"Loading {model_key}..."):
        get_llm_backend(model_key)
    st.session_state.loaded_model_key = model_key

if st.sidebar.button("Reset conversation"):
    st.session_state.memory.reset(st.session_state.session_id)
    st.session_state.messages = []
    st.rerun()

retriever = get_retriever()
backend = get_llm_backend(model_key)
engine = RAGConversationEngine(
    llm_backend=backend, retriever=retriever, memory=st.session_state.memory
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            tags = ", ".join(f"{s['doc_id']} ({s['score']:.2f})" for s in message["sources"])
            st.caption(f"Sources: {tags} | {message.get('latency_ms', 0):.0f} ms")

query = st.chat_input(
    "Ask about account management, payments, disputes, security, fees, or the API..."
)
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = engine.chat(st.session_state.session_id, query)
        st.write(result.answer)
        if result.sources:
            tags = ", ".join(f"{s['doc_id']} ({s['score']:.2f})" for s in result.sources)
            st.caption(f"Sources: {tags} | {result.latency_ms:.0f} ms")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": result.sources,
            "latency_ms": result.latency_ms,
        }
    )
