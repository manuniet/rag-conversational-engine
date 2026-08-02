"""Central configuration for the RAG conversational engine.

Every tunable referenced by the dissertation's Proposed Methodology (chunk size,
top-k retrieval, memory thresholds, model choices) lives here so the pipeline
behavior can be adjusted from one place.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = PROJECT_ROOT / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Open-source, ungated chat models compared in this dissertation prototype.
# Swap in a gated model (e.g. "meta-llama/Llama-3.2-1B-Instruct" or
# "mistralai/Mistral-7B-Instruct-v0.3") by adding it here and setting
# HUGGINGFACE_TOKEN in .env -- no other code changes required.
LLM_MODELS = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}
DEFAULT_MODEL_KEY = "qwen2.5-1.5b"

# Chunking
CHUNK_TARGET_WORDS = 220
CHUNK_OVERLAP_WORDS = 30
SEMANTIC_MERGE_SIMILARITY_THRESHOLD = 0.55
CHUNK_MAX_WORDS = 320

# Retrieval
TOP_K = 4
# Cosine similarity cutoff. Empirically, off-topic queries against this
# knowledge base score ~0.02-0.09 even on their best-matching chunk, while
# genuinely relevant queries score >=0.38 even on their weakest retrieved
# chunk -- 0.25 sits in the gap with margin on both sides.
RETRIEVAL_SCORE_THRESHOLD = 0.25

NO_CONTEXT_RESPONSE = (
    "I don't have information about that in my knowledge base. I can help "
    "with questions about account management, payments and transfers, "
    "disputes and chargebacks, security and fraud, fees and limits, or API "
    "integration."
)

# Conversation memory
MAX_VERBATIM_TURNS = 6  # 3 user/assistant exchanges kept verbatim
SUMMARY_TRIGGER_TURNS = 8  # summarize older turns once history exceeds this length

# Generation
MAX_NEW_TOKENS = 256
GENERATION_TEMPERATURE = 0.3

# Evaluation
BERTSCORE_MODEL_TYPE = "distilbert-base-uncased"  # lightweight, CPU-friendly default

RAG_DEVICE_OVERRIDE = os.environ.get("RAG_DEVICE")  # "cuda" / "cpu" / None=auto
HUGGINGFACE_TOKEN = os.environ.get("HUGGINGFACE_TOKEN") or None


@dataclass
class SystemPrompts:
    chat: str = (
        "You are a helpful, factual customer support assistant for a financial "
        "technology platform. Answer the user's question using ONLY the "
        "information in the 'Retrieved Knowledge' section below and the prior "
        "conversation. If the retrieved knowledge does not contain the answer, "
        "say you don't have enough information rather than guessing. Be concise "
        "and cite the source document name in brackets when you use a fact from it."
    )
    summarize: str = (
        "Summarize the following conversation between a user and a support "
        "assistant in 2-3 sentences, preserving any facts, names, or figures "
        "that might be needed to understand later turns."
    )


SYSTEM_PROMPTS = SystemPrompts()
