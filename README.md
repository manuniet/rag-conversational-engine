# Context-Aware Conversational Engine using Retrieval-Augmented Language Models

Runnable prototype for the M.Tech dissertation (BITS Pilani, AIMLCZG628T,
*"Context-Aware Conversational Engine using Retrieval-Augmented Language
Models"*). It implements a full RAG pipeline — document ingestion, semantic
chunking, embeddings, FAISS vector retrieval, conversational memory, prompt
construction, generation — grounded on a synthetic fintech customer-support
knowledge base, with a comparison of two open-source LLMs and an automated
evaluation framework (BLEU, ROUGE, BERTScore, latency, retrieval precision/
recall, a groundedness/hallucination heuristic, and a human-evaluation
rubric export).

Everything runs locally with open-source models — no paid API key required.

## Architecture

```
data/knowledge_base/*.md
        │  (ingestion.loader)
        ▼
  RawDocument
        │  (ingestion.chunker: heading+paragraph split, then
        │   greedy semantic merge by embedding similarity)
        ▼
     Chunk[]
        │  (embeddings.embedder: sentence-transformers/all-MiniLM-L6-v2)
        ▼
  embeddings[] ──▶ retrieval.vector_store (FAISS IndexFlatIP) ──▶ saved to data/index/

At query time:
  user query ─▶ retrieval.retriever (top-k + score threshold)
             ─▶ prompting.prompt_builder (retrieved knowledge + memory.conversation_memory
                history + user query + system instructions)
             ─▶ llm.hf_backend (Qwen2.5-1.5B-Instruct or TinyLlama-1.1B-Chat,
                auto cuda/cpu)
             ─▶ pipeline.RAGConversationEngine returns {answer, sources, latency_ms}
```

Why no LangChain: the dissertation proposal explicitly allows "LangChain or
an equivalent orchestration framework." This prototype implements that
equivalent layer directly in `pipeline.py` so every stage named in the
Proposed Methodology is a small, inspectable module — easier to explain and
defend in a viva than a framework's internal abstractions.

## Setup

Requires Python 3.10+ (developed and tested on 3.14; all dependencies ship
Windows wheels for it). An NVIDIA GPU is used automatically if present, but
everything also runs on CPU.

```bash
cd rag-conversational-engine
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .          # makes `rag_engine` importable by scripts/tests
```

First run downloads the embedding model (~90 MB) and whichever chat model
you select (~2.2–3 GB each) from Hugging Face Hub; they're cached under
`~/.cache/huggingface` afterwards.

## Usage

**1. Build the vector index** (one-time, rebuild after editing
`data/knowledge_base/`):

```bash
python scripts/build_index.py
```

**2. Chat in the terminal:**

```bash
python scripts/chat_cli.py --model qwen2.5-1.5b
python scripts/chat_cli.py --model tinyllama-1.1b
```

Type `/reset` to clear conversation memory, `exit` to quit.

**3. Side-by-side model comparison on sample prompts:**

```bash
python scripts/run_comparison.py
```

**4. Full automated evaluation** (BLEU/ROUGE/BERTScore/latency/retrieval
precision-recall/groundedness over `eval/test_qa.json`, for both models):

```bash
python eval/run_eval.py
```

Writes `eval/results/<model>_results.json`, `eval/results/comparison.csv`,
and a blank `eval/results/human_eval_template.csv` rubric (relevance /
coherence / factuality / fluency, 1–5) for the dissertation's structured
human-evaluation step.

**5. Browser demo (for live walkthroughs / screenshots):**

```bash
python -m streamlit run webapp/app.py
```

**6. Unit tests** (fast, no model downloads):

```bash
pytest tests/ -k "not smoke"
```

An optional slow end-to-end smoke test that loads a real model is at
`tests/test_pipeline_smoke.py`, run with `RUN_SMOKE_TESTS=1 pytest tests/test_pipeline_smoke.py`.

## Configuration

All tunables live in `src/rag_engine/config.py`: model choices, chunk size,
top-k, memory thresholds, generation parameters. To swap in a gated model
(e.g. `meta-llama/Llama-3.2-1B-Instruct` or `mistralai/Mistral-7B-Instruct-v0.3`)
instead of the default ungated pair, add it to `LLM_MODELS` and set
`HUGGINGFACE_TOKEN` in a `.env` file (see `.env.example`) after accepting
that model's license on Hugging Face.

## Dissertation objective → implementation mapping

| Objective (from the dissertation outline) | Implemented by |
|---|---|
| 1. Multi-turn architecture with conversational memory | `memory/conversation_memory.py`, `pipeline.py` |
| 2. RAG pipeline over structured/unstructured knowledge | `ingestion/`, `embeddings/`, `retrieval/`, `data/knowledge_base/` |
| 3. Compare ≥2 LLMs on relevance/latency/coherence/accuracy | `llm/hf_backend.py` (two models), `scripts/run_comparison.py`, `eval/run_eval.py` |
| 4. Prompt engineering & parameter optimization for grounding | `prompting/prompt_builder.py`, `config.SystemPrompts`, `config.GENERATION_TEMPERATURE` |
| 5. Semantic search via embeddings + vector similarity | `embeddings/embedder.py`, `retrieval/vector_store.py`, `retrieval/retriever.py` |
| 6. Evaluation framework (automated + human) | `evaluation/metrics.py`, `eval/run_eval.py`, `eval/results/human_eval_template.csv` |
| 7. Enterprise-oriented demonstration use case | Synthetic fintech customer-support knowledge base (`data/knowledge_base/`) + `webapp/app.py` |

## Known limitations (worth stating explicitly in the dissertation)

- The hallucination/groundedness metric (`evaluation/metrics.py:hallucination_overlap_score`)
  is a fast lexical-overlap heuristic, not an NLI/entailment-based detector;
  a more rigorous approach is noted as future work.
- Retrieval recall in `eval/test_qa.json` is computed against a single known
  relevant source document per question (binary: was it retrieved at all),
  since the synthetic knowledge base maps each question to one document.
- Conversation memory is in-process only (no persistent store across
  restarts) — adequate for a prototype/demo, called out as an extension
  point for a production deployment.
