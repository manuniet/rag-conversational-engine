(Specimen of Cover — Appendix-A)

# A REPORT
## ON
## CONTEXT-AWARE CONVERSATIONAL ENGINE USING RETRIEVAL-AUGMENTED LANGUAGE MODELS

### BY

Manoj Chauhan &nbsp;&nbsp;&nbsp;&nbsp; ID No.: 2024AA05232

### AT

Bengaluru
PayPal

**BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI**
(August 2026)

---
---

(Specimen of Title Page — Appendix-B)

# A REPORT
## ON
## CONTEXT-AWARE CONVERSATIONAL ENGINE USING RETRIEVAL-AUGMENTED LANGUAGE MODELS

### BY

Manoj Chauhan &nbsp;&nbsp;&nbsp;&nbsp; ID No.: 2024AA05232 &nbsp;&nbsp;&nbsp;&nbsp; Discipline: M.Tech (AIML)

Prepared in partial fulfilment of the
WILP Dissertation Course (AIMLCZG628T)

### AT

PayPal, Bengaluru

**BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI**
VIDYA VIHAR, PILANI, RAJASTHAN – 333031
(August 2026)

---
---

## ACKNOWLEDGEMENTS

I would like to express my sincere gratitude to PayPal, Bengaluru, for providing the
environment and support that made this dissertation work possible.

I am deeply thankful to my Supervisor, **Dhandapany Venkatasubramanian**, for his
continuous guidance, technical feedback, and encouragement throughout the design and
implementation of this project.

I would also like to thank **[Additional Examiner Name — TO BE FILLED], [Designation —
TO BE FILLED]**, for reviewing this work and offering valuable suggestions.

My thanks to my Faculty Mentor, **[Faculty Mentor Name — TO BE FILLED]**, for the
academic guidance and periodic evaluation of my progress through the WILP Division at
BITS Pilani.

Finally, I thank my family and colleagues for their patience and support during the
course of this dissertation.

**Manoj Chauhan**
2024AA05232

---
---

(Specimen of Abstract Sheet — Appendix-C)

## BIRLA INSTITUTE OF TECHNOLOGY AND SCIENCE, PILANI (RAJASTHAN)
### WILP Division

| | |
|---|---|
| **Organization** | PayPal | **Location** | Bengaluru |
| **Duration** | Approx. 3 months | **Date of Start** | 01 May 2026 |
| **Date of Submission** | 02 August 2026 | | |

**Title of the Project:** Context-Aware Conversational Engine using Retrieval-Augmented
Language Models

**ID No./Name of the student:** 2024AA05232 / Manoj Chauhan

**Name(s) and Designation(s) of your Supervisor and Additional Examiner:**
Dhandapany Venkatasubramanian, Supervisor (PayPal) ; **[Additional Examiner Name /
Designation — TO BE FILLED]**

**Name of the Faculty Mentor:** **[Faculty Mentor Name — TO BE FILLED]**

**Key Words:** Retrieval-Augmented Generation, Conversational AI, Semantic Search,
FAISS, Sentence Embeddings, Conversation Memory, Large Language Models,
Hallucination Mitigation

**Project Areas:** Artificial Intelligence, Natural Language Processing, Information
Retrieval

**Abstract:**

Enterprise support teams routinely need answers that are buried across scattered
internal documentation, while general-purpose language models either hallucinate facts
or have no knowledge of organization-specific content. This dissertation designs,
implements, and evaluates a context-aware conversational engine that combines
dense semantic retrieval with locally hosted open-source language models to ground
multi-turn conversations in an organization's own knowledge base. The system —
`RAGConversationEngine` — augments each query with the previous conversational turn
before retrieval (to resolve elliptical follow-ups), retrieves passages from a FAISS
vector index subject to a minimum cosine-similarity threshold, constructs an explicitly
labelled prompt from the retrieved evidence and conversation history, and maintains a
rolling, LLM-summarized memory so prompt length stays bounded across long sessions.
Two open-source instruction-tuned backends — Qwen2.5-1.5B-Instruct and
TinyLlama-1.1B-Chat — were integrated behind a common abstract interface and
compared on an 18-question, hand-labeled evaluation set spanning six knowledge-base
domains (account management, payments and transfers, disputes and chargebacks, fees
and limits, security and fraud, and API integration), using BLEU, ROUGE, BERTScore,
retrieval precision/recall, a lexical-overlap groundedness heuristic, and end-to-end
latency. On the 18-question evaluation set, Qwen2.5-1.5B-Instruct outperformed
TinyLlama-1.1B-Chat on every automated quality metric (BLEU 20.76 vs. 13.77;
ROUGE-L 0.448 vs. 0.305; BERTScore F1 0.843 vs. 0.821; groundedness overlap 0.777
vs. 0.758) while also being substantially faster (9.1 s vs. 14.7 s mean latency per turn)
— a one-sided result rather than the quality/latency trade-off that might have been
expected between a larger and a smaller model, discussed further in Section 7.3. Both
models retrieved the correct source document for every test question (recall = 1.0),
confirming that the retrieval layer, not the backend, is the primary bottleneck on
answer quality in this setup. The codebase, including a Streamlit demonstration
interface, ships with 19 passing unit tests and a reproducible evaluation harness.

Manoj Chauhan &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Dhandapany Venkatasubramanian
Signature of Student &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Signature of Supervisor
Date: 02/08/2026 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Date:
Place: Bengaluru

---
---

## TABLE OF CONTENTS

1. Introduction and Background
   1.1 Motivation
   1.2 Problem Statement
   1.3 Literature Review
2. Objectives
3. Scope of Work
4. System Architecture and Design
   4.1 High-Level Architecture
   4.2 Document Ingestion and Chunking
   4.3 Embedding and Vector Indexing
   4.4 Query Augmentation for Multi-Turn Retrieval
   4.5 Semantic Retrieval with Score Thresholding
   4.6 Prompt Construction
   4.7 Response Generation and the LLM Backend Abstraction
   4.8 Conversation Memory with Rolling Summarization
   4.9 Key Design Decisions and Rationale
5. Implementation
   5.1 Codebase Structure
   5.2 Configuration Reference
   5.3 Testing
   5.4 Streamlit Demonstration Interface
   5.5 Command-Line Utilities
6. Evaluation Methodology
   6.1 Test Dataset
   6.2 Metrics
   6.3 Experimental Setup
7. Results and Discussion
   7.1 Quantitative Comparison
   7.2 Qualitative Analysis
   7.3 Discussion of Findings
   7.4 Limitations of the Evaluation
8. Conclusions and Recommendations
9. Limitations and Future Work
10. References
11. Abbreviations
Appendix A — Sample Conversation Transcript
Appendix B — Evaluation Dataset (Sample)
Appendix C — Configuration Reference
Appendix D — Knowledge Base Domain Overview

---
---

# 1. INTRODUCTION AND BACKGROUND

## 1.1 Motivation

Any reasonably sized enterprise accumulates a large volume of internal documentation —
policy documents, API guides, support runbooks, escalation procedures — spread across
different systems and owners. When a support agent or an end user needs an answer,
they typically search across three or four different places and still do not find exactly
what they need, worded exactly the way they searched for it. This day-to-day friction is
the practical motivation for this dissertation: to build a system that lets a user simply
ask a question in natural language, across multiple turns, and get an answer grounded
in the organization's own documents rather than in a model's possibly stale or
irrelevant training data.

## 1.2 Problem Statement

Large language models are fluent and good at understanding intent, but they
hallucinate, their parametric knowledge goes stale, and they have no built-in awareness
of organization-specific content. Traditional keyword search is precise but brittle — it
requires the user to already know the vocabulary the target document uses, and it has
no notion of conversational context. Neither approach, used alone, is adequate for
multi-turn, conversational information-seeking of the kind that occurs in customer
support or internal-knowledge-retrieval settings.

Retrieval-Augmented Generation (RAG) is the practical middle ground that has emerged
over the last several years: before the language model generates a response, the
system retrieves the most relevant passages from a document store and supplies them
as part of the prompt, so that generation is grounded in retrieved evidence rather than
purely in training data (Lewis et al., 2020). What is comparatively under-addressed in
the applied literature is how such systems should behave across multiple conversational
turns — maintaining coherent context, correctly resolving follow-up questions that are
meaningless in isolation (e.g., "what about for business accounts?" after a question
about personal accounts), and keeping the prompt bounded in size as a conversation
grows longer. This dissertation treats these three sub-problems — retrieval grounding,
multi-turn coherence, and bounded memory — as the central design problem, and
implements and evaluates a working system that addresses all three together rather
than in isolation.

## 1.3 Literature Review

The Transformer architecture (Vaswani et al., 2017) underlies essentially all modern
large language models, including the encoder-only BERT family (Devlin et al., 2019)
used here for evaluation (BERTScore) and, in spirit, for dense retrieval, and the
decoder-only chat models used for generation, including the Llama family (Touvron et
al., 2023) and its many derivatives.

Reading Wikipedia to Answer Open-Domain Questions (Chen et al., 2017) was among the
earliest works to combine a document retriever with a neural reading-comprehension
model, establishing the basic "retrieve-then-read" pattern this dissertation follows.
Lewis et al. (2020) formalized the generative variant of this idea as Retrieval-Augmented
Generation, jointly training a retriever and a sequence-to-sequence generator; Izacard
and Grave (2021) showed with Fusion-in-Decoder that simply concatenating many
retrieved passages and letting the decoder attend over all of them scales well with the
number of passages retrieved. This dissertation's system is deliberately simpler than
either — it does not fine-tune the retriever or generator jointly — but adopts the same
underlying separation of a retrieval stage and a generation stage, which is what makes
it possible to swap the LLM backend (Section 4.7) without touching retrieval at all.

Dense retrieval itself depends on sentence-level embeddings. Reimers and Gurevych
(2019) introduced Sentence-BERT (SBERT), showing that fine-tuning BERT-style
encoders with a siamese/triplet objective produces sentence embeddings whose cosine
similarity is directly meaningful for semantic search — this is the basis of the Sentence
Transformers library used for the embedding layer in this project. Efficient nearest-
neighbour search over the resulting embeddings is provided by FAISS (Johnson, Douze,
and Jegou, 2019), which this project uses as an in-process, dependency-free vector
store, avoiding any managed vector-database service.

More recent work has looked at making retrieval itself conversational or agentic. Jiang et
al. (2023) proposed Active Retrieval-Augmented Generation, in which the model decides
when to retrieve during generation rather than retrieving once up-front; Qin et al.
(2023) (ToolLLM) frames retrieval and other external actions as one instance of a
broader "tool use" capability. Both point toward a natural direction of future work for
this project (Section 9) — the current system retrieves exactly once per turn, before
generation, which is simpler to reason about and evaluate but less adaptive than an
active-retrieval loop.

Taken together, the literature establishes retrieval grounding as an effective mitigation
for hallucination and staleness, but leaves the specific mechanics of multi-turn
retrieval-query formation and bounded conversational memory as implementation
choices rather than solved problems — which is exactly the gap this dissertation's
design (Section 4) and evaluation (Sections 6–7) address.

---

# 2. OBJECTIVES

The objectives set for this dissertation were:

1. Build a working multi-turn RAG-based conversational engine that correctly handles
   follow-up questions, not just isolated single-turn queries.
2. Implement a conversation memory system that does not simply dump the entire
   session history into every prompt, since the model's context window is finite and a
   naive approach degrades as a conversation grows.
3. Integrate and compare at least two open-source language model backends on the
   same retrieval and memory infrastructure, and measure the difference in response
   quality and latency.
4. Build a reproducible evaluation harness using BLEU, ROUGE, BERTScore, retrieval
   precision/recall, and a groundedness/hallucination heuristic, so that model
   comparisons rest on numbers rather than subjective impressions.
5. Demonstrate the system on an enterprise-style knowledge-retrieval scenario —
   modeled on a fintech customer-support knowledge base — and evaluate whether it
   produces answers that are both accurate and properly source-grounded.

All five objectives were carried through to completion; Section 7 reports the
quantitative results against objectives 3 and 4, and Section 5.4 demonstrates objective 5
via the Streamlit interface over the six-domain knowledge base described in Appendix D.

---

# 3. SCOPE OF WORK

**In scope:**

- A complete Python implementation of the RAG pipeline — ingestion, semantic
  chunking, embedding, FAISS indexing, retrieval with score-threshold filtering,
  structured prompt construction, and response generation.
- A session-aware conversation memory module with query augmentation and rolling
  LLM-generated summarization.
- Two interchangeable local open-source LLM backends via HuggingFace Transformers,
  with no dependency on any proprietary/hosted API.
- A Streamlit chat interface for interactive demonstration.
- A reproducible, script-driven evaluation harness (`eval/run_eval.py`) computing
  automated metrics against a hand-labeled test set, plus a blank rubric for optional
  human scoring.
- A unit test suite covering chunking, memory, retrieval, and pipeline orchestration.

**Out of scope:**

- Fine-tuning any language model — both backends are used as-is with prompt
  engineering only.
- Cloud deployment or production hardening — this is a research prototype intended
  to demonstrate feasibility, not a production service.
- Real-time or streaming data ingestion — the knowledge base used for evaluation is a
  static, representative snapshot of a fintech support knowledge base.
- Proprietary hosted APIs (e.g., OpenAI, Anthropic) — deliberately excluded so the
  system runs fully offline and internal documents never leave the local network
  boundary during development and testing.

---

# 4. SYSTEM ARCHITECTURE AND DESIGN

## 4.1 High-Level Architecture

The system is organized as a Python package, `rag_engine`, with five functional
submodules — `ingestion`, `embeddings`, `retrieval`, `memory`, and `prompting` — plus
an `llm` package holding the model-backend abstraction and an `evaluation` package
holding the metrics used in Section 6–7. All of these are coordinated by a single
top-level orchestration class, `RAGConversationEngine` (`pipeline.py`). This separation
was a deliberate design choice from the outset: the LLM backend, the vector store
implementation, and the chunking strategy can each be replaced independently without
touching the others, which is precisely what made the two-model comparison in Section
7 possible without duplicating the retrieval or memory code.

A single conversational turn flows through the following stages, in order:

```
 User query
     |
     v
 [1] Query Augmentation  (memory.last_user_query)
     |
     v
 [2] Semantic Retrieval  (Embedder -> FAISS VectorStore.search, score >= threshold)
     |
     v
 [3] Prompt Construction (retrieved knowledge + history + question, explicitly labelled)
     |
     v
 [4] Response Generation (LLMBackend.generate)
     |
     v
 [5] Memory Update       (add_turn, maybe_summarize)
     |
     v
 ChatResult(answer, sources, latency_ms, context_text)
```

## 4.2 Document Ingestion and Chunking

Documents are loaded from `data/knowledge_base/` (`ingestion/loader.py`) and split by
`ingestion/chunker.py` using a structural-then-semantic strategy: text is first split into
paragraphs, then adjacent paragraphs are merged into chunks targeting
`CHUNK_TARGET_WORDS = 220` words (with a hard ceiling of `CHUNK_MAX_WORDS = 320`
and `CHUNK_OVERLAP_WORDS = 30` words of overlap between chunks), and a semantic
merge step additionally merges neighbouring paragraphs whose embeddings exceed a
`SEMANTIC_MERGE_SIMILARITY_THRESHOLD = 0.55` cosine similarity, so that a chunk
boundary does not arbitrarily split one coherent idea across two chunks. This logic is
covered by `tests/test_chunker.py`.

## 4.3 Embedding and Vector Indexing

Chunks are encoded with a Sentence Transformer (`embeddings/embedder.py`,
model `sentence-transformers/all-MiniLM-L6-v2`) and written to a FAISS index wrapped
by `retrieval/vector_store.py` (`IndexedChunk`, `VectorStore.search`,
`VectorStore.save`/`load`). Index construction is idempotent — `indexing.py`'s
`load_or_build_vector_store` loads a persisted index from `data/index/` if present, and
otherwise builds and persists one — so neither the CLI, the Streamlit app, nor the
evaluation script need to know whether the index already exists.

## 4.4 Query Augmentation for Multi-Turn Retrieval

Before retrieval, the current user query is concatenated with the most recent previous
user query from the session (`ConversationMemory.last_user_query`) inside
`RAGConversationEngine.chat`. This directly addresses a failure mode observed during
development: a retriever that only ever sees the literal current-turn string finds
nothing useful for a follow-up like "and what about cancellations?", because that
string alone carries almost no retrievable signal. Prepending the previous turn's query
gives the retriever enough lexical and semantic context to locate the right passages.

## 4.5 Semantic Retrieval with Score Thresholding

`retrieval/retriever.py`'s `Retriever.retrieve` encodes the augmented query, performs a
top-`k` nearest-neighbour search (`TOP_K = 4`) against the FAISS index, and discards
any result scoring below `RETRIEVAL_SCORE_THRESHOLD = 0.25` cosine similarity. This
threshold was set empirically: off-topic queries against this knowledge base score
roughly 0.02–0.09 on their best-matching chunk, while genuinely relevant queries score
at least 0.38 even on their weakest retrieved chunk, leaving a wide margin at 0.25.
Filtering here, rather than passing all top-`k` results regardless of score, was a
deliberate choice: early testing showed that including low-score chunks made the
model's answers hedgy and occasionally contradictory, because the model would try to
reconcile irrelevant retrieved text with the actual question.

## 4.6 Prompt Construction

`prompting/prompt_builder.py` assembles the final set of chat messages
(`build_messages`) from three explicitly labelled components — retrieved knowledge
(`format_context`), conversation history from memory, and the current question. If
retrieval returns nothing above the threshold, `RAGConversationEngine.chat`
short-circuits generation entirely and returns a fixed `NO_CONTEXT_RESPONSE` instead
of invoking the LLM at all (Section 4.9 explains why this is a short-circuit rather than a
prompt instruction). The system prompt (`config.SYSTEM_PROMPTS.chat`) explicitly
instructs the model to answer only from the retrieved knowledge and prior conversation,
to say it does not have enough information rather than guessing, and to cite the source
document name in brackets when using a retrieved fact.

## 4.7 Response Generation and the LLM Backend Abstraction

`llm/base.py` defines an abstract `LLMBackend` interface (a single `generate(messages,
max_new_tokens, temperature)` method), and `llm/hf_backend.py` provides a concrete
HuggingFace Transformers implementation, `get_llm_backend(model_key)`, that loads
any of the models registered in `config.LLM_MODELS` and exposes an `unload_llm_backend`
to free GPU/CPU memory between comparisons. Generation defaults to
`MAX_NEW_TOKENS = 256` and `GENERATION_TEMPERATURE = 0.3` — a low but non-zero
temperature chosen to keep answers factual and consistent while avoiding fully
deterministic, repetitive phrasing. `RAGConversationEngine` measures end-to-end
latency with `time.perf_counter()` and returns it as part of the `ChatResult` dataclass
alongside the answer text, the list of source documents actually used, and the raw
context text passed to the model (the latter is what the groundedness heuristic in
Section 6.2 checks the answer against).

## 4.8 Conversation Memory with Rolling Summarization

`memory/conversation_memory.py`'s `ConversationMemory` keeps a per-session list of
`Turn` objects and a per-session rolling summary string. Once a session's turn count
exceeds `SUMMARY_TRIGGER_TURNS = 8`, `maybe_summarize` collapses every turn except
the most recent `MAX_VERBATIM_TURNS = 6` into a single summary string via an injected
`summarize_fn` — in practice, the same `LLMBackend.generate` used for chat, called with
a dedicated summarization system prompt, a lower `max_new_tokens=120`, and
`temperature=0.0` for a deterministic, concise summary. `get_context` then returns the
current summary (if any) followed by the verbatim recent turns, so the prompt supplied
to the model never grows past summary length plus six turns regardless of how long the
conversation actually runs. Injecting the summarization function rather than hard-wiring
a specific backend keeps this module independent of any LLM, which is what allows
`tests/test_memory.py` to unit-test the triggering and windowing logic with a trivial
mock function instead of a real model.

## 4.9 Key Design Decisions and Rationale

A few decisions in this system came directly out of implementation pain rather than
up-front design, and are worth calling out explicitly because they materially changed
system behaviour:

- **Short-circuiting on empty retrieval, rather than instructing the model to say "I
  don't know":** small instruction-tuned models frequently ignore an in-prompt
  instruction to admit ignorance and instead free-associate from their system-prompt
  persona. Deciding this outside the model — in `RAGConversationEngine.chat` — removed
  an entire class of hallucinated answers to out-of-scope questions.
- **Score-threshold filtering at the retriever, not the prompt:** see Section 4.5. Handling
  this as a retrieval-layer decision, rather than asking the generator to judge relevance
  itself, was both more reliable and easier to unit-test in isolation.
- **Query augmentation using only the single most recent user turn, not the full
  history:** using the full history for retrieval was tried first and tended to pull in
  chunks relevant to earlier, now-irrelevant parts of the conversation; a single prior
  turn was sufficient to resolve the elliptical follow-ups this project targets without
  that side effect.
- **Dependency-injected summarization function:** discussed in Section 4.8; this was
  primarily a testability decision, but it also means the memory module has zero
  coupling to which LLM backend is active, which mattered once two backends needed
  to share the same memory implementation for a fair comparison.
- **Explicit section labels in the prompt** ("Retrieved Knowledge:", "Conversation
  History:", "Current User Question:"): unlabelled prompts, where the model has to infer
  which text is retrieved context versus conversation history versus the actual question,
  produced visibly more confused responses in early testing with both backends.

---

# 5. IMPLEMENTATION

## 5.1 Codebase Structure

| Module / File | Purpose |
|---|---|
| `src/rag_engine/pipeline.py` | `RAGConversationEngine` — orchestrates one full conversational turn |
| `src/rag_engine/config.py` | Central configuration: model registry, chunking/retrieval/memory thresholds, prompt templates |
| `src/rag_engine/ingestion/loader.py` | Loads raw documents from the knowledge base directory |
| `src/rag_engine/ingestion/chunker.py` | Structural + semantic-merge chunking |
| `src/rag_engine/embeddings/embedder.py` | Sentence Transformer wrapper (`get_default_embedder`) |
| `src/rag_engine/retrieval/vector_store.py` | FAISS index wrapper — `IndexedChunk`, `search`, `save`/`load` |
| `src/rag_engine/retrieval/retriever.py` | Top-k semantic retrieval with score-threshold filtering |
| `src/rag_engine/indexing.py` | `load_or_build_vector_store` — idempotent index construction/loading |
| `src/rag_engine/memory/conversation_memory.py` | Per-session turn buffer + rolling LLM summarization |
| `src/rag_engine/prompting/prompt_builder.py` | `build_messages`, `format_context` |
| `src/rag_engine/llm/base.py` | Abstract `LLMBackend` interface |
| `src/rag_engine/llm/hf_backend.py` | HuggingFace Transformers backend implementation |
| `src/rag_engine/evaluation/metrics.py` | BLEU, ROUGE, BERTScore, retrieval precision/recall, groundedness heuristic |
| `webapp/app.py` | Streamlit chat interface |
| `scripts/build_index.py` | Standalone CLI to (re)build the FAISS index |
| `scripts/chat_cli.py` | Terminal chat client against `RAGConversationEngine` |
| `scripts/run_comparison.py` | Ad hoc side-by-side comparison of two backends on demand |
| `eval/run_eval.py` | Full automated evaluation harness (Section 6) |
| `eval/test_qa.json` | 18-item hand-labeled evaluation set |
| `tests/` | Unit test suite (Section 5.3) |

## 5.2 Configuration Reference

All tunables live in one place, `config.py`, so the pipeline's behaviour can be adjusted
without touching any other file. The key values used throughout this dissertation are
reproduced in Appendix C; the most consequential are `RETRIEVAL_SCORE_THRESHOLD =
0.25` (Section 4.5), `MAX_VERBATIM_TURNS = 6` / `SUMMARY_TRIGGER_TURNS = 8`
(Section 4.8), and the two registered LLM backends, `qwen2.5-1.5b`
(`Qwen/Qwen2.5-1.5B-Instruct`) and `tinyllama-1.1b`
(`TinyLlama/TinyLlama-1.1B-Chat-v1.0`), compared in Section 7.

## 5.3 Testing

The codebase carries a `pytest` suite of 20 tests: `test_chunker.py` (structural and
semantic chunk-merging behaviour), `test_memory.py` (context formatting,
summarization triggering/threshold behaviour, session reset, last-user-query retrieval),
`test_pipeline.py` (short-circuit behaviour on empty retrieval, LLM invocation when
chunks are retrieved, memory recording of short-circuited responses — all against a
mocked `LLMBackend`), and `test_vector_store.py` (nearest-neighbour ordering,
empty-store behaviour, save/load round-tripping). Nineteen of these run by default and
all nineteen pass; the twentieth, `test_pipeline_smoke.py`, is an explicit end-to-end
smoke test that downloads and runs a real model and is skipped unless
`RUN_SMOKE_TESTS=1` is set, precisely so that the fast unit suite can be run in seconds
during ordinary development without needing model weights on disk.

## 5.4 Streamlit Demonstration Interface

`webapp/app.py` provides an interactive chat UI over `RAGConversationEngine`,
letting a user hold a multi-turn conversation against the fintech knowledge base
described in Appendix D, with retrieved source documents displayed alongside each
answer for transparency.

## 5.5 Command-Line Utilities

`scripts/build_index.py` rebuilds the FAISS index from the knowledge base directory
on demand (e.g., after adding or editing a document); `scripts/chat_cli.py` gives a
terminal-based chat client for quick manual testing without starting the Streamlit
server; `scripts/run_comparison.py` runs both configured backends against the same
ad hoc query for a quick side-by-side qualitative check outside the full evaluation
harness.

---

# 6. EVALUATION METHODOLOGY

## 6.1 Test Dataset

`eval/test_qa.json` contains 18 hand-labeled question/reference-answer/expected-
source triples spanning all six documents in the demonstration knowledge base
(Appendix D): account management, payments and transfers, disputes and chargebacks,
fees and limits, security and fraud, and API integration. Each item records the question,
a reference answer written by hand, and the document ID that should be retrieved as
the supporting source, which is what makes automatic retrieval precision/recall
possible without additional human judgement.

## 6.2 Metrics

`eval/run_eval.py` computes, for every configured model, the following metrics over
every test item (implemented in `evaluation/metrics.py`):

- **BLEU** (`sacrebleu.sentence_bleu`) — n-gram precision of the generated answer
  against the reference answer.
- **ROUGE-1 / ROUGE-2 / ROUGE-L F-measure** (`rouge_score`, with stemming) —
  n-gram and longest-common-subsequence recall/precision overlap with the reference.
- **BERTScore F1** (`bert_score`, using `distilbert-base-uncased` as a lightweight,
  CPU-friendly encoder) — contextual embedding similarity between generated and
  reference answers, intended to capture semantic equivalence that surface n-gram
  metrics miss.
- **Retrieval precision/recall** — precision is the fraction of retrieved chunks whose
  source document matches the single known-relevant document for that question;
  recall is binary (1 if the relevant document was retrieved at all, 0 otherwise), since
  each test question is labeled with exactly one ground-truth source.
- **Groundedness overlap** — a lightweight heuristic proxy for hallucination: the
  fraction of the generated answer's content words (length > 3 characters, to
  approximate skipping stopwords) that also appear in the retrieved context text
  actually passed to the model. This is explicitly documented in the code as a fast
  heuristic suitable for a dissertation-scale evaluation and not a substitute for a
  proper NLI/entailment-based hallucination detector — a limitation carried forward
  into Section 7.4 and Section 9.
- **Latency** — end-to-end wall-clock time per turn in milliseconds, measured directly
  on `ChatResult.latency_ms`.

In addition, `write_human_eval_template` writes a blank rubric
(`eval/results/human_eval_template.csv`, one row per model per question, with
relevance/coherence/factuality/fluency columns on a 1–5 scale) for optional manual
scoring; this was populated as a template but manual scoring itself was treated as
optional given the time available and is noted as future work in Section 9.

## 6.3 Experimental Setup

Both registered backends — `qwen2.5-1.5b` (Qwen2.5-1.5B-Instruct) and
`tinyllama-1.1b` (TinyLlama-1.1B-Chat-v1.0) — were evaluated against the same FAISS
index, the same retriever configuration (`TOP_K = 4`, score threshold 0.25), and a fresh
`ConversationMemory` per test item (each test question is evaluated as an isolated
single-turn session, then the session is reset, so multi-turn memory effects are not a
confound in this particular comparison — multi-turn behaviour is instead demonstrated
qualitatively in Appendix A). Both models were run on CPU, consistent with the
project's constraint of not depending on any external GPU service. Results were
written per-model to `eval/results/{model_key}_results.json` and summarized into
`eval/results/comparison.csv`.

---

# 7. RESULTS AND DISCUSSION

## 7.1 Quantitative Comparison

Results below are produced directly by `eval/run_eval.py` over the full 18-question
test set and written to `eval/results/comparison.csv`; per-question detail is in
`eval/results/qwen2.5-1.5b_results.json` and `eval/results/tinyllama-1.1b_results.json`.

| Metric | Qwen2.5-1.5B-Instruct | TinyLlama-1.1B-Chat |
|---|---|---|
| BLEU | 20.76 | 13.77 |
| ROUGE-1 (F1) | 0.477 | 0.333 |
| ROUGE-2 (F1) | 0.361 | 0.263 |
| ROUGE-L (F1) | 0.448 | 0.305 |
| BERTScore F1 | 0.843 | 0.821 |
| Retrieval precision | 0.630 | 0.630 |
| Retrieval recall | 1.000 | 1.000 |
| Groundedness overlap | 0.777 | 0.758 |
| Mean latency (ms) | 9,107.1 | 14,660.3 |

## 7.2 Qualitative Analysis

A representative transcript (question `qa-02`, model `qwen2.5-1.5b`) illustrates a
correctly grounded, well-paraphrased answer:

> **Q:** How long do I have to reopen an account I closed myself?
> **Reference:** You can reopen a voluntarily closed account within 90 days by
> contacting support and completing identity re-verification; after that you must
> register a new account.
> **Generated answer:** According to the information provided, if you close your own
> account voluntarily within 90 days, you can reopen it by contacting support and
> completing identity re-verification. After 90 days, you will need to register a new
> account.
> **Retrieved sources:** account_management, account_management, security_and_fraud,
> security_and_fraud — ROUGE-L 0.625, BLEU 26.9, groundedness 0.78+.

This item also illustrates a recurring pattern across the test set: retrieval precision
is frequently 0.5 rather than 1.0 even when the correct document is always present in
the top-4 (recall = 1.0 throughout) — `TOP_K = 4` regularly pulls in two chunks from a
plausible but not strictly relevant second document (here, `security_and_fraud`
alongside `account_management`), which the 0.25 score threshold does not filter out
because those chunks are still topically close. Full transcripts and per-question
metrics for every one of the 18 questions and both models are available in the two
`*_results.json` files referenced above; they are not reproduced in full here for length.

## 7.3 Discussion of Findings

The most notable finding is that Qwen2.5-1.5B-Instruct dominates TinyLlama-1.1B-Chat
on this evaluation set: it scores higher on every automated quality metric and is also
roughly 38% faster per turn (9.1 s vs. 14.7 s mean latency). This is not the
quality/latency trade-off one might expect between a larger and a smaller model of
similar generation. Inspection of the per-question outputs suggests two contributing
factors: Qwen2.5-1.5B-Instruct tends to produce answers close to the natural length of
the reference answers, while TinyLlama-1.1B-Chat more often runs further toward the
`MAX_NEW_TOKENS = 256` cap with additional restating and hedging language, which
both lowers n-gram/embedding overlap with the (concise) reference answers and adds
generation time. This suggests that, for this system's use case — short, factual support
answers — model instruction-following quality on "be concise and grounded" matters
at least as much as raw parameter count, and that Qwen2.5-1.5B-Instruct is the better
default of the two for this deployment shape; TinyLlama-1.1B-Chat's main advantage
would be a smaller memory footprint, which was not separately measured here.

Retrieval precision (0.630 for both models, since both share the same retriever and
index) and recall (1.0 for both) being identical across backends confirms that, as
expected by construction, retrieval quality in this system is entirely a function of the
embedding model, chunking, and score threshold (Sections 4.2–4.5), not of which LLM
backend is generating the final answer — which is exactly the separation of concerns
the architecture in Section 4.1 was designed to produce. The gap between perfect
recall (1.0) and moderate precision (0.630) indicates the current `TOP_K = 4` /
threshold-0.25 configuration is tuned toward not missing the correct document at the
cost of sometimes including one adjacent, partially-relevant document alongside it
(Section 7.2) — an acceptable trade-off for a support-answer use case where the
generator is instructed to use only what is actually relevant, but one that a stricter
production deployment might tune differently (e.g., lowering `TOP_K` to 2–3).

The groundedness overlap heuristic (0.777 / 0.758) is directionally consistent with the
quality metrics — the better-scoring model is also the more grounded one by this
measure — but Section 7.4 discusses why this should be read cautiously rather than
as a rigorous hallucination rate.

## 7.4 Limitations of the Evaluation

The 18-item test set, while covering all six knowledge-base domains, is small by the
standards of NLP benchmarking and was hand-written by the author, so results should
be read as indicative of relative behaviour between the two backends on this
knowledge base rather than as a general claim about either model's capability.
Retrieval recall is defined in binary, single-relevant-document terms, which does not
penalize a system for retrieving multiple correct documents or reward partial credit
across multi-document questions — none of the current 18 questions require evidence
from more than one document, but a broader future test set (Section 9) should include
some. The groundedness/hallucination metric is a lexical-overlap heuristic, not an
entailment-based check, and can be fooled by an answer that reuses context words
without actually being supported by them, or conversely penalize a correct paraphrase
that avoids the context's exact wording.

---

# 8. CONCLUSIONS AND RECOMMENDATIONS

This dissertation set out to build a multi-turn, retrieval-grounded conversational engine
that resolves elliptical follow-up questions, keeps prompt length bounded across long
sessions, and can be evaluated on open-source model backends without any proprietary
API dependency. All of the architectural objectives in Section 2 were implemented and
are covered by unit tests: query-augmented retrieval, score-threshold filtering to
suppress ungrounded generation, an explicitly structured prompt, an injectable-
summarizer conversation memory, and a swappable LLM backend abstraction that let two
models be compared on identical retrieval and memory infrastructure. On the 18-question
evaluation set (Section 7), Qwen2.5-1.5B-Instruct was the clear better choice of the two
backends compared — higher on every quality metric and faster — and retrieval recall
was perfect (1.0) for both, confirming the retrieval layer generalizes independently of
which generator is attached to it.

The central engineering lesson from this project is that several of the behaviours that
matter most in a conversational RAG system — resolving follow-ups, refusing to answer
ungrounded questions, keeping prompts bounded — are more reliably handled as explicit
control-flow decisions in the orchestration layer (query augmentation before retrieval,
short-circuiting on empty retrieval, injected summarization) than as instructions left to
the language model's discretion inside the prompt. This pattern held consistently across
both backends tested and is the recommendation this dissertation would make to
anyone building a similar system: treat the failure modes you can detect deterministically
(no relevant chunks retrieved, history growing past a length threshold) as code-level
decisions, and reserve the prompt for what genuinely requires language understanding.

## Recommendations for future deployment

Before any production use, the score threshold and chunking parameters should be
re-tuned against the organization's actual documents rather than reused from this
demonstration knowledge base; the groundedness heuristic should be replaced with a
proper entailment-based hallucination check; and the evaluation set should be
expanded well beyond 18 questions, ideally with independent human labeling rather
than author-written references, before drawing conclusions about production readiness.

---

# 9. LIMITATIONS AND FUTURE WORK

- **Active/adaptive retrieval**: the system retrieves exactly once per turn, before
  generation begins. Following Jiang et al. (2023), a natural extension is to let the
  model trigger additional retrieval mid-generation when it judges its own context
  insufficient.
- **Entailment-based hallucination detection**: replacing the lexical-overlap
  groundedness heuristic (Section 6.2) with an NLI/entailment model would give a
  more defensible hallucination measure.
- **Larger, independently-labeled evaluation set**: expand past 18 hand-written items,
  ideally with reference answers and relevance judgments produced by someone other
  than the system's author, and include multi-document questions.
- **Additional/larger backends**: the current comparison is limited to two small
  (1–1.5B parameter) CPU-friendly models; extending the comparison to a larger or
  gated model (e.g., a Llama-3 or Mistral variant, already anticipated by the
  `HUGGINGFACE_TOKEN` configuration hook in `config.py`) would test whether the
  same architectural choices continue to matter at larger model scale.
- **Human evaluation**: `eval/results/human_eval_template.csv` is generated by the
  harness but was not filled in as part of this dissertation; completing manual
  relevance/coherence/factuality/fluency scoring would corroborate the automated
  metrics.
- **Production hardening**: authentication, rate limiting, structured logging/observability,
  and a managed or horizontally-scaled vector store were explicitly out of scope
  (Section 3) and would be required before any real deployment.

---

# 10. REFERENCES

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L.,
   and Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information
   Processing Systems*, 30.
2. Devlin, J., Chang, M. W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep
   bidirectional transformers for language understanding. *Proceedings of NAACL-HLT
   2019*.
3. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis,
   M., Yih, W. T., Rocktaschel, T., Riedel, S., and Kiela, D. (2020). Retrieval-augmented
   generation for knowledge-intensive NLP tasks. *Advances in Neural Information
   Processing Systems*, 33.
4. Izacard, G. and Grave, E. (2021). Leveraging passage retrieval with generative models
   for open domain question answering. *Proceedings of EACL 2021*.
5. Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., et al. (2023).
   Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint
   arXiv:2307.09288*.
6. Johnson, J., Douze, M., and Jegou, H. (2019). Billion-scale similarity search with GPUs.
   *IEEE Transactions on Big Data*, 7(3).
7. Reimers, N. and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using
   siamese BERT-networks. *Proceedings of EMNLP-IJCNLP 2019*.
8. Jiang, Z., Xu, F. F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., and
   Neubig, G. (2023). Active retrieval augmented generation. *Proceedings of EMNLP
   2023*.
9. Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., et al. (2023). ToolLLM: Facilitating
   large language models to master 16000+ real-world APIs. *arXiv preprint
   arXiv:2307.16789*.
10. Chen, D., Fisch, A., Weston, J., and Bordes, A. (2017). Reading Wikipedia to answer
    open-domain questions. *Proceedings of ACL 2017*.

---

# 11. ABBREVIATIONS

| Abbreviation | Full Form |
|---|---|
| AIML | Artificial Intelligence and Machine Learning |
| API | Application Programming Interface |
| BERT | Bidirectional Encoder Representations from Transformers |
| BLEU | Bilingual Evaluation Understudy |
| BERTScore | Automatic text evaluation metric using contextual BERT embeddings |
| FAISS | Facebook AI Similarity Search |
| HuggingFace | Open-source AI platform for model hosting and libraries |
| LLM | Large Language Model |
| NLI | Natural Language Inference |
| NLP | Natural Language Processing |
| RAG | Retrieval-Augmented Generation |
| ROUGE | Recall-Oriented Understudy for Gisting Evaluation |
| SBERT | Sentence-BERT |
| WILP | Work Integrated Learning Programme |

---

# APPENDIX A — SAMPLE CONVERSATION TRANSCRIPT

Real, unedited output from the evaluation run (`eval/results/qwen2.5-1.5b_results.json`),
model `qwen2.5-1.5b`:

**qa-01**
- Q: What documents do I need to open a business account?
- Reference: A certificate of incorporation and the tax identification number of the
  registered entity, plus a government-issued photo ID, address, and email.
- Generated: "To open a business account, you will need to provide the following
  documents: 1. A certificate of incorporation. 2. The tax identification number of the
  registered entity."
- Retrieved sources: account_management, fees_and_limits, fees_and_limits,
  account_management — retrieval precision 0.5, recall 1.0, BLEU 26.34, ROUGE-L
  0.490, groundedness 0.714, latency 12,193.6 ms.

**qa-02**
- Q: How long do I have to reopen an account I closed myself?
- Reference: You can reopen a voluntarily closed account within 90 days by contacting
  support and completing identity re-verification; after that you must register a new
  account.
- Generated: "According to the information provided, if you close your own account
  voluntarily within 90 days, you can reopen it by contacting support and completing
  identity re-verification. After 90 days, you will need to register a new account."
- Retrieved sources: account_management, account_management, security_and_fraud,
  security_and_fraud — retrieval precision 0.5, recall 1.0, BLEU 26.89, ROUGE-L 0.625,
  latency reflects the pattern discussed in Section 7.2.

Both examples show the answer staying within the bounds of the retrieved knowledge
and citing/paraphrasing it directly rather than introducing unsupported claims,
consistent with the system prompt's grounding instruction (Section 4.6). Full
per-question transcripts for all 18 questions, both models, are in
`eval/results/qwen2.5-1.5b_results.json` and `eval/results/tinyllama-1.1b_results.json`.

# APPENDIX B — EVALUATION DATASET (SAMPLE)

Representative entries from `eval/test_qa.json` (18 items total, spanning all six
knowledge-base domains):

```json
{
  "id": "qa-01",
  "question": "What documents do I need to open a business account?",
  "reference_answer": "A certificate of incorporation and the tax identification
    number of the registered entity, plus a government-issued photo ID, address,
    and email.",
  "expected_source": "account_management"
},
{
  "id": "qa-04",
  "question": "What is the maximum amount a verified personal account can send
    in a single transaction?",
  "reference_answer": "$10,000 per single transaction, and up to $25,000 per
    rolling 30-day period.",
  "expected_source": "payments_and_transfers"
}
```

# APPENDIX C — CONFIGURATION REFERENCE

| Parameter | Value | Purpose |
|---|---|---|
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence embedding model |
| `LLM_MODELS` | `qwen2.5-1.5b`, `tinyllama-1.1b` | Registered chat backends |
| `CHUNK_TARGET_WORDS` | 220 | Target chunk size |
| `CHUNK_MAX_WORDS` | 320 | Hard chunk size ceiling |
| `CHUNK_OVERLAP_WORDS` | 30 | Overlap between adjacent chunks |
| `SEMANTIC_MERGE_SIMILARITY_THRESHOLD` | 0.55 | Cosine threshold for merging adjacent paragraphs |
| `TOP_K` | 4 | Chunks retrieved per query |
| `RETRIEVAL_SCORE_THRESHOLD` | 0.25 | Minimum cosine similarity to keep a retrieved chunk |
| `MAX_VERBATIM_TURNS` | 6 | Turns kept verbatim in memory |
| `SUMMARY_TRIGGER_TURNS` | 8 | Turn count that triggers rolling summarization |
| `MAX_NEW_TOKENS` | 256 | Generation length cap |
| `GENERATION_TEMPERATURE` | 0.3 | Sampling temperature for chat generation |
| `BERTSCORE_MODEL_TYPE` | `distilbert-base-uncased` | Encoder used for BERTScore |

# APPENDIX D — KNOWLEDGE BASE DOMAIN OVERVIEW

The demonstration knowledge base (`data/knowledge_base/`) models a fintech customer-
support domain across six documents: `account_management.md`,
`payments_and_transfers.md`, `disputes_and_chargebacks.md`, `fees_and_limits.md`,
`security_and_fraud.md`, and `api_integration_faq.md`. Every item in the 18-question
evaluation set (Appendix B) is labeled against exactly one of these six documents as its
expected retrieval source.
