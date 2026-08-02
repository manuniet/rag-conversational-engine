"""Runs the full automated evaluation framework (BLEU, ROUGE, BERTScore,
latency, retrieval precision/recall, groundedness heuristic) for every
configured model over eval/test_qa.json, then writes per-model results, a
comparison table, and a blank human-evaluation rubric for manual scoring.

Usage: python eval/run_eval.py
"""
from __future__ import annotations

import csv
import json
import statistics

from rag_engine import config
from rag_engine.embeddings.embedder import get_default_embedder
from rag_engine.evaluation import metrics
from rag_engine.indexing import load_or_build_vector_store
from rag_engine.llm.hf_backend import get_llm_backend, unload_llm_backend
from rag_engine.memory.conversation_memory import ConversationMemory
from rag_engine.pipeline import RAGConversationEngine
from rag_engine.retrieval.retriever import Retriever

SUMMARY_KEYS = [
    "bleu",
    "rouge1",
    "rouge2",
    "rougeL",
    "bertscore_f1",
    "retrieval_precision",
    "retrieval_recall",
    "groundedness_overlap",
    "latency_ms",
]


def load_test_qa() -> list[dict]:
    return json.loads((config.EVAL_DIR / "test_qa.json").read_text(encoding="utf-8"))


def evaluate_model(model_key: str, retriever: Retriever, test_items: list[dict]) -> list[dict]:
    backend = get_llm_backend(model_key)
    engine = RAGConversationEngine(
        llm_backend=backend, retriever=retriever, memory=ConversationMemory()
    )

    results = []
    for item in test_items:
        session_id = f"eval-{item['id']}"
        chat_result = engine.chat(session_id, item["question"])
        engine.reset_session(session_id)

        retrieved_doc_ids = [s["doc_id"] for s in chat_result.sources]
        precision, recall = metrics.retrieval_precision_recall(
            retrieved_doc_ids, item["expected_source"]
        )
        rouge = metrics.compute_rouge(chat_result.answer, item["reference_answer"])

        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": chat_result.answer,
                "reference_answer": item["reference_answer"],
                "expected_source": item["expected_source"],
                "retrieved_sources": retrieved_doc_ids,
                "bleu": metrics.compute_bleu(chat_result.answer, item["reference_answer"]),
                "rouge1": rouge["rouge1"],
                "rouge2": rouge["rouge2"],
                "rougeL": rouge["rougeL"],
                "retrieval_precision": precision,
                "retrieval_recall": recall,
                "groundedness_overlap": metrics.hallucination_overlap_score(
                    chat_result.answer, chat_result.context_text
                ),
                "latency_ms": chat_result.latency_ms,
            }
        )

    unload_llm_backend(model_key)
    return results


def attach_bertscore(results: list[dict]) -> None:
    candidates = [r["answer"] for r in results]
    references = [r["reference_answer"] for r in results]
    for r, f1 in zip(results, metrics.compute_bertscore(candidates, references)):
        r["bertscore_f1"] = f1


def summarize(results: list[dict]) -> dict:
    return {key: round(statistics.mean(r[key] for r in results), 4) for key in SUMMARY_KEYS}


def write_human_eval_template(results_by_model: dict[str, list[dict]]) -> None:
    path = config.EVAL_RESULTS_DIR / "human_eval_template.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "question_id",
                "question",
                "answer",
                "relevance_1to5",
                "coherence_1to5",
                "factuality_1to5",
                "fluency_1to5",
                "notes",
            ]
        )
        for model_key, results in results_by_model.items():
            for r in results:
                writer.writerow([model_key, r["id"], r["question"], r["answer"], "", "", "", "", ""])
    print(f"Wrote blank human evaluation rubric to {path}")


def main() -> None:
    config.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_items = load_test_qa()

    embedder = get_default_embedder()
    vector_store = load_or_build_vector_store(embedder)
    retriever = Retriever(vector_store=vector_store, embedder=embedder)

    summaries: dict[str, dict] = {}
    results_by_model: dict[str, list[dict]] = {}

    for model_key in config.LLM_MODELS:
        print(f"\n=== Evaluating {model_key} ===")
        results = evaluate_model(model_key, retriever, test_items)
        attach_bertscore(results)
        results_by_model[model_key] = results

        out_path = config.EVAL_RESULTS_DIR / f"{model_key}_results.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")

        summary = summarize(results)
        summaries[model_key] = summary
        for key, value in summary.items():
            print(f"  {key}: {value}")

    comparison_path = config.EVAL_RESULTS_DIR / "comparison.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + SUMMARY_KEYS)
        for model_key, summary in summaries.items():
            writer.writerow([model_key] + [summary[key] for key in SUMMARY_KEYS])
    print(f"\nWrote comparison table to {comparison_path}")

    write_human_eval_template(results_by_model)


if __name__ == "__main__":
    main()
