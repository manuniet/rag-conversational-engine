"""Automated metrics for the dissertation's Evaluation Framework: BLEU,
ROUGE, BERTScore, retrieval precision/recall, and a hallucination heuristic.
Latency is measured directly on `ChatResult.latency_ms` by the caller.
"""
from __future__ import annotations

import sacrebleu
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer

from .. import config

_rouge_scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def compute_bleu(candidate: str, reference: str) -> float:
    return sacrebleu.sentence_bleu(candidate, [reference]).score


def compute_rouge(candidate: str, reference: str) -> dict[str, float]:
    scores = _rouge_scorer.score(reference, candidate)
    return {key: value.fmeasure for key, value in scores.items()}


def compute_bertscore(
    candidates: list[str], references: list[str], model_type: str = config.BERTSCORE_MODEL_TYPE
) -> list[float]:
    _, _, f1 = bert_score_fn(candidates, references, model_type=model_type, verbose=False)
    return f1.tolist()


def retrieval_precision_recall(
    retrieved_doc_ids: list[str], expected_doc_id: str
) -> tuple[float, float]:
    """Precision/recall against a single known-relevant source document per
    question. Recall is binary here (was the relevant doc retrieved at all)
    since each test question maps to exactly one ground-truth document.
    """
    if not retrieved_doc_ids:
        return 0.0, 0.0
    relevant_retrieved = sum(1 for doc_id in retrieved_doc_ids if doc_id == expected_doc_id)
    precision = relevant_retrieved / len(retrieved_doc_ids)
    recall = 1.0 if relevant_retrieved > 0 else 0.0
    return precision, recall


def hallucination_overlap_score(answer: str, context: str) -> float:
    """Lightweight proxy for groundedness: fraction of the answer's content
    words (length > 3, to skip stopwords/articles) that also appear in the
    retrieved context. This is NOT a substitute for a proper NLI/entailment
    hallucination detector -- it is documented here as a fast heuristic
    suitable for a dissertation-scale evaluation, with rigorous entailment
    scoring noted as future work.
    """
    answer_words = {w.lower().strip(".,!?;:\"'") for w in answer.split() if len(w) > 3}
    if not answer_words:
        return 1.0
    context_words = {w.lower().strip(".,!?;:\"'") for w in context.split() if len(w) > 3}
    grounded = answer_words & context_words
    return len(grounded) / len(answer_words)
