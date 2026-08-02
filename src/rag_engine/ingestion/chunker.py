"""Semantic chunking of raw documents.

Implements the "semantic chunking" step from the dissertation's Scope of Work in
two passes:

1. Structural split: break each document on markdown headings, then on
   paragraph boundaries, then pack paragraphs into word-bounded mini-chunks
   (with a small word overlap so a fact near a chunk boundary isn't lost).
2. Semantic merge: embed each mini-chunk and greedily merge consecutive
   mini-chunks whose cosine similarity stays above a threshold, up to a max
   chunk size. This keeps topically continuous text together instead of
   chunking purely on a fixed word count.

The embedding step is injected as a callable so this module has no
dependency on any specific embedding library and stays trivially unit
testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .loader import RawDocument

EmbedFn = Callable[[Sequence[str]], np.ndarray]

_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    section_title: str
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}::{self.chunk_index}"


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown text on headings, returning (heading, body) pairs."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        heading = match.group(1).strip()
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((heading, body))
    return sections


def split_into_paragraphs(section_text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text)]
    return [p for p in paragraphs if p]


def _pack_paragraphs(
    paragraphs: list[str], target_words: int, overlap_words: int, max_words: int
) -> list[str]:
    """Greedily pack paragraphs into chunks near `target_words`, carrying a
    small word overlap from the end of one chunk into the start of the next.
    """
    packed: list[str] = []
    current_words: list[str] = []

    for paragraph in paragraphs:
        paragraph_words = paragraph.split()
        if current_words and len(current_words) + len(paragraph_words) > max_words:
            packed.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words else []
        current_words.extend(paragraph_words)
        if len(current_words) >= target_words:
            packed.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words else []

    if current_words:
        packed.append(" ".join(current_words))

    return packed


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    return float(np.dot(a, b) / denom)


def semantic_merge(
    mini_chunks: list[str],
    embed_fn: EmbedFn,
    similarity_threshold: float,
    max_words: int,
) -> list[str]:
    """Greedily merge consecutive mini-chunks while they stay semantically
    similar (cosine similarity of their embeddings) and under `max_words`.
    """
    if len(mini_chunks) <= 1:
        return mini_chunks

    embeddings = embed_fn(mini_chunks)
    merged: list[str] = []
    current_text = mini_chunks[0]
    current_embedding = embeddings[0]

    for text, embedding in zip(mini_chunks[1:], embeddings[1:]):
        combined_word_count = len(current_text.split()) + len(text.split())
        similarity = _cosine_similarity(current_embedding, embedding)
        if similarity >= similarity_threshold and combined_word_count <= max_words:
            current_text = current_text + " " + text
            # Re-average the embedding so further merge decisions reflect
            # the growing chunk's overall meaning, not just its last piece.
            current_embedding = (current_embedding + embedding) / 2
        else:
            merged.append(current_text)
            current_text = text
            current_embedding = embedding

    merged.append(current_text)
    return merged


def chunk_document(
    doc: RawDocument,
    target_words: int,
    overlap_words: int,
    max_words: int,
    embed_fn: EmbedFn | None = None,
    similarity_threshold: float = 0.55,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    chunk_index = 0

    for heading, body in split_into_sections(doc.text):
        paragraphs = split_into_paragraphs(body)
        if not paragraphs:
            continue
        mini_chunks = _pack_paragraphs(paragraphs, target_words, overlap_words, max_words)
        if embed_fn is not None:
            mini_chunks = semantic_merge(mini_chunks, embed_fn, similarity_threshold, max_words)
        for text in mini_chunks:
            prefixed = f"{heading}: {text}" if heading else text
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_index=chunk_index,
                    section_title=heading,
                    text=prefixed,
                )
            )
            chunk_index += 1

    return chunks
