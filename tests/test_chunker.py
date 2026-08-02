from __future__ import annotations

import numpy as np

from rag_engine.ingestion.chunker import (
    chunk_document,
    semantic_merge,
    split_into_paragraphs,
    split_into_sections,
)
from rag_engine.ingestion.loader import RawDocument


def test_split_into_sections_splits_on_markdown_headings():
    text = "# Title\nintro text\n\n## Section A\nbody a\n\n## Section B\nbody b"
    sections = split_into_sections(text)
    headings = [heading for heading, _ in sections]
    assert headings == ["Title", "Section A", "Section B"]


def test_split_into_sections_handles_no_headings():
    text = "just a plain paragraph with no markdown headings"
    sections = split_into_sections(text)
    assert len(sections) == 1
    assert sections[0][0] == ""
    assert sections[0][1] == text


def test_split_into_paragraphs_drops_blank_lines():
    text = "para one\n\n\npara two\n\npara three"
    paragraphs = split_into_paragraphs(text)
    assert paragraphs == ["para one", "para two", "para three"]


def _fake_embed_fn(texts):
    """Returns near-identical vectors for similar-topic mini-chunks (those
    containing 'cat') and a different vector for everything else, so the
    merge decision is deterministic and easy to assert on.
    """
    vectors = []
    for text in texts:
        if "cat" in text.lower():
            vectors.append(np.array([1.0, 0.0, 0.0]))
        else:
            vectors.append(np.array([0.0, 1.0, 0.0]))
    return np.array(vectors)


def test_semantic_merge_merges_similar_neighbors_and_splits_dissimilar():
    mini_chunks = ["cats are great pets", "cats also sleep a lot", "dogs need daily walks"]
    merged = semantic_merge(
        mini_chunks, embed_fn=_fake_embed_fn, similarity_threshold=0.9, max_words=100
    )
    assert len(merged) == 2
    assert "cats are great pets" in merged[0]
    assert "cats also sleep a lot" in merged[0]
    assert merged[1] == "dogs need daily walks"


def test_semantic_merge_single_chunk_passthrough():
    assert semantic_merge(["only one"], _fake_embed_fn, 0.9, 100) == ["only one"]


def test_chunk_document_without_embed_fn_uses_structural_split_only():
    doc = RawDocument(
        doc_id="sample",
        source_path=None,  # not used by chunk_document
        text="## Heading One\nFirst paragraph.\n\nSecond paragraph.\n\n## Heading Two\nThird paragraph.",
    )
    chunks = chunk_document(doc, target_words=3, overlap_words=0, max_words=4)
    assert all(c.doc_id == "sample" for c in chunks)
    assert chunks[0].section_title == "Heading One"
    assert any(c.section_title == "Heading Two" for c in chunks)
    # chunk_id should combine doc_id and the running chunk index
    assert chunks[0].chunk_id == "sample::0"
