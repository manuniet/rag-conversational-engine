"""Document ingestion: load the raw knowledge base files from disk."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RawDocument:
    doc_id: str
    source_path: Path
    text: str


def load_markdown_documents(directory: Path) -> list[RawDocument]:
    """Load every .md file in `directory` into a RawDocument.

    `doc_id` is the filename without extension, used downstream as the
    citation tag shown to the user (e.g. "[fees_and_limits]").
    """
    documents: list[RawDocument] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        documents.append(RawDocument(doc_id=path.stem, source_path=path, text=text))
    return documents
