"""Core data models shared across indexing, ingestion, search, and API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    source: str  # e.g. "mse", "mathoverflow", "zhihu", "custom"
    title: str
    body: str
    url: str = ""
    tags: list[str] = field(default_factory=list)
    formulas: list[str] = field(default_factory=list)
    score: int = 0
    author: str = ""
    created_at: str = ""
    language: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "body": self.body,
            "url": self.url,
            "tags": list(self.tags),
            "formulas": list(self.formulas),
            "score": self.score,
            "author": self.author,
            "created_at": self.created_at,
            "language": self.language,
        }


@dataclass
class FormulaMatch:
    latex: str
    similarity: float
    matched_paths: int


@dataclass
class SearchHit:
    doc: Document
    final_score: float
    formula_score: float = 0.0
    text_score: float = 0.0
    dense_score: float = 0.0
    snippet: str = ""
    matched_formulas: list[FormulaMatch] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc.doc_id,
            "source": self.doc.source,
            "title": self.doc.title,
            "body": self.doc.body,
            "snippet": self.snippet,
            "url": self.doc.url,
            "tags": self.doc.tags,
            "formulas": self.doc.formulas,
            "score": self.doc.score,
            "author": self.doc.author,
            "created_at": self.doc.created_at,
            "language": self.doc.language,
            "final_score": round(self.final_score, 6),
            "formula_score": round(self.formula_score, 6),
            "text_score": round(self.text_score, 6),
            "dense_score": round(self.dense_score, 6),
            "matched_formulas": [
                {
                    "latex": m.latex,
                    "similarity": round(m.similarity, 4),
                    "matched_paths": m.matched_paths,
                }
                for m in self.matched_formulas
            ],
        }
