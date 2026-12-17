"""Bilingual (English + CJK) tokenizer for SQLite FTS5.

SQLite's built-in `unicode61` tokenizer treats contiguous Chinese characters as
a single token. To enable accurate Chinese retrieval with zero external C
dependencies, we emit overlapping CJK bigrams alongside normalized ASCII words
and numbers (and unigrams for single-character CJK segments).
"""

from __future__ import annotations

import re

_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "what", "when", "where", "which", "who",
    "why", "will", "with",
})


def tokenize_terms(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens: list[str] = []
    for match in _SEGMENT_RE.finditer(text.lower()):
        seg = match.group(0)
        if _CJK_CHAR_RE.match(seg[0]):
            if len(seg) == 1:
                tokens.append(seg)
            else:
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
        else:
            if drop_stopwords and seg in _EN_STOPWORDS:
                continue
            tokens.append(seg)
    return tokens


def tokenize_for_fts(text: str) -> str:
    """Return a whitespace-joined token stream ready for SQLite FTS5."""
    return " ".join(tokenize_terms(text, drop_stopwords=False))


def build_fts_query(text: str) -> str:
    """Build a safe SQLite FTS5 MATCH query using OR semantics over quoted terms."""
    terms = tokenize_terms(text, drop_stopwords=True)
    if not terms:
        terms = tokenize_terms(text, drop_stopwords=False)
    if not terms:
        return ""
    # Deduplicate while preserving order; quote each term to avoid FTS syntax errors.
    unique: list[str] = []
    seen: set[str] = set()
    for t in terms:
        if t not in seen:
            seen.add(t)
            unique.append(f'"{t}"')
    return " OR ".join(unique[:32])
