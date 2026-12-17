"""SQLite-backed index store implementing Approach0-style OPT path search + FTS5 + dense RRF."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from mathseek.index.embeddings import (
    Embedder,
    cosine_similarity_packed,
    normalize_vector,
    pack_vector,
)
from mathseek.index.tokenizer import build_fts_query, tokenize_for_fts
from mathseek.math.extractor import clean_latex, detect_language, extract_formulas, split_query
from mathseek.math.paths import FormulaFeatures, extract_features, score_formula_pair, token_weight
from mathseek.models import Document, FormulaMatch, SearchHit

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    formulas_json TEXT NOT NULL DEFAULT '[]',
    score INTEGER NOT NULL DEFAULT 0,
    author TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'en'
);

CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    doc_id UNINDEXED,
    title_tok,
    body_tok,
    tags_tok,
    tokenize='unicode61 remove_diacritics 1'
);

CREATE TABLE IF NOT EXISTS formulas (
    formula_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    latex TEXT NOT NULL,
    exact_hash TEXT NOT NULL,
    alpha_hash TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    tokens_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_formulas_doc ON formulas(doc_id);
CREATE INDEX IF NOT EXISTS idx_formulas_exact ON formulas(exact_hash);
CREATE INDEX IF NOT EXISTS idx_formulas_alpha ON formulas(alpha_hash);

CREATE TABLE IF NOT EXISTS formula_paths (
    token TEXT NOT NULL,
    formula_id INTEGER NOT NULL REFERENCES formulas(formula_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL,
    tf INTEGER NOT NULL,
    PRIMARY KEY (token, formula_id)
);

CREATE INDEX IF NOT EXISTS idx_formula_paths_token ON formula_paths(token);
CREATE INDEX IF NOT EXISTS idx_formula_paths_doc ON formula_paths(doc_id);

CREATE TABLE IF NOT EXISTS doc_embeddings (
    doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL
);
"""


def _make_snippet(body: str, max_len: int = 240) -> str:
    compact = " ".join(body.split())
    if len(compact) <= max_len:
        return compact
    cut = compact[:max_len]
    # Avoid cutting inside an inline `$...$` formula when possible.
    if cut.count("$") % 2 == 1:
        next_dollar = compact.find("$", max_len)
        if next_dollar != -1 and next_dollar - max_len <= 60:
            cut = compact[: next_dollar + 1]
    return cut.rstrip() + "…"


class MathSeekStore:
    """Thread-safe (per-call connection) SQLite index & hybrid search engine."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def add_document(self, doc: Document) -> int:
        """Insert or replace a single document. Returns number of indexed formulas."""
        return self.add_documents([doc])[1]

    def add_documents(self, docs: Iterable[Document], batch_size: int = 100) -> tuple[int, int]:
        """Insert or replace multiple documents. Returns `(doc_count, formula_count)`."""
        total_docs = 0
        total_formulas = 0
        with self._connect() as conn:
            for doc in docs:
                formulas = list(doc.formulas) if doc.formulas else extract_formulas(f"{doc.title}\n{doc.body}")
                cleaned_formulas: list[str] = []
                seen_f: set[str] = set()
                for f in formulas:
                    cf = clean_latex(f)
                    if cf and cf not in seen_f:
                        seen_f.add(cf)
                        cleaned_formulas.append(cf)

                lang = doc.language
                if not lang or lang == "auto":
                    lang = detect_language(f"{doc.title} {doc.body}")

                # Remove existing entries before re-inserting
                conn.execute("DELETE FROM documents_fts WHERE doc_id = ?", (doc.doc_id,))
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))

                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, source, title, body, url, tags_json, formulas_json,
                        score, author, created_at, language
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id,
                        doc.source.lower(),
                        doc.title,
                        doc.body,
                        doc.url,
                        json.dumps(doc.tags, ensure_ascii=False),
                        json.dumps(cleaned_formulas, ensure_ascii=False),
                        int(doc.score),
                        doc.author,
                        doc.created_at,
                        lang,
                    ),
                )

                conn.execute(
                    "INSERT INTO documents_fts (doc_id, title_tok, body_tok, tags_tok) VALUES (?, ?, ?, ?)",
                    (
                        doc.doc_id,
                        tokenize_for_fts(doc.title),
                        tokenize_for_fts(doc.body),
                        tokenize_for_fts(" ".join(doc.tags)),
                    ),
                )

                for latex in cleaned_formulas:
                    feat = extract_features(latex)
                    cur = conn.execute(
                        """
                        INSERT INTO formulas (doc_id, latex, exact_hash, alpha_hash, node_count, tokens_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc.doc_id,
                            latex,
                            feat.exact_hash,
                            feat.alpha_hash,
                            feat.node_count,
                            json.dumps(feat.tokens),
                        ),
                    )
                    formula_id = cur.lastrowid
                    if feat.tokens:
                        conn.executemany(
                            "INSERT INTO formula_paths (token, formula_id, doc_id, tf) VALUES (?, ?, ?, ?)",
                            [(tok, formula_id, doc.doc_id, tf) for tok, tf in feat.tokens.items()],
                        )
                    total_formulas += 1

                total_docs += 1
                if total_docs % batch_size == 0:
                    conn.commit()
            conn.commit()
        return total_docs, total_formulas

    def build_embeddings(
        self,
        embedder: Embedder,
        batch_size: int = 32,
        rebuild: bool = False,
    ) -> int:
        """Compute and store dense embeddings for documents missing one (or all if `rebuild=True`)."""
        with self._connect() as conn:
            if rebuild:
                rows = conn.execute("SELECT doc_id, title, body, tags_json FROM documents").fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT d.doc_id, d.title, d.body, d.tags_json
                    FROM documents d
                    LEFT JOIN doc_embeddings e ON d.doc_id = e.doc_id
                    WHERE e.doc_id IS NULL OR e.model != ?
                    """,
                    (embedder.model_name,),
                ).fetchall()

            embedded = 0
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                texts = []
                for r in chunk:
                    tags = " ".join(json.loads(r["tags_json"]))
                    texts.append(f"{r['title']}\n{tags}\n{r['body'][:1500]}")
                vectors = embedder.embed(texts)
                for r, vec in zip(chunk, vectors):
                    blob = pack_vector(vec)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO doc_embeddings (doc_id, model, dim, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        (r["doc_id"], embedder.model_name, len(vec), blob),
                    )
                    embedded += 1
                conn.commit()
        return embedded

    def stats(self) -> dict[str, object]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            formula_count = conn.execute("SELECT COUNT(*) FROM formulas").fetchone()[0]
            path_count = conn.execute("SELECT COUNT(*) FROM formula_paths").fetchone()[0]
            embed_count = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
            source_rows = conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM documents GROUP BY source ORDER BY cnt DESC"
            ).fetchall()
            embed_models = [
                r[0] for r in conn.execute("SELECT DISTINCT model FROM doc_embeddings").fetchall()
            ]
        return {
            "documents": doc_count,
            "formulas": formula_count,
            "indexed_paths": path_count,
            "embeddings": embed_count,
            "embedding_models": embed_models,
            "sources": {r["source"]: r["cnt"] for r in source_rows},
        }

    def _search_formulas(
        self,
        conn: sqlite3.Connection,
        query_formulas: Sequence[str],
        source: str | None,
        candidate_limit: int = 200,
    ) -> tuple[dict[str, float], dict[str, list[FormulaMatch]]]:
        """Retrieve candidate formulas via inverted path index and rerank structurally."""
        if not query_formulas:
            return {}, {}

        total_formulas = max(1, conn.execute("SELECT COUNT(*) FROM formulas").fetchone()[0])
        per_doc_scores: dict[str, float] = defaultdict(float)
        per_doc_matches: dict[str, list[FormulaMatch]] = defaultdict(list)

        for q_latex in query_formulas:
            q_feat = extract_features(q_latex)
            if not q_feat.tokens:
                continue

            # Select the most informative query tokens to keep SQLite `IN (...)` fast.
            ranked_tokens = sorted(q_feat.tokens.keys(), key=token_weight, reverse=True)[:80]
            placeholders = ",".join("?" for _ in ranked_tokens)

            if source:
                sql = f"""
                    SELECT fp.formula_id, fp.doc_id, fp.token, fp.tf
                    FROM formula_paths fp
                    JOIN documents d ON fp.doc_id = d.doc_id
                    WHERE fp.token IN ({placeholders}) AND d.source = ?
                """
                params: list[object] = [*ranked_tokens, source.lower()]
            else:
                sql = f"""
                    SELECT formula_id, doc_id, token, tf
                    FROM formula_paths
                    WHERE token IN ({placeholders})
                """
                params = list(ranked_tokens)

            postings = conn.execute(sql, params).fetchall()
            if not postings:
                continue

            # Compute document frequency of matched tokens within this posting set
            df_map: dict[str, int] = defaultdict(int)
            for row in postings:
                df_map[row["token"]] += 1

            rough_scores: dict[int, float] = defaultdict(float)
            for row in postings:
                tok = row["token"]
                idf = math.log(1.0 + total_formulas / (1.0 + df_map[tok]))
                rough_scores[row["formula_id"]] += token_weight(tok) * idf * min(q_feat.tokens[tok], row["tf"])

            # Also pull exact/alpha hash hits directly so they're never dropped
            hash_rows = conn.execute(
                "SELECT formula_id FROM formulas WHERE exact_hash = ? OR alpha_hash = ?",
                (q_feat.exact_hash, q_feat.alpha_hash),
            ).fetchall()
            for hr in hash_rows:
                rough_scores[hr["formula_id"]] += 1000.0

            top_fids = [fid for fid, _ in sorted(rough_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_limit]]
            if not top_fids:
                continue

            fid_placeholders = ",".join("?" for _ in top_fids)
            if source:
                f_rows = conn.execute(
                    f"""
                    SELECT f.formula_id, f.doc_id, f.latex, f.exact_hash, f.alpha_hash, f.node_count, f.tokens_json
                    FROM formulas f
                    JOIN documents d ON f.doc_id = d.doc_id
                    WHERE f.formula_id IN ({fid_placeholders}) AND d.source = ?
                    """,
                    [*top_fids, source.lower()],
                ).fetchall()
            else:
                f_rows = conn.execute(
                    f"""
                    SELECT formula_id, doc_id, latex, exact_hash, alpha_hash, node_count, tokens_json
                    FROM formulas
                    WHERE formula_id IN ({fid_placeholders})
                    """,
                    top_fids,
                ).fetchall()

            best_for_doc: dict[str, FormulaMatch] = {}
            for fr in f_rows:
                cand_feat = FormulaFeatures(
                    latex=fr["latex"],
                    tree=q_feat.tree,  # unused by score_formula_pair
                    normalized=q_feat.normalized,
                    exact_hash=fr["exact_hash"],
                    alpha_hash=fr["alpha_hash"],
                    tokens=json.loads(fr["tokens_json"]),
                    node_count=fr["node_count"],
                )
                sim, matched = score_formula_pair(q_feat, cand_feat)
                if sim < 0.08:
                    continue
                doc_id = fr["doc_id"]
                prev = best_for_doc.get(doc_id)
                if prev is None or sim > prev.similarity:
                    best_for_doc[doc_id] = FormulaMatch(
                        latex=fr["latex"],
                        similarity=sim,
                        matched_paths=matched,
                    )

            for doc_id, match in best_for_doc.items():
                per_doc_scores[doc_id] += match.similarity / len(query_formulas)
                per_doc_matches[doc_id].append(match)

        return dict(per_doc_scores), dict(per_doc_matches)

    def _search_text(
        self,
        conn: sqlite3.Connection,
        text_query: str,
        source: str | None,
        limit: int = 100,
    ) -> dict[str, float]:
        fts_q = build_fts_query(text_query)
        if not fts_q:
            return {}
        try:
            if source:
                rows = conn.execute(
                    """
                    SELECT f.doc_id, bm25(documents_fts, 3.0, 1.0, 2.0) AS rank
                    FROM documents_fts f
                    JOIN documents d ON f.doc_id = d.doc_id
                    WHERE documents_fts MATCH ? AND d.source = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, source.lower(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT doc_id, bm25(documents_fts, 3.0, 1.0, 2.0) AS rank
                    FROM documents_fts
                    WHERE documents_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
        except sqlite3.OperationalError:
            return {}

        if not rows:
            return {}
        # SQLite bm25() returns negative scores where more negative = better match.
        raw_scores = {r["doc_id"]: max(0.0, -float(r["rank"])) for r in rows}
        max_s = max(raw_scores.values()) or 1.0
        return {doc_id: s / max_s for doc_id, s in raw_scores.items()}

    def _search_dense(
        self,
        conn: sqlite3.Connection,
        raw_query: str,
        embedder: Embedder | None,
        source: str | None,
        limit: int = 100,
    ) -> dict[str, float]:
        if embedder is None or not raw_query.strip():
            return {}
        if source:
            rows = conn.execute(
                """
                SELECT e.doc_id, e.vector
                FROM doc_embeddings e
                JOIN documents d ON e.doc_id = d.doc_id
                WHERE e.model = ? AND d.source = ?
                """,
                (embedder.model_name, source.lower()),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT doc_id, vector FROM doc_embeddings WHERE model = ?",
                (embedder.model_name,),
            ).fetchall()
        if not rows:
            return {}

        q_vecs = embedder.embed([raw_query])
        if not q_vecs:
            return {}
        q_vec = normalize_vector(q_vecs[0])
        scored: list[tuple[str, float]] = []
        for r in rows:
            sim = cosine_similarity_packed(q_vec, r["vector"])
            if sim > 0.0:
                scored.append((r["doc_id"], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return dict(scored[:limit])

    def _load_documents(self, conn: sqlite3.Connection, doc_ids: Sequence[str]) -> dict[str, Document]:
        if not doc_ids:
            return {}
        placeholders = ",".join("?" for _ in doc_ids)
        rows = conn.execute(
            f"SELECT * FROM documents WHERE doc_id IN ({placeholders})",
            list(doc_ids),
        ).fetchall()
        docs: dict[str, Document] = {}
        for r in rows:
            docs[r["doc_id"]] = Document(
                doc_id=r["doc_id"],
                source=r["source"],
                title=r["title"],
                body=r["body"],
                url=r["url"],
                tags=json.loads(r["tags_json"]),
                formulas=json.loads(r["formulas_json"]),
                score=r["score"],
                author=r["author"],
                created_at=r["created_at"],
                language=r["language"],
            )
        return docs

    def search(
        self,
        query: str = "",
        explicit_formulas: list[str] | None = None,
        mode: str = "hybrid",
        source: str | None = None,
        limit: int = 20,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        """Run formula, text, dense, or RRF-fused hybrid search."""
        text_query, formulas = split_query(query, explicit_formulas)
        mode = mode.lower().strip()
        if source and source.lower() in ("all", ""):
            source = None

        with self._connect() as conn:
            formula_scores: dict[str, float] = {}
            formula_matches: dict[str, list[FormulaMatch]] = {}
            text_scores: dict[str, float] = {}
            dense_scores: dict[str, float] = {}

            if mode in ("hybrid", "formula"):
                f_inputs = list(formulas)
                if mode == "formula" and not f_inputs and text_query:
                    f_inputs = [text_query]
                formula_scores, formula_matches = self._search_formulas(conn, f_inputs, source)

            if mode in ("hybrid", "text") and text_query:
                text_scores = self._search_text(conn, text_query, source)

            if mode in ("hybrid", "dense") and embedder is not None:
                combined_q = " ".join(part for part in [text_query, *formulas] if part)
                dense_scores = self._search_dense(conn, combined_q, embedder, source)

            all_ids = set(formula_scores) | set(text_scores) | set(dense_scores)
            if not all_ids:
                return []

            def _to_ranks(score_map: dict[str, float]) -> dict[str, int]:
                ordered = sorted(score_map.items(), key=lambda x: x[1], reverse=True)
                return {doc_id: idx + 1 for idx, (doc_id, _) in enumerate(ordered)}

            f_ranks = _to_ranks(formula_scores)
            t_ranks = _to_ranks(text_scores)
            d_ranks = _to_ranks(dense_scores)

            # Weight structural formula retrieval highest when the user provided a formula.
            w_formula = 1.6 if formulas else 0.0
            w_text = 1.0 if text_query else 0.0
            w_dense = 0.9 if dense_scores else 0.0
            if mode == "formula":
                w_formula, w_text, w_dense = 1.0, 0.0, 0.0
            elif mode == "text":
                w_formula, w_text, w_dense = 0.0, 1.0, 0.0
            elif mode == "dense":
                w_formula, w_text, w_dense = 0.0, 0.0, 1.0

            active_channels = sum(1 for m in (formula_scores, text_scores, dense_scores) if m)
            fused: dict[str, float] = {}
            for doc_id in all_ids:
                if active_channels == 1:
                    # Preserve intuitive [0, 1] similarity when only one channel fires.
                    fused[doc_id] = (
                        formula_scores.get(doc_id, 0.0)
                        + text_scores.get(doc_id, 0.0)
                        + dense_scores.get(doc_id, 0.0)
                    )
                else:
                    rrf = 0.0
                    if doc_id in f_ranks:
                        rrf += w_formula / (rrf_k + f_ranks[doc_id])
                    if doc_id in t_ranks:
                        rrf += w_text / (rrf_k + t_ranks[doc_id])
                    if doc_id in d_ranks:
                        rrf += w_dense / (rrf_k + d_ranks[doc_id])
                    # Normalize roughly into [0, 1] relative to ideal rank-1 in all active channels
                    denom = (w_formula + w_text + w_dense) / (rrf_k + 1)
                    fused[doc_id] = rrf / denom if denom > 0 else 0.0

            top_ids = [
                doc_id for doc_id, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:limit]
            ]
            docs = self._load_documents(conn, top_ids)

        hits: list[SearchHit] = []
        for doc_id in top_ids:
            doc = docs.get(doc_id)
            if doc is None:
                continue
            hits.append(
                SearchHit(
                    doc=doc,
                    final_score=fused[doc_id],
                    formula_score=formula_scores.get(doc_id, 0.0),
                    text_score=text_scores.get(doc_id, 0.0),
                    dense_score=dense_scores.get(doc_id, 0.0),
                    snippet=_make_snippet(doc.body),
                    matched_formulas=sorted(
                        formula_matches.get(doc_id, []),
                        key=lambda m: m.similarity,
                        reverse=True,
                    ),
                )
            )
        return hits
