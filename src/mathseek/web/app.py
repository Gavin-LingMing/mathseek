"""FastAPI application exposing MathSeek search, parsing, ingestion, and UI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mathseek import __version__
from mathseek.config import Settings
from mathseek.index.embeddings import Embedder, create_embedder
from mathseek.index.store import MathSeekStore
from mathseek.math.extractor import split_query
from mathseek.math.paths import extract_features, token_weight
from mathseek.models import Document

STATIC_DIR = Path(__file__).parent / "static"


class IngestDocumentRequest(BaseModel):
    doc_id: Optional[str] = None
    source: str = "custom"
    title: str
    body: str
    url: str = ""
    tags: List[str] = Field(default_factory=list)
    formulas: List[str] = Field(default_factory=list)
    score: int = 0
    author: str = ""
    created_at: str = ""
    language: str = "auto"


class ParseRequest(BaseModel):
    latex: str


def create_app(
    db_path: str | Path | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = Settings.from_env(db_path=db_path)
    store = MathSeekStore(settings.db_path)
    active_embedder = embedder if embedder is not None else create_embedder(settings)

    app = FastAPI(
        title="MathSeek",
        version=__version__,
        description="Approach0-inspired math-aware search engine for LaTeX formulas and bilingual text.",
    )
    app.state.store = store
    app.state.settings = settings
    app.state.embedder = active_embedder

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "db_path": str(store.db_path),
            "embedder": active_embedder.model_name if active_embedder else None,
        }

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        data = store.stats()
        data["active_embedder"] = active_embedder.model_name if active_embedder else None
        return data

    @app.get("/api/search")
    def search(
        q: str = Query(default="", description="Mixed text and $LaTeX$ query, or bare LaTeX"),
        formula: Optional[List[str]] = Query(default=None, description="Additional explicit LaTeX formula(s)"),
        mode: str = Query(default="hybrid", pattern="^(hybrid|formula|text|dense)$"),
        source: Optional[str] = Query(default=None, description="Filter by source: mse, mathoverflow, zhihu, etc."),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        text_part, formulas = split_query(q, formula)
        hits = store.search(
            query=q,
            explicit_formulas=formula,
            mode=mode,
            source=source,
            limit=limit,
            embedder=active_embedder,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": q,
            "parsed": {
                "text": text_part,
                "formulas": formulas,
            },
            "mode": mode,
            "source": source or "all",
            "embedder": active_embedder.model_name if active_embedder else None,
            "elapsed_ms": round(elapsed_ms, 2),
            "total": len(hits),
            "results": [h.to_dict() for h in hits],
        }

    @app.post("/api/parse")
    def parse_formula(req: ParseRequest) -> dict[str, Any]:
        latex = req.latex.strip()
        if not latex:
            raise HTTPException(status_code=400, detail="latex must not be empty")
        feat = extract_features(latex)
        sorted_tokens = sorted(
            feat.tokens.items(),
            key=lambda kv: (token_weight(kv[0]), kv[1]),
            reverse=True,
        )
        return {
            "latex": latex,
            "node_count": feat.node_count,
            "exact_hash": feat.exact_hash,
            "alpha_hash": feat.alpha_hash,
            "token_count": len(feat.tokens),
            "tree": feat.tree.to_dict(),
            "normalized_tree": feat.normalized.to_dict(),
            "tree_pretty": feat.tree.pretty(),
            "normalized_pretty": feat.normalized.pretty(),
            "top_tokens": [
                {"token": tok, "tf": tf, "weight": round(token_weight(tok), 3)}
                for tok, tf in sorted_tokens[:30]
            ],
        }

    @app.post("/api/ingest")
    def ingest_documents(items: List[IngestDocumentRequest]) -> dict[str, Any]:
        import hashlib

        docs: list[Document] = []
        for item in items:
            doc_id = item.doc_id or (
                f"{item.source.lower()}-"
                + hashlib.sha1(f"{item.source}:{item.url}:{item.title}".encode("utf-8")).hexdigest()[:12]
            )
            docs.append(
                Document(
                    doc_id=doc_id,
                    source=item.source,
                    title=item.title,
                    body=item.body,
                    url=item.url,
                    tags=item.tags,
                    formulas=item.formulas,
                    score=item.score,
                    author=item.author,
                    created_at=item.created_at,
                    language=item.language,
                )
            )
        doc_count, formula_count = store.add_documents(docs)
        return {
            "indexed_documents": doc_count,
            "indexed_formulas": formula_count,
        }

    return app


def get_default_app() -> FastAPI:
    return create_app()
