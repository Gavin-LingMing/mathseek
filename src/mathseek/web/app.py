"""FastAPI application exposing MathSeek search, parsing, web-search fallback, ingestion, and UI."""

from __future__ import annotations

import hashlib
import math
import tempfile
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
from mathseek.ingest.base import load_json_documents
from mathseek.ingest.stackexchange import fetch_stackexchange_api
from mathseek.ingest.zhihu import load_zhihu_path
from mathseek.math.extractor import split_query
from mathseek.math.paths import extract_features, token_weight
from mathseek.models import Document
from mathseek.web_search import (
    WebSearcher,
    build_fallback_links,
    create_web_searcher,
    latex_to_search_terms,
    search_web_and_rerank,
)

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


class IngestFileRequest(BaseModel):
    filename: str
    content: str
    source: str = "zhihu"


class IngestStackExchangeRequest(BaseModel):
    site: str = "math"
    count: int = Field(default=50, ge=1, le=200)
    sort: str = "votes"
    tagged: Optional[str] = None


class ParseRequest(BaseModel):
    latex: str


def create_app(
    db_path: str | Path | None = None,
    embedder: Embedder | None = None,
    web_searcher: WebSearcher | None = None,
) -> FastAPI:
    settings = Settings.from_env(db_path=db_path)
    store = MathSeekStore(settings.db_path)
    active_embedder = embedder if embedder is not None else create_embedder(settings)
    active_web_searcher = web_searcher if web_searcher is not None else create_web_searcher(settings)

    app = FastAPI(
        title="MathSeek",
        version=__version__,
        description="Approach0-inspired math-aware search engine for LaTeX formulas and bilingual text.",
    )
    app.state.store = store
    app.state.settings = settings
    app.state.embedder = active_embedder
    app.state.web_searcher = active_web_searcher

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
            "web_search_provider": active_web_searcher.provider_name if active_web_searcher else None,
        }

    @app.get("/api/stats")
    def stats() -> dict[str, Any]:
        data = store.stats()
        data["active_embedder"] = active_embedder.model_name if active_embedder else None
        data["web_search_provider"] = active_web_searcher.provider_name if active_web_searcher else None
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
        top_score = hits[0].final_score if hits else 0.0
        low_confidence = (not hits) or (top_score < 0.35)
        return {
            "query": q,
            "parsed": {
                "text": text_part,
                "formulas": formulas,
            },
            "mode": mode,
            "source": source or "all",
            "embedder": active_embedder.model_name if active_embedder else None,
            "web_search_provider": active_web_searcher.provider_name if active_web_searcher else None,
            "low_confidence": low_confidence,
            "fallback_links": build_fallback_links(q, source),
            "elapsed_ms": round(elapsed_ms, 2),
            "total": len(hits),
            "results": [h.to_dict() for h in hits],
        }

    @app.get("/api/web-search")
    def web_search(
        q: str = Query(..., description="Query to run on the configured external search API"),
        source: Optional[str] = Query(default=None, description="Optional site scope: zhihu, mse, mathoverflow, all"),
        limit: int = Query(default=10, ge=1, le=20),
    ) -> dict[str, Any]:
        fallback = build_fallback_links(q, source)
        terms = latex_to_search_terms(q)
        if active_web_searcher is None:
            return {
                "configured": False,
                "provider": None,
                "query_terms": terms,
                "results": [],
                "fallback_links": fallback,
                "error": "No web search provider configured. Set MATHSEEK_WEB_SEARCH_PROVIDER (searxng/serper/tavily/google_cse/bing).",
            }
        t0 = time.perf_counter()
        try:
            results = search_web_and_rerank(active_web_searcher, q, source=source, limit=limit)
        except Exception as exc:
            return {
                "configured": True,
                "provider": active_web_searcher.provider_name,
                "query_terms": terms,
                "results": [],
                "fallback_links": fallback,
                "error": str(exc),
            }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "configured": True,
            "provider": active_web_searcher.provider_name,
            "query_terms": terms,
            "elapsed_ms": round(elapsed_ms, 2),
            "total": len(results),
            "results": [r.to_dict() for r in results],
            "fallback_links": fallback,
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

    @app.post("/api/ingest/file")
    def ingest_file(req: IngestFileRequest) -> dict[str, Any]:
        suffix = Path(req.filename).suffix.lower()
        if suffix not in (".html", ".htm", ".md", ".markdown", ".json", ".jsonl"):
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Use .html, .htm, .md, .json, or .jsonl.",
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / f"upload{suffix}"
            tmp_path.write_text(req.content, encoding="utf-8")
            try:
                if req.source.lower() == "zhihu" or suffix in (".html", ".htm", ".md", ".markdown"):
                    docs = load_zhihu_path(tmp_path)
                    if req.source.lower() != "zhihu":
                        for d in docs:
                            d.source = req.source.lower()
                else:
                    docs = load_json_documents(tmp_path, default_source=req.source)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

        doc_count, formula_count = store.add_documents(docs)
        return {
            "indexed_documents": doc_count,
            "indexed_formulas": formula_count,
        }

    @app.post("/api/ingest/se")
    def ingest_stackexchange(req: IngestStackExchangeRequest) -> dict[str, Any]:
        if req.sort not in ("votes", "activity", "creation", "hot"):
            raise HTTPException(status_code=400, detail="Invalid sort parameter")
        pages = math.ceil(req.count / 100)
        page_size = min(100, req.count)
        try:
            docs = fetch_stackexchange_api(
                site=req.site,
                pages=pages,
                page_size=page_size,
                sort=req.sort,
                tagged=req.tagged or None,
                api_key=settings.se_api_key,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Stack Exchange API error: {exc}") from exc
        docs = docs[: req.count]
        doc_count, formula_count = store.add_documents(docs)
        return {
            "indexed_documents": doc_count,
            "indexed_formulas": formula_count,
            "site": req.site,
        }

    return app


def get_default_app() -> FastAPI:
    return create_app()
