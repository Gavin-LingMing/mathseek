"""Command-line interface for MathSeek."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mathseek import __version__
from mathseek.config import Settings
from mathseek.index.embeddings import create_embedder
from mathseek.index.store import MathSeekStore
from mathseek.ingest.base import load_json_documents
from mathseek.ingest.stackexchange import fetch_stackexchange_api, iter_stackexchange_xml
from mathseek.ingest.zhihu import load_zhihu_path
from mathseek.math.paths import extract_features, token_weight


def _default_sample_path() -> Path:
    # Works both from source checkout (`<repo>/data/sample_corpus.json`) and cwd.
    candidates = [
        Path.cwd() / "data" / "sample_corpus.json",
        Path(__file__).resolve().parents[2] / "data" / "sample_corpus.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def cmd_init(args: argparse.Namespace) -> int:
    store = MathSeekStore(args.db)
    sample_path = Path(args.sample) if args.sample else _default_sample_path()
    if args.with_sample:
        if not sample_path.exists():
            print(f"Sample corpus not found: {sample_path}", file=sys.stderr)
            return 1
        docs = load_json_documents(sample_path)
        n_docs, n_formulas = store.add_documents(docs)
        print(f"Initialized {args.db} with {n_docs} sample documents and {n_formulas} formulas.")
    else:
        print(f"Initialized empty index at {args.db}.")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    store = MathSeekStore(args.db)
    print(json.dumps(store.stats(), ensure_ascii=False, indent=2))
    return 0


def cmd_parse(args: argparse.Namespace) -> int:
    feat = extract_features(args.latex)
    print("=== Raw Operator Tree ===")
    print(feat.tree.pretty())
    print("\n=== Normalized Operator Tree ===")
    print(feat.normalized.pretty())
    print(f"\nNodes: {feat.node_count} | Tokens: {len(feat.tokens)} | ExactHash: {feat.exact_hash} | AlphaHash: {feat.alpha_hash}")
    print("\n=== Top Path / Subtree Tokens ===")
    top = sorted(feat.tokens.items(), key=lambda kv: token_weight(kv[0]), reverse=True)[:15]
    for tok, tf in top:
        print(f"  [{token_weight(tok):.2f}] (tf={tf}) {tok}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    settings = Settings.from_env(db_path=args.db)
    store = MathSeekStore(settings.db_path)
    embedder = create_embedder(settings, provider_override=args.embed_provider)
    hits = store.search(
        query=args.query,
        explicit_formulas=args.formula,
        mode=args.mode,
        source=args.source,
        limit=args.limit,
        embedder=embedder,
    )
    if args.json:
        print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No matching results.")
        return 0
    for i, hit in enumerate(hits, 1):
        print(
            f"{i}. [{hit.doc.source.upper()}] {hit.doc.title}\n"
            f"   score={hit.final_score:.4f} (formula={hit.formula_score:.3f}, text={hit.text_score:.3f}, dense={hit.dense_score:.3f})"
        )
        if hit.matched_formulas:
            top_m = hit.matched_formulas[0]
            print(f"   matched: ${top_m.latex}$ (sim={top_m.similarity:.3f})")
        if hit.doc.url:
            print(f"   url: {hit.doc.url}")
        print(f"   {hit.snippet[:160]}\n")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.from_env(db_path=args.db)
    store = MathSeekStore(settings.db_path)

    if args.kind == "se-api":
        docs = fetch_stackexchange_api(
            site=args.site,
            pages=args.pages,
            page_size=args.page_size,
            sort=args.sort,
            tagged=args.tagged,
            api_key=args.api_key or settings.se_api_key,
        )
        n_docs, n_formulas = store.add_documents(docs)
        print(f"Fetched & indexed {n_docs} posts ({n_formulas} formulas) from Stack Exchange API ({args.site}).")
        return 0

    if args.kind == "se-xml":
        it = iter_stackexchange_xml(
            xml_path=args.path,
            site=args.site,
            limit=args.limit,
            min_score=args.min_score,
            include_answers=args.include_answers,
        )
        n_docs, n_formulas = store.add_documents(it)
        print(f"Indexed {n_docs} posts ({n_formulas} formulas) from {args.path}.")
        return 0

    if args.kind == "zhihu":
        docs = load_zhihu_path(args.path)
        n_docs, n_formulas = store.add_documents(docs)
        print(f"Indexed {n_docs} Zhihu documents ({n_formulas} formulas) from {args.path}.")
        return 0

    if args.kind == "json":
        docs = load_json_documents(args.path, default_source=args.source)
        n_docs, n_formulas = store.add_documents(docs)
        print(f"Indexed {n_docs} JSON documents ({n_formulas} formulas) from {args.path}.")
        return 0

    print(f"Unknown ingest kind: {args.kind}", file=sys.stderr)
    return 1


def cmd_embed(args: argparse.Namespace) -> int:
    settings = Settings.from_env(db_path=args.db)
    embedder = create_embedder(settings, provider_override=args.provider)
    if embedder is None:
        print(
            "No embedder configured. Pass --provider openai|sentence-transformers|hashing "
            "or set MATHSEEK_EMBED_PROVIDER in your environment.",
            file=sys.stderr,
        )
        return 1
    store = MathSeekStore(settings.db_path)
    count = store.build_embeddings(embedder, batch_size=args.batch_size, rebuild=args.rebuild)
    print(f"Embedded {count} documents using model '{embedder.model_name}'.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mathseek.web.app import create_app

    settings = Settings.from_env(db_path=args.db)
    embedder = create_embedder(settings, provider_override=args.embed_provider)
    app = create_app(db_path=args.db, embedder=embedder)
    print(f"MathSeek v{__version__} listening on http://{args.host}:{args.port} (db={args.db})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mathseek",
        description="Approach0-inspired math-aware search engine for LaTeX formulas and bilingual text.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--db", default="mathseek.db", help="Path to SQLite index database (default: mathseek.db)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize the SQLite index (optionally with sample corpus)")
    p_init.add_argument("--with-sample", action="store_true", help="Load the built-in bilingual sample corpus")
    p_init.add_argument("--sample", default=None, help="Custom sample JSON/JSONL path")
    p_init.set_defaults(func=cmd_init)

    p_stats = sub.add_parser("stats", help="Show index statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_parse = sub.add_parser("parse", help="Inspect the Operator Tree and path tokens of a LaTeX formula")
    p_parse.add_argument("latex", help="LaTeX math expression")
    p_parse.set_defaults(func=cmd_parse)

    p_search = sub.add_parser("search", help="Search the index from the command line")
    p_search.add_argument("query", help="Mixed text and $LaTeX$ query, or bare LaTeX")
    p_search.add_argument("-f", "--formula", action="append", default=None, help="Explicit LaTeX formula")
    p_search.add_argument("--mode", choices=["hybrid", "formula", "text", "dense"], default="hybrid")
    p_search.add_argument("--source", default=None, help="Filter by source (mse, mathoverflow, zhihu)")
    p_search.add_argument("-n", "--limit", type=int, default=10)
    p_search.add_argument("--embed-provider", default=None, help="Override MATHSEEK_EMBED_PROVIDER")
    p_search.add_argument("--json", action="store_true", help="Output raw JSON")
    p_search.set_defaults(func=cmd_search)

    p_ingest = sub.add_parser("ingest", help="Import documents from Stack Exchange, Zhihu exports, or JSON")
    ing_sub = p_ingest.add_subparsers(dest="kind", required=True)

    p_se_api = ing_sub.add_parser("se-api", help="Fetch questions from official Stack Exchange API v2.3")
    p_se_api.add_argument("--site", default="math", help="math (MSE), mathoverflow, etc.")
    p_se_api.add_argument("--pages", type=int, default=1)
    p_se_api.add_argument("--page-size", type=int, default=50)
    p_se_api.add_argument("--sort", default="votes", choices=["votes", "activity", "creation", "hot"])
    p_se_api.add_argument("--tagged", default=None, help="Optional semicolon-separated tags")
    p_se_api.add_argument("--api-key", default=None)
    p_se_api.set_defaults(func=cmd_ingest)

    p_se_xml = ing_sub.add_parser("se-xml", help="Stream-import an official Stack Exchange Posts.xml dump")
    p_se_xml.add_argument("path", help="Path to Posts.xml")
    p_se_xml.add_argument("--site", default="math", help="math (MSE), mathoverflow, etc.")
    p_se_xml.add_argument("--limit", type=int, default=None)
    p_se_xml.add_argument("--min-score", type=int, default=0)
    p_se_xml.add_argument("--include-answers", action="store_true")
    p_se_xml.set_defaults(func=cmd_ingest)

    p_zh = ing_sub.add_parser("zhihu", help="Import local exported Zhihu JSON/JSONL/Markdown/HTML files")
    p_zh.add_argument("path", help="File or directory path")
    p_zh.set_defaults(func=cmd_ingest)

    p_json = ing_sub.add_parser("json", help="Import generic JSON or JSONL documents")
    p_json.add_argument("path", help="File path")
    p_json.add_argument("--source", default="custom")
    p_json.set_defaults(func=cmd_ingest)

    p_embed = sub.add_parser("embed", help="Build dense embeddings for indexed documents")
    p_embed.add_argument("--provider", default=None, help="openai | sentence-transformers | hashing")
    p_embed.add_argument("--batch-size", type=int, default=32)
    p_embed.add_argument("--rebuild", action="store_true")
    p_embed.set_defaults(func=cmd_embed)

    p_serve = sub.add_parser("serve", help="Start the FastAPI web server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--embed-provider", default=None)
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
