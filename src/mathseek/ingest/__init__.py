"""Data ingestion adapters for Stack Exchange, Zhihu local exports, and JSON/JSONL."""

from __future__ import annotations

from mathseek.ingest.base import load_json_documents
from mathseek.ingest.stackexchange import fetch_stackexchange_api, iter_stackexchange_xml
from mathseek.ingest.zhihu import load_zhihu_path

__all__ = [
    "fetch_stackexchange_api",
    "iter_stackexchange_xml",
    "load_json_documents",
    "load_zhihu_path",
]
