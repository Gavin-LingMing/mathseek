"""Generic JSON / JSONL document loader."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mathseek.models import Document


def _coerce_doc(item: dict[str, Any], default_source: str = "custom") -> Document:
    title = str(item.get("title", "")).strip()
    body = str(item.get("body", item.get("content", ""))).strip()
    source = str(item.get("source", default_source)).strip().lower() or default_source
    url = str(item.get("url", "")).strip()
    raw_id = item.get("doc_id") or item.get("id")
    if raw_id:
        doc_id = str(raw_id)
    else:
        digest = hashlib.sha1(f"{source}:{url}:{title}".encode("utf-8")).hexdigest()[:12]
        doc_id = f"{source}-{digest}"

    tags = item.get("tags", [])
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    else:
        tags = [str(t).strip() for t in tags if str(t).strip()]

    formulas = item.get("formulas", [])
    if isinstance(formulas, list):
        formulas = [str(f).strip() for f in formulas if str(f).strip()]
    else:
        formulas = []

    return Document(
        doc_id=doc_id,
        source=source,
        title=title or "(Untitled)",
        body=body,
        url=url,
        tags=tags,
        formulas=formulas,
        score=int(item.get("score", 0) or 0),
        author=str(item.get("author", "")).strip(),
        created_at=str(item.get("created_at", "")).strip(),
        language=str(item.get("language", "auto")).strip() or "auto",
    )


def load_json_documents(path: str | Path, default_source: str = "custom") -> list[Document]:
    """Load documents from a JSON array or newline-delimited JSONL file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if file_path.suffix.lower() == ".jsonl" or (not text.startswith("[") and "\n" in text):
        docs: list[Document] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            docs.append(_coerce_doc(json.loads(line), default_source=default_source))
        return docs
    data = json.loads(text)
    if isinstance(data, dict):
        items = data.get("items") or data.get("documents") or [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Unsupported JSON root type in {file_path}")
    return [_coerce_doc(item, default_source=default_source) for item in items]
