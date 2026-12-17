"""Compliant local importer for Zhihu math answers and articles.

Note: MathSeek intentionally does NOT bypass Zhihu login walls, CAPTCHAs, or
anti-bot protections. Instead, users can import their own exported or saved
Zhihu content in any of these formats:
- JSON / JSONL (with fields such as `title`, `content`/`body`, `url`, `tags`, `voteup_count`)
- Markdown (`.md`, with optional simple `key: value` YAML frontmatter)
- Saved HTML (`.html` / `.htm`, automatically extracting `<img eeimg="1" alt="...">`
  and `zhihu.com/equation?tex=...` formulas into `$...$` LaTeX)
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

from mathseek.math.extractor import extract_formulas, strip_html_tags
from mathseek.models import Document

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL)
_HTML_CANONICAL_RE = re.compile(
    r"<link\b[^>]*rel=['\"]canonical['\"][^>]*href=['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)


def _doc_id_from(key: str, prefix: str = "zhihu") -> str:
    return f"{prefix}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"


def _parse_json_item(item: dict[str, Any]) -> Document:
    question = item.get("question") if isinstance(item.get("question"), dict) else {}
    title = str(item.get("title") or question.get("title") or "").strip()
    raw_content = str(item.get("content") or item.get("body") or item.get("excerpt") or "").strip()
    body = strip_html_tags(raw_content) if "<" in raw_content else raw_content
    url = str(item.get("url") or "").strip()
    item_id = item.get("doc_id") or item.get("id")
    doc_id = f"zhihu-{item_id}" if item_id else _doc_id_from(f"{url}:{title}:{body[:80]}")

    score = int(item.get("voteup_count", item.get("score", 0)) or 0)
    author_obj = item.get("author")
    if isinstance(author_obj, dict):
        author = str(author_obj.get("name", "")).strip()
    else:
        author = str(author_obj or "").strip()

    tags = item.get("tags") or item.get("topics") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    else:
        tags = [
            str(t.get("name", t) if isinstance(t, dict) else t).strip()
            for t in tags
        ]
        tags = [t for t in tags if t]

    return Document(
        doc_id=doc_id,
        source="zhihu",
        title=title or "(知乎数学笔记)",
        body=body,
        url=url,
        tags=tags,
        formulas=extract_formulas(f"{title}\n{body}"),
        score=score,
        author=author,
        created_at=str(item.get("created_at", "")).strip()[:10],
        language="zh",
    )


def _parse_markdown(file_path: Path) -> Document:
    raw = file_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw
    fm = _FRONTMATTER_RE.match(raw)
    if fm:
        for line in fm.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip("'\"")
        body = raw[fm.end() :]

    title = meta.get("title", "")
    if not title:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break
    title = title or file_path.stem

    tags_raw = meta.get("tags", "").strip("[]")
    tags = [t.strip().strip("'\"") for t in tags_raw.split(",") if t.strip()]
    url = meta.get("url", "")
    doc_id = meta.get("id") or _doc_id_from(f"md:{url}:{file_path.name}:{title}")

    return Document(
        doc_id=doc_id if doc_id.startswith("zhihu-") else f"zhihu-{doc_id}",
        source="zhihu",
        title=title,
        body=body.strip(),
        url=url,
        tags=tags,
        formulas=extract_formulas(f"{title}\n{body}"),
        score=int(meta.get("score", meta.get("voteup_count", "0")) or "0"),
        author=meta.get("author", ""),
        created_at=meta.get("date", meta.get("created_at", ""))[:10],
        language="zh",
    )


def _parse_html(file_path: Path) -> Document:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    title = ""
    h1 = _HTML_H1_RE.search(raw)
    if h1:
        title = strip_html_tags(h1.group(1)).strip()
    if not title:
        tm = _HTML_TITLE_RE.search(raw)
        if tm:
            title = html.unescape(re.sub(r"\s*[-–—]\s*知乎\s*$", "", tm.group(1))).strip()
    title = title or file_path.stem

    url = ""
    cm = _HTML_CANONICAL_RE.search(raw)
    if cm:
        url = cm.group(1).strip()

    body = strip_html_tags(raw)
    return Document(
        doc_id=_doc_id_from(f"html:{url}:{file_path.name}:{title}"),
        source="zhihu",
        title=title,
        body=body,
        url=url,
        tags=["zhihu"],
        formulas=extract_formulas(f"{title}\n{body}"),
        language="zh",
    )


def load_zhihu_path(path: str | Path) -> list[Document]:
    """Load Zhihu documents from a single file or recursively from a directory."""
    target = Path(path)
    files = [target] if target.is_file() else sorted(target.rglob("*"))
    docs: list[Document] = []

    for fp in files:
        if not fp.is_file():
            continue
        suffix = fp.suffix.lower()
        if suffix == ".json":
            data = json.loads(fp.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else (data.get("data") or data.get("items") or [data])
            docs.extend(_parse_json_item(item) for item in items if isinstance(item, dict))
        elif suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    docs.append(_parse_json_item(json.loads(line)))
        elif suffix in (".md", ".markdown"):
            docs.append(_parse_markdown(fp))
        elif suffix in (".html", ".htm"):
            docs.append(_parse_html(fp))

    return docs
