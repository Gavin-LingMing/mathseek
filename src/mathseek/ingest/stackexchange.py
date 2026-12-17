"""Stack Exchange importer for Math Stack Exchange (MSE) and MathOverflow.

Supports two official, compliant sources:
1. Stack Exchange API v2.3 (`https://api.stackexchange.com/2.3/questions`)
2. Streaming `Posts.xml` parser for official Internet Archive data dumps
   (`https://archive.org/details/stackexchange`).
"""

from __future__ import annotations

import gzip
import html
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from mathseek.math.extractor import extract_formulas, strip_html_tags
from mathseek.models import Document

_SITE_ALIASES = {
    "mse": "math",
    "math": "math",
    "math.stackexchange.com": "math",
    "mo": "mathoverflow",
    "mathoverflow": "mathoverflow",
    "mathoverflow.net": "mathoverflow",
}

_SOURCE_LABELS = {
    "math": "mse",
    "mathoverflow": "mathoverflow",
}

_BASE_URLS = {
    "math": "https://math.stackexchange.com/questions",
    "mathoverflow": "https://mathoverflow.net/questions",
}

_TAG_RE = re.compile(r"<([^>]+)>")


def normalize_site(site: str) -> str:
    return _SITE_ALIASES.get(site.strip().lower(), site.strip().lower())


def fetch_stackexchange_api(
    site: str = "math",
    pages: int = 1,
    page_size: int = 50,
    sort: str = "votes",
    tagged: str | None = None,
    api_key: str = "",
    timeout: float = 20.0,
) -> list[Document]:
    """Fetch questions (with body) from the official Stack Exchange API v2.3."""
    api_site = normalize_site(site)
    source_label = _SOURCE_LABELS.get(api_site, api_site)
    docs: list[Document] = []

    for page in range(1, max(1, pages) + 1):
        params: dict[str, str | int] = {
            "page": page,
            "pagesize": min(100, max(1, page_size)),
            "order": "desc",
            "sort": sort,
            "site": api_site,
            "filter": "withbody",
        }
        if tagged:
            params["tagged"] = tagged
        if api_key:
            params["key"] = api_key

        url = "https://api.stackexchange.com/2.3/questions?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(
            url,
            headers={
                "Accept-Encoding": "gzip",
                "User-Agent": "mathseek/0.1.0 (+https://github.com/Gavin-LingMing/mathseek)",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                raw = gzip.decompress(raw)
            payload = json.loads(raw.decode("utf-8"))

        for item in payload.get("items", []):
            qid = item.get("question_id")
            if qid is None:
                continue
            title = html.unescape(item.get("title", "")).strip()
            body = strip_html_tags(item.get("body", ""))
            link = item.get("link") or f"{_BASE_URLS.get(api_site, f'https://{api_site}.stackexchange.com/questions')}/{qid}"
            tags = [str(t) for t in item.get("tags", [])]
            created_ts = item.get("creation_date")
            created_at = (
                datetime.fromtimestamp(created_ts, tz=timezone.utc).strftime("%Y-%m-%d")
                if created_ts
                else ""
            )
            owner = item.get("owner") or {}
            author = html.unescape(str(owner.get("display_name", ""))).strip()
            docs.append(
                Document(
                    doc_id=f"{source_label}-{qid}",
                    source=source_label,
                    title=title,
                    body=body,
                    url=link,
                    tags=tags,
                    formulas=extract_formulas(f"{title}\n{body}"),
                    score=int(item.get("score", 0) or 0),
                    author=author,
                    created_at=created_at,
                    language="en",
                )
            )

        if not payload.get("has_more"):
            break
        backoff = int(payload.get("backoff", 0) or 0)
        if backoff > 0 and page < pages:
            time.sleep(min(backoff, 30))

    return docs


def iter_stackexchange_xml(
    xml_path: str | Path,
    site: str = "math",
    limit: int | None = None,
    min_score: int = 0,
    include_answers: bool = False,
) -> Iterator[Document]:
    """Stream-parse an official Stack Exchange `Posts.xml` dump without loading it into RAM."""
    api_site = normalize_site(site)
    source_label = _SOURCE_LABELS.get(api_site, api_site)
    base_url = _BASE_URLS.get(api_site, f"https://{api_site}.stackexchange.com/questions")

    yielded = 0
    for _event, elem in ET.iterparse(str(xml_path), events=("end",)):
        if elem.tag != "row":
            continue
        post_type = elem.attrib.get("PostTypeId", "")
        if post_type == "1" or (include_answers and post_type == "2"):
            score = int(elem.attrib.get("Score", "0") or "0")
            if score >= min_score:
                pid = elem.attrib.get("Id", "")
                parent_id = elem.attrib.get("ParentId", "")
                title = html.unescape(elem.attrib.get("Title", "")).strip()
                if not title and post_type == "2":
                    title = f"Answer #{pid} (Question #{parent_id})"
                body = strip_html_tags(elem.attrib.get("Body", ""))
                raw_tags = elem.attrib.get("Tags", "")
                tags = _TAG_RE.findall(raw_tags)
                created_at = elem.attrib.get("CreationDate", "")[:10]
                url = f"{base_url}/{pid}" if post_type == "1" else f"{base_url}/{parent_id}#{pid}"
                yield Document(
                    doc_id=f"{source_label}-{pid}",
                    source=source_label,
                    title=title,
                    body=body,
                    url=url,
                    tags=tags,
                    formulas=extract_formulas(f"{title}\n{body}"),
                    score=score,
                    created_at=created_at,
                    language="en",
                )
                yielded += 1
                if limit is not None and yielded >= limit:
                    elem.clear()
                    break
        elem.clear()
