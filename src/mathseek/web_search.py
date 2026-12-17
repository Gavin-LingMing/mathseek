"""Optional live web search adapters (meta-search) and direct fallback links.

When a formula isn't yet present in the local SQLite index (for example, a recent
Zhihu answer or a rare MSE integral), MathSeek can:
1. Always generate one-click fallback links to Approach0, Google, and Bing
   scoped to `zhihu.com`, `math.stackexchange.com`, and `mathoverflow.net`.
2. Optionally query a user-configured, compliant search API
   (`searxng`, `serper`, `tavily`, `google_cse`, `bing`) and rerank the returned
   results using MathSeek's Operator Tree (OPT) structural formula matcher.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from mathseek.config import Settings
from mathseek.math.extractor import extract_formulas, split_query
from mathseek.math.paths import extract_features, score_formula_pair

_SITE_DOMAINS = {
    "zhihu": "zhihu.com",
    "mse": "math.stackexchange.com",
    "mathoverflow": "mathoverflow.net",
}


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str
    source: str
    formulas: list[str] = field(default_factory=list)
    formula_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source,
            "formulas": self.formulas,
            "formula_score": round(self.formula_score, 4),
        }


@runtime_checkable
class WebSearcher(Protocol):
    provider_name: str

    def search(self, query: str, limit: int = 10) -> list[dict[str, str]]:
        ...


def _infer_source_from_url(url: str) -> str:
    lower = url.lower()
    if "zhihu.com" in lower:
        return "zhihu"
    if "math.stackexchange.com" in lower:
        return "mse"
    if "mathoverflow.net" in lower:
        return "mathoverflow"
    if "arxiv.org" in lower:
        return "arxiv"
    return "web"


def _replace_simple_fracs(s: str) -> str:
    """Replace innermost `\\frac{a}{b}` with `a/b` for readable web-search terms."""
    pattern = re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
    for _ in range(4):
        new_s, count = pattern.subn(r" \1/\2 ", s)
        s = new_s
        if count == 0:
            break
    return s


def latex_to_search_terms(raw_query: str) -> str:
    """Convert LaTeX math into clean, search-engine-friendly keywords."""
    text_part, formulas = split_query(raw_query)
    parts: list[str] = []
    if text_part:
        parts.append(text_part)
    for f in formulas:
        cleaned = f
        cleaned = re.sub(
            r"\\(?:left|right|displaystyle|textstyle|limits|nolimits|mathrm|mathbf|mathit|mathbb|mathcal|text|operatorname)\b",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"\\[,;:! ]", " ", cleaned)
        cleaned = _replace_simple_fracs(cleaned)
        cleaned = re.sub(r"\\(?:frac|dfrac|tfrac)\b", " ", cleaned)
        # Compact single-token exponents/subscripts: `x^{2}` -> `x^2`, `_{0}` -> `_0`
        cleaned = re.sub(r"([_^])\{\s*([a-zA-Z0-9\\]+)\s*\}", r"\1\2", cleaned)
        # Keep readable command names (`\int` -> `int`, `\ln` -> `ln`, `\pi` -> `pi`)
        cleaned = re.sub(r"\\([a-zA-Z]+)", r" \1 ", cleaned)
        # Replace braces and standalone `_` / `^`
        cleaned = cleaned.replace("{", " ").replace("}", " ")
        cleaned = re.sub(r"([_^])\s+", " ", cleaned)
        cleaned = re.sub(r"\s*([_^])\s*", r"\1", cleaned)
        # Remove leading `-` before a token (Google interprets `-pi` as "exclude pi")
        cleaned = re.sub(r"(^|[\s_(])-\s*([a-zA-Z0-9])", r"\1\2", cleaned)
        cleaned = re.sub(r"\b(sin|cos|tan|arctan|arcsin|arccos|ln|log|exp|sqrt)\s+\(", r"\1(", cleaned)
        cleaned = re.sub(r"\b(d)\s+([xyztuv])\b", r"\1\2", cleaned)
        cleaned = re.sub(r"\s*/\s*", "/", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts).strip() or raw_query.strip()


def _site_filter_clause(source: str | None) -> str:
    if not source or source.lower() in ("all", ""):
        return "(site:zhihu.com OR site:math.stackexchange.com OR site:mathoverflow.net)"
    domain = _SITE_DOMAINS.get(source.lower())
    if domain:
        return f"site:{domain}"
    return ""


def build_fallback_links(raw_query: str, source: str | None = None) -> list[dict[str, str]]:
    """Build direct external search URLs (no API key required)."""
    q = raw_query.strip()
    if not q:
        return []
    text_part, formulas = split_query(q)
    terms = latex_to_search_terms(q)
    # Approach0 accepts `$...$` or bare text
    a0_parts = [f"${f}$" for f in formulas]
    if text_part:
        a0_parts.append(text_part)
    a0_q = " ".join(a0_parts) or q

    links = [
        {
            "label": "Approach0",
            "source": "approach0",
            "url": "https://approach0.xyz/search/?q=" + urllib.parse.quote(a0_q),
        },
        {
            "label": "Google · 知乎",
            "source": "zhihu",
            "url": "https://www.google.com/search?q=" + urllib.parse.quote(f"site:zhihu.com {terms}"),
        },
        {
            "label": "Bing · 知乎",
            "source": "zhihu",
            "url": "https://www.bing.com/search?q=" + urllib.parse.quote(f"site:zhihu.com {terms}"),
        },
        {
            "label": "Google · MSE",
            "source": "mse",
            "url": "https://www.google.com/search?q=" + urllib.parse.quote(f"site:math.stackexchange.com {terms}"),
        },
        {
            "label": "Google · MathOverflow",
            "source": "mathoverflow",
            "url": "https://www.google.com/search?q=" + urllib.parse.quote(f"site:mathoverflow.net {terms}"),
        },
    ]
    if source and source.lower() in _SITE_DOMAINS:
        src = source.lower()
        # Move matching source links to the front while keeping Approach0 handy.
        links.sort(key=lambda item: 0 if item["source"] == src else (1 if item["source"] == "approach0" else 2))
    return links


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> Any:
    req_headers = {"User-Agent": "mathseek/0.1.0 (+https://github.com/Gavin-LingMing/mathseek)"}
    if headers:
        req_headers.update(headers)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Web search API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Web search API connection error: {exc.reason}") from exc


class SearXNGSearcher:
    provider_name = "searxng"

    def __init__(self, base_url: str) -> None:
        if not base_url:
            raise ValueError("MATHSEEK_WEB_SEARCH_URL is required for SearXNG")
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, limit: int = 10) -> list[dict[str, str]]:
        params = urllib.parse.urlencode({"q": query, "format": "json"})
        data = _http_json(f"{self.base_url}/search?{params}")
        out: list[dict[str, str]] = []
        for item in data.get("results", [])[:limit]:
            out.append({
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "snippet": str(item.get("content", "")).strip(),
            })
        return out


class SerperSearcher:
    provider_name = "serper"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("MATHSEEK_WEB_SEARCH_API_KEY is required for Serper")
        self.api_key = api_key

    def search(self, query: str, limit: int = 10, lang: str | None = None) -> list[dict[str, str]]:
        payload: dict[str, Any] = {"q": query, "num": min(20, max(1, limit))}
        if lang:
            payload["hl"] = lang
        data = _http_json(
            "https://google.serper.dev/search",
            method="POST",
            headers={"X-API-KEY": self.api_key},
            body=payload,
        )
        out: list[dict[str, str]] = []
        for item in data.get("organic", [])[:limit]:
            out.append({
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("link", "")).strip(),
                "snippet": str(item.get("snippet", "")).strip(),
            })
        return out


class TavilySearcher:
    provider_name = "tavily"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("MATHSEEK_WEB_SEARCH_API_KEY is required for Tavily")
        self.api_key = api_key

    def search(self, query: str, limit: int = 10) -> list[dict[str, str]]:
        data = _http_json(
            "https://api.tavily.com/search",
            method="POST",
            body={
                "api_key": self.api_key,
                "query": query,
                "max_results": min(20, max(1, limit)),
                "search_depth": "basic",
            },
        )
        out: list[dict[str, str]] = []
        for item in data.get("results", [])[:limit]:
            out.append({
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "snippet": str(item.get("content", "")).strip(),
            })
        return out


class GoogleCSESearcher:
    provider_name = "google_cse"

    def __init__(self, api_key: str, cx: str) -> None:
        if not api_key or not cx:
            raise ValueError("MATHSEEK_WEB_SEARCH_API_KEY and MATHSEEK_WEB_SEARCH_CX are required for google_cse")
        self.api_key = api_key
        self.cx = cx

    def search(self, query: str, limit: int = 10) -> list[dict[str, str]]:
        params = urllib.parse.urlencode({
            "key": self.api_key,
            "cx": self.cx,
            "q": query,
            "num": min(10, max(1, limit)),
        })
        data = _http_json(f"https://www.googleapis.com/customsearch/v1?{params}")
        out: list[dict[str, str]] = []
        for item in data.get("items", [])[:limit]:
            out.append({
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("link", "")).strip(),
                "snippet": str(item.get("snippet", "")).strip(),
            })
        return out


class BingSearcher:
    provider_name = "bing"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("MATHSEEK_WEB_SEARCH_API_KEY is required for Bing")
        self.api_key = api_key

    def search(self, query: str, limit: int = 10) -> list[dict[str, str]]:
        params = urllib.parse.urlencode({"q": query, "count": min(20, max(1, limit))})
        data = _http_json(
            f"https://api.bing.microsoft.com/v7.0/search?{params}",
            headers={"Ocp-Apim-Subscription-Key": self.api_key},
        )
        items = (data.get("webPages") or {}).get("value", [])
        out: list[dict[str, str]] = []
        for item in items[:limit]:
            out.append({
                "title": str(item.get("name", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "snippet": str(item.get("snippet", "")).strip(),
            })
        return out


def create_web_searcher(settings: Settings) -> WebSearcher | None:
    provider = (settings.web_search_provider or "none").strip().lower()
    if provider in ("", "none", "off", "disabled"):
        return None
    if provider == "searxng":
        return SearXNGSearcher(settings.web_search_url)
    if provider == "serper":
        return SerperSearcher(settings.web_search_api_key)
    if provider == "tavily":
        return TavilySearcher(settings.web_search_api_key)
    if provider in ("google_cse", "google", "cse"):
        return GoogleCSESearcher(settings.web_search_api_key, settings.web_search_cx)
    if provider == "bing":
        return BingSearcher(settings.web_search_api_key)
    raise ValueError(f"Unknown web search provider: {provider!r}")


def search_web_and_rerank(
    searcher: WebSearcher,
    raw_query: str,
    source: str | None = None,
    limit: int = 10,
) -> list[WebSearchResult]:
    """Query the external search API and rerank hits using OPT formula similarity."""
    terms = latex_to_search_terms(raw_query)
    clause = _site_filter_clause(source)
    scoped_query = f"{clause} {terms}".strip() if clause else terms
    if isinstance(searcher, SerperSearcher) and (
        (source and source.lower() == "zhihu") or re.search(r"[\u4e00-\u9fff]", raw_query)
    ):
        raw_hits = searcher.search(scoped_query, limit=limit, lang="zh-cn")
    else:
        raw_hits = searcher.search(scoped_query, limit=limit)

    _, q_formulas = split_query(raw_query)
    q_feats = [extract_features(f) for f in q_formulas]

    results: list[WebSearchResult] = []
    for item in raw_hits:
        title = item.get("title", "")
        url = item.get("url", "")
        snippet = item.get("snippet", "")
        found_formulas = extract_formulas(f"{title}\n{snippet}")
        best_sim = 0.0
        if q_feats and found_formulas:
            for cf_str in found_formulas:
                cf = extract_features(cf_str)
                for qf in q_feats:
                    sim, _ = score_formula_pair(qf, cf)
                    if sim > best_sim:
                        best_sim = sim
        results.append(
            WebSearchResult(
                title=title or url,
                url=url,
                snippet=snippet,
                source=_infer_source_from_url(url),
                formulas=found_formulas,
                formula_score=best_sim,
            )
        )

    # Preserve original engine rank as tiebreaker when no inline formulas appear in snippets.
    if q_feats:
        indexed = list(enumerate(results))
        indexed.sort(key=lambda pair: (round(pair[1].formula_score, 4), -pair[0]), reverse=True)
        results = [r for _, r in indexed]
    return results
