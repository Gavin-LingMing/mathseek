from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from mathseek.web.app import create_app
from mathseek.web_search import (
    SearXNGSearcher,
    build_fallback_links,
    latex_to_search_terms,
    search_web_and_rerank,
)


def test_latex_to_search_terms_and_fallback_links() -> None:
    q = r"\int_{0}^{1}\ln(x)\frac{\ln(1+x)}{1+x^{2}}\,dx"
    terms = latex_to_search_terms(q)
    assert "int" in terms
    assert "ln" in terms
    assert "1+x" in terms

    links = build_fallback_links(q, source="zhihu")
    assert len(links) >= 5
    # Zhihu links prioritized when source="zhihu"
    assert links[0]["source"] == "zhihu"
    assert any("approach0.xyz" in l["url"] for l in links)
    assert any("zhihu.com" in l["url"] for l in links)


def test_searxng_search_and_opt_rerank() -> None:
    fake_payload = json.dumps({
        "results": [
            {
                "title": "Unrelated result",
                "url": "https://www.zhihu.com/question/1",
                "content": "Some matrix $A^2 = I$.",
            },
            {
                "title": "Exact integral on Zhihu",
                "url": "https://www.zhihu.com/question/1933152846737552800",
                "content": r"Evaluate $\int_0^1 \frac{\ln x \ln(1+x)}{1+x^2} dx$.",
            },
        ]
    }).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    searcher = SearXNGSearcher("http://searx.local")
    with patch("urllib.request.urlopen", return_value=_FakeResp(fake_payload)):
        results = search_web_and_rerank(
            searcher,
            r"\int_{0}^{1}\ln(x)\frac{\ln(1+x)}{1+x^{2}}\,dx",
            source="zhihu",
        )
    assert len(results) == 2
    # OPT reranking should lift the exact integral above the unrelated result
    assert results[0].url == "https://www.zhihu.com/question/1933152846737552800"
    assert results[0].formula_score >= 0.95
    assert results[0].source == "zhihu"


def test_web_search_and_file_ingest_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MATHSEEK_WEB_SEARCH_PROVIDER", "none")
    app = create_app(db_path=tmp_path / "ws.db")
    client = TestClient(app)

    # Unconfigured web search still returns fallback links cleanly
    res = client.get("/api/web-search", params={"q": r"\sum_{n=1}^\infty \frac{1}{n^2}"})
    assert res.status_code == 200
    data = res.json()
    assert data["configured"] is False
    assert len(data["fallback_links"]) >= 4

    # Search returns low_confidence=True on empty index
    sres = client.get("/api/search", params={"q": r"\int_0^1 x^2 dx"})
    assert sres.status_code == 200
    sdata = sres.json()
    assert sdata["low_confidence"] is True
    assert sdata["fallback_links"]

    # File upload endpoint handles Zhihu HTML with eeimg formulas
    html_content = (
        '<html><head><title>对数积分 - 知乎</title></head><body>'
        '<h1>对数积分</h1>'
        '<p><img eeimg="1" alt="\\int_{0}^{1}\\ln(x)\\frac{\\ln(1+x)}{1+x^{2}}\\,dx"></p>'
        '</body></html>'
    )
    fres = client.post(
        "/api/ingest/file",
        json={"filename": "zhihu_answer.html", "content": html_content, "source": "zhihu"},
    )
    assert fres.status_code == 200
    assert fres.json()["indexed_documents"] == 1
    assert fres.json()["indexed_formulas"] == 1

    # Searching the combined-fraction variant matches the uploaded Zhihu page!
    hit_res = client.get("/api/search", params={"q": r"\int_0^1 \frac{\ln x \ln(1+x)}{1+x^2} dx"})
    hits = hit_res.json()["results"]
    assert hits and hits[0]["source"] == "zhihu"
    assert hits[0]["formula_score"] == 1.0
