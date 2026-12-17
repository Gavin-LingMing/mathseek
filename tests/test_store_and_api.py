from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from mathseek.index.embeddings import HashingEmbedder, OpenAICompatibleEmbedder
from mathseek.index.store import MathSeekStore
from mathseek.ingest.base import load_json_documents
from mathseek.ingest.stackexchange import iter_stackexchange_xml
from mathseek.ingest.zhihu import load_zhihu_path
from mathseek.web.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "data" / "sample_corpus.json"


def _make_populated_store(tmp_path: Path) -> MathSeekStore:
    store = MathSeekStore(tmp_path / "test.db")
    docs = load_json_documents(SAMPLE_PATH)
    n_docs, n_formulas = store.add_documents(docs)
    assert n_docs == len(docs)
    assert n_formulas > n_docs
    return store


def test_formula_and_hybrid_search(tmp_path: Path) -> None:
    store = _make_populated_store(tmp_path)

    # Cross-variable Basel problem query
    hits = store.search(r"\sum_{n=1}^\infty \frac{1}{n^2}", mode="formula", limit=5)
    assert hits
    top_ids = {h.doc.doc_id for h in hits[:3]}
    assert "mse-sample-001" in top_ids or "zhihu-sample-001" in top_ids

    # Alpha-renamed Pythagorean equation
    hits_py = store.search(r"x^2 + y^2 = r^2", mode="formula", limit=5)
    assert hits_py[0].doc.doc_id == "mse-sample-015"
    assert hits_py[0].formula_score >= 0.95

    # Substructure search
    hits_sub = store.search(r"\frac{\sin x}{x}", mode="formula", limit=5)
    assert any(h.doc.doc_id in ("mse-sample-002", "zhihu-sample-003") for h in hits_sub[:3])

    # Chinese text search
    hits_zh = store.search("拉格朗日中值定理", mode="text", limit=5)
    assert hits_zh[0].doc.doc_id == "zhihu-sample-004"

    # Source filtering
    hits_mo = store.search("zeta", mode="text", source="mathoverflow", limit=5)
    assert hits_mo and all(h.doc.source == "mathoverflow" for h in hits_mo)


def test_dense_and_rrf_hybrid(tmp_path: Path) -> None:
    store = _make_populated_store(tmp_path)
    embedder = HashingEmbedder(dim=128)
    count = store.build_embeddings(embedder)
    assert count == store.stats()["documents"]

    hits = store.search("高斯积分", mode="hybrid", embedder=embedder, limit=5)
    assert hits
    assert hits[0].doc.doc_id == "zhihu-sample-002"
    assert hits[0].dense_score > 0.0
    assert hits[0].text_score > 0.0


def test_openai_compatible_embedder_mock() -> None:
    fake_resp = json.dumps({
        "data": [
            {"index": 0, "embedding": [3.0, 4.0]},
            {"index": 1, "embedding": [0.0, 5.0]},
        ]
    }).encode("utf-8")

    class _FakeHTTPResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    embedder = OpenAICompatibleEmbedder(
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model_name="demo-embed",
    )
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResp(fake_resp)):
        vecs = embedder.embed(["hello", "world"])
    assert len(vecs) == 2
    assert abs(vecs[0][0] - 0.6) < 1e-6
    assert abs(vecs[1][1] - 1.0) < 1e-6


def test_stackexchange_xml_importer(tmp_path: Path) -> None:
    xml_file = tmp_path / "Posts.xml"
    xml_file.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<posts>\n"
        '  <row Id="101" PostTypeId="1" Score="42" Title="Sum of cubes" '
        'Body="&lt;p&gt;Prove $\\sum_{k=1}^n k^3 = (\\frac{n(n+1)}{2})^2$.&lt;/p&gt;" '
        'Tags="&lt;calculus&gt;&lt;series&gt;" CreationDate="2024-01-02T00:00:00.000" />\n'
        '  <row Id="102" PostTypeId="2" ParentId="101" Score="10" Body="&lt;p&gt;Induction.&lt;/p&gt;" />\n'
        "</posts>\n",
        encoding="utf-8",
    )
    docs = list(iter_stackexchange_xml(xml_file, site="math"))
    assert len(docs) == 1
    assert docs[0].doc_id == "mse-101"
    assert docs[0].tags == ["calculus", "series"]
    assert docs[0].formulas


def test_zhihu_local_importer(tmp_path: Path) -> None:
    md_file = tmp_path / "note.md"
    md_file.write_text(
        "---\n"
        "title: 欧拉恒等式笔记\n"
        "url: https://www.zhihu.com/question/999\n"
        "tags: [复变函数, 欧拉]\n"
        "---\n"
        "核心公式：$e^{i\\pi} + 1 = 0$。\n",
        encoding="utf-8",
    )
    html_file = tmp_path / "saved.html"
    html_file.write_text(
        '<html><head><title>积分测试 - 知乎</title></head>'
        '<body><h1>积分测试</h1><p><img eeimg="1" alt="\\int_0^1 x^2 dx"></p></body></html>',
        encoding="utf-8",
    )
    docs = load_zhihu_path(tmp_path)
    assert len(docs) == 2
    by_title = {d.title: d for d in docs}
    assert "欧拉恒等式笔记" in by_title
    assert "积分测试" in by_title
    assert any("x^2" in f for f in by_title["积分测试"].formulas)


def test_fastapi_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    store = MathSeekStore(db_path)
    store.add_documents(load_json_documents(SAMPLE_PATH))

    app = create_app(db_path=db_path)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/stats").json()["documents"] >= 30

    res = client.get("/api/search", params={"q": r"\int_0^\infty \frac{\sin x}{x} dx"})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] > 0
    assert data["results"][0]["doc_id"] in ("mse-sample-002", "zhihu-sample-003")

    parsed = client.post("/api/parse", json={"latex": r"\frac{a+b}{c}"})
    assert parsed.status_code == 200
    assert parsed.json()["token_count"] > 0

    ing = client.post(
        "/api/ingest",
        json=[{
            "source": "custom",
            "title": "Quadratic formula",
            "body": r"Roots are $x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$.",
        }],
    )
    assert ing.status_code == 200
    assert ing.json()["indexed_documents"] == 1
