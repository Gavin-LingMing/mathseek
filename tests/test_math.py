from __future__ import annotations

from mathseek.math.extractor import extract_formulas, replace_zhihu_math_imgs, split_query
from mathseek.math.paths import extract_features, score_formula_pair


def test_commutativity_and_associativity() -> None:
    f1 = extract_features(r"a + b + c")
    f2 = extract_features(r"c + a + b")
    assert f1.exact_hash == f2.exact_hash
    sim, _ = score_formula_pair(f1, f2)
    assert sim == 1.0


def test_alpha_renaming_matches_different_variables() -> None:
    q = extract_features(r"x^2 + y^2 = r^2")
    c = extract_features(r"a^2 + b^2 = c^2")
    assert q.exact_hash != c.exact_hash
    assert q.alpha_hash == c.alpha_hash
    sim, _ = score_formula_pair(q, c)
    assert sim >= 0.95


def test_basel_series_cross_variable() -> None:
    q = extract_features(r"\sum_{n=1}^\infty \frac{1}{n^2}")
    c = extract_features(r"\sum_{k=1}^\infty \frac{1}{k^2}")
    assert q.alpha_hash == c.alpha_hash
    sim, _ = score_formula_pair(q, c)
    assert sim >= 0.95


def test_substructure_matching() -> None:
    q = extract_features(r"\frac{\sin x}{x}")
    c_hit = extract_features(r"\int_0^\infty \frac{\sin x}{x} dx = \frac{\pi}{2}")
    c_miss = extract_features(r"\det(e^A) = e^{\operatorname{tr}(A)}")
    sim_hit, _ = score_formula_pair(q, c_hit)
    sim_miss, _ = score_formula_pair(q, c_miss)
    assert sim_hit > 0.7
    assert sim_hit > sim_miss + 0.4


def test_inequality_normalization() -> None:
    f1 = extract_features(r"x \ge y")
    f2 = extract_features(r"y \le x")
    assert f1.exact_hash == f2.exact_hash


def test_fraction_folding_normalization() -> None:
    f1 = extract_features(r"\int_{0}^{1}\ln(x)\frac{\ln(1+x)}{1+x^{2}}\,dx")
    f2 = extract_features(r"\int_0^1 \frac{\ln x \ln(1+x)}{1+x^2} dx")
    assert f1.exact_hash == f2.exact_hash
    sim, _ = score_formula_pair(f1, f2)
    assert sim == 1.0


def test_malformed_latex_does_not_crash() -> None:
    feat = extract_features(r"\frac{a+}{ \unknownmacro \begin{matrix} 1 & 2")
    assert feat.node_count >= 1


def test_extract_and_split_query() -> None:
    text = r"See $a^2 + b^2 = c^2$ and $$\int_0^1 x\,dx$$ and \(e^{i\pi}+1=0\)."
    formulas = extract_formulas(text)
    assert len(formulas) == 3

    plain, qf = split_query(r"巴塞尔问题 $\sum_{n=1}^\infty \frac{1}{n^2}$")
    assert "巴塞尔问题" in plain
    assert qf == [r"\sum_{n=1}^\infty \frac{1}{n^2}"]

    plain_bare, qf_bare = split_query(r"\int_0^\infty e^{-x^2} dx")
    assert plain_bare == ""
    assert len(qf_bare) == 1


def test_zhihu_eeimg_conversion() -> None:
    raw = '<p>公式 <img src="https://www.zhihu.com/equation?tex=x%5E2" eeimg="1" alt="x^2 + 1"> 测试</p>'
    converted = replace_zhihu_math_imgs(raw)
    assert "$x^2 + 1$" in converted
