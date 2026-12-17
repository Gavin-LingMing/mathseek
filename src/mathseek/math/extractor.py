"""Extract LaTeX formulas from mixed text, HTML, and search queries."""

from __future__ import annotations

import html
import re
from urllib.parse import unquote

# Ordered from longest delimiter to shortest to avoid splitting `$$` as two `$`.
_MATH_PATTERNS = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$"
    r"|\\\[(.+?)\\\]"
    r"|\\\((.+?)\\\)"
    r"|(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$",
    re.DOTALL,
)

# Zhihu equation images: <img ... eeimg="1" ... alt="\int_0^1 x^2 dx">
_ZHIHU_EEIMG_RE = re.compile(
    r"<img\b[^>]*\beeimg\s*=\s*['\"]?[12]['\"]?[^>]*>",
    re.IGNORECASE,
)
_ALT_ATTR_RE = re.compile(r"\balt\s*=\s*(['\"])(.*?)\1", re.IGNORECASE | re.DOTALL)
_ZHIHU_EQUATION_SRC_RE = re.compile(
    r"zhihu\.com/equation\?tex=([^&'\"]+)",
    re.IGNORECASE,
)

# Heuristic to detect bare LaTeX queries when the user doesn't wrap them in `$...$`.
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
_MATH_SYNTAX_RE = re.compile(r"[\^_]|\\(?:frac|int|sum|prod|sqrt|lim|sin|cos|tan|log|ln|binom|partial|nabla|infty|alpha|beta|gamma|pi|theta|lambda|sigma|omega|le|ge|neq|approx|equiv|to|in|subset)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def replace_zhihu_math_imgs(raw_html: str) -> str:
    """Convert Zhihu `<img eeimg="1" alt="...">` tags into `$...$` LaTeX."""

    def _repl(match: re.Match[str]) -> str:
        tag = match.group(0)
        alt_match = _ALT_ATTR_RE.search(tag)
        tex = ""
        if alt_match:
            tex = html.unescape(alt_match.group(2)).strip()
        else:
            src_match = _ZHIHU_EQUATION_SRC_RE.search(tag)
            if src_match:
                tex = unquote(src_match.group(1)).strip()
        if not tex:
            return " "
        # Strip trailing `\\` used by Zhihu to mark display equations.
        if tex.endswith("\\\\"):
            tex = tex[:-2].strip()
            return f" $${tex}$$ "
        return f" ${tex}$ "

    return _ZHIHU_EEIMG_RE.sub(_repl, raw_html)


def strip_html_tags(raw_html: str) -> str:
    """Strip HTML tags while preserving line breaks and unescaping entities."""
    text = replace_zhihu_math_imgs(raw_html)
    text = re.sub(r"<(br|p|div|li|h[1-6]|tr)\b[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_latex(latex: str) -> str:
    """Normalize outer whitespace and common display wrappers without altering meaning."""
    s = html.unescape(latex).strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) > 4:
        s = s[2:-2].strip()
    # Strip \displaystyle, \textstyle, \scriptstyle, \tag{...}, \label{...}
    s = re.sub(r"\\(?:display|text|script|scriptscript)style\b", " ", s)
    s = re.sub(r"\\(?:tag|label|eqno)\s*\{[^{}]*\}", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_formulas(text: str) -> list[str]:
    """Extract unique LaTeX expressions (preserving first-seen order) from text."""
    seen: set[str] = set()
    formulas: list[str] = []
    for match in _MATH_PATTERNS.finditer(text):
        raw = next(g for g in match.groups() if g is not None)
        cleaned = clean_latex(raw)
        if not cleaned or len(cleaned) > 1000:
            continue
        # Skip single punctuation or empty noise.
        if re.fullmatch(r"[,.;:!?]+", cleaned):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            formulas.append(cleaned)
    return formulas


def looks_like_latex(query: str) -> bool:
    """Heuristic check for whether an undelimited query is a raw LaTeX expression."""
    q = query.strip()
    if not q or _CJK_RE.search(q):
        return False
    if _MATH_SYNTAX_RE.search(q):
        return True
    if _LATEX_CMD_RE.search(q):
        return True
    # Pure arithmetic / algebraic equation like `x^2 + y^2 = r^2` or `a + b = c`
    if re.search(r"[=<>+\-*/]", q):
        words = re.findall(r"[a-zA-Z]{2,}", q)
        known_funcs = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "lim", "sum", "int", "det", "mod", "gcd", "max", "min", "dx", "dy", "dt", "dz"}
        if all(w.lower() in known_funcs for w in words):
            return True
    return False


def split_query(
    raw_query: str,
    explicit_formulas: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Split a mixed user query into `(plain_text, formulas)`.

    Users may write:
    - `$\\int_0^\\infty \\frac{\\sin x}{x} dx$ Dirichlet integral`
    - `\\sum_{n=1}^\\infty \\frac{1}{n^2}` (bare LaTeX, auto-detected)
    - `勾股定理 $a^2 + b^2 = c^2$`
    - `拉格朗日中值定理` (pure text)
    """
    formulas: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        c = clean_latex(expr)
        if c and c not in seen:
            seen.add(c)
            formulas.append(c)

    if explicit_formulas:
        for f in explicit_formulas:
            _add(f)

    def _strip_match(match: re.Match[str]) -> str:
        raw = next(g for g in match.groups() if g is not None)
        _add(raw)
        return " "

    remaining_text = _MATH_PATTERNS.sub(_strip_match, raw_query).strip()
    remaining_text = re.sub(r"\s+", " ", remaining_text)

    if not formulas and remaining_text and looks_like_latex(remaining_text):
        _add(remaining_text)
        remaining_text = ""

    return remaining_text, formulas


def detect_language(text: str) -> str:
    """Detect coarse language tag: `zh`, `en`, or `mixed`."""
    cjk_count = len(_CJK_RE.findall(text))
    latin_count = len(re.findall(r"[a-zA-Z]{2,}", text))
    if cjk_count >= 5 and latin_count >= 5:
        return "mixed"
    if cjk_count >= 3:
        return "zh"
    return "en"
