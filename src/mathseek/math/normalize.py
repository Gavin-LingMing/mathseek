"""Canonicalize Operator Trees for structure-aware math retrieval.

Key normalization steps:
1. Flatten associative operators (`+`, `*`).
2. Fold scalar/factor products into fractions: `a * (b / c) -> (a * b) / c` and
   simplify nested fractions `(a / b) / c -> a / (b * c)`, `a / (b / c) -> (a * c) / b`,
   so `\\ln(x)\\frac{\\ln(1+x)}{1+x^2}` matches `\\frac{\\ln x \\ln(1+x)}{1+x^2}`.
3. Normalize inequalities: `a >= b -> b <= a`, `a > b -> b < a`.
4. Canonicalize commutative operators (`+`, `*`, `=`, `!=`, `approx`, `equiv`, `cup`, `cap`, `oplus`, `otimes`)
   by sorting children canonically so `a + b` matches `b + a` and `x^2 + y^2 = r^2` matches `r^2 = y^2 + x^2`.
5. Provide alpha-renamed (`v0`, `v1`, ...) and abstracted (`$V`, `$N`) views.
"""

from __future__ import annotations

from mathseek.math.parser import OPTNode

_ASSOCIATIVE_OPS = {"+", "*"}
_COMMUTATIVE_OPS = {"+", "*", "oplus", "otimes", "cup", "cap", "vee", "wedge"}
_COMMUTATIVE_RELS = {"=", "!=", "approx", "equiv", "sim", "simeq", "cong", "iff"}


def _canonical_key(node: OPTNode) -> str:
    if not node.children:
        return f"{node.kind}:{node.value}"
    inner = ",".join(_canonical_key(c) for c in node.children)
    return f"{node.kind}:{node.value}({inner})"


def _make_sorted_product(factors: list[OPTNode]) -> OPTNode:
    flat: list[OPTNode] = []
    for f in factors:
        if f.kind == "OP" and f.value == "*":
            flat.extend(f.children)
        else:
            flat.append(f)
    # Drop multiplicative identity `1` when other factors exist.
    non_one = [f for f in flat if not (f.kind == "NUM" and f.value == "1")]
    if non_one:
        flat = non_one
    if not flat:
        return OPTNode("NUM", "1")
    if len(flat) == 1:
        return flat[0]
    flat.sort(key=_canonical_key)
    return OPTNode("OP", "*", flat)


def _make_fraction(num_factors: list[OPTNode], den_factors: list[OPTNode]) -> OPTNode:
    num = _make_sorted_product(num_factors)
    den = _make_sorted_product(den_factors)
    if den.kind == "NUM" and den.value == "1":
        return num
    return OPTNode("OP", "div", [num, den])


def _flatten_and_sort(node: OPTNode, fold_fractions: bool = True) -> OPTNode:
    children = [_flatten_and_sort(c, fold_fractions=fold_fractions) for c in node.children]

    # Flatten associative operators
    if node.kind == "OP" and node.value in _ASSOCIATIVE_OPS:
        flat: list[OPTNode] = []
        for child in children:
            if child.kind == "OP" and child.value == node.value:
                flat.extend(child.children)
            else:
                flat.append(child)
        children = flat

    # Fold `a * (b / c) -> (a * b) / c` so factored & combined fractions match identically.
    if fold_fractions and node.kind == "OP" and node.value == "*":
        has_div = any(c.kind == "OP" and c.value == "div" and len(c.children) == 2 for c in children)
        if has_div:
            nums: list[OPTNode] = []
            dens: list[OPTNode] = []
            for c in children:
                if c.kind == "OP" and c.value == "div" and len(c.children) == 2:
                    nums.append(c.children[0])
                    dens.append(c.children[1])
                else:
                    nums.append(c)
            return _make_fraction(nums, dens)

    # Simplify nested fractions: `(a / b) / c` and `a / (b / c)`
    if fold_fractions and node.kind == "OP" and node.value == "div" and len(children) == 2:
        num, den = children
        num_parts: list[OPTNode] = []
        den_parts: list[OPTNode] = []
        if num.kind == "OP" and num.value == "div" and len(num.children) == 2:
            num_parts.append(num.children[0])
            den_parts.append(num.children[1])
        else:
            num_parts.append(num)
        if den.kind == "OP" and den.value == "div" and len(den.children) == 2:
            den_parts.append(den.children[0])
            num_parts.append(den.children[1])
        else:
            den_parts.append(den)
        if len(num_parts) > 1 or len(den_parts) > 1:
            return _make_fraction(num_parts, den_parts)

    # Normalize `a >= b` -> `b <= a` and `a > b` -> `b < a`
    if node.kind == "REL" and len(children) == 2:
        if node.value == ">=":
            return OPTNode("REL", "<=", [children[1], children[0]])
        if node.value == ">":
            return OPTNode("REL", "<", [children[1], children[0]])

    # Sort commutative children canonically
    if (node.kind == "OP" and node.value in _COMMUTATIVE_OPS) or (
        node.kind == "REL" and node.value in _COMMUTATIVE_RELS
    ):
        children.sort(key=_canonical_key)

    return OPTNode(node.kind, node.value, children)


def abstract_opt(node: OPTNode, fold_fractions: bool = True) -> OPTNode:
    """Replace variable names with `$V` and arbitrary numbers with `$N`, then re-sort."""
    if node.kind in ("VAR", "WILD"):
        return OPTNode("VAR", "$V")
    if node.kind == "NUM":
        return OPTNode("NUM", "$N")
    children = [abstract_opt(c, fold_fractions=fold_fractions) for c in node.children]
    abstracted = OPTNode(node.kind, node.value, children)
    return _flatten_and_sort(abstracted, fold_fractions=fold_fractions)


def normalize_opt(node: OPTNode, fold_fractions: bool = True) -> OPTNode:
    """Return a canonically flattened, commutatively sorted OPT (optionally folding fractions)."""
    return _flatten_and_sort(node, fold_fractions=fold_fractions)


def alpha_rename_opt(node: OPTNode, fold_fractions: bool = True) -> OPTNode:
    """Deterministically rename variables in order of first appearance (`v0`, `v1`, ...).

    This lets `x^2 + y^2 = r^2` produce the exact same fingerprint as `a^2 + b^2 = c^2`
    while still distinguishing `x + x` (`v0 + v0`) from `x + y` (`v0 + v1`).
    """
    canon = normalize_opt(node, fold_fractions=fold_fractions)
    mapping: dict[str, str] = {}

    def _rename(n: OPTNode) -> OPTNode:
        if n.kind == "VAR":
            if n.value not in mapping:
                mapping[n.value] = f"v{len(mapping)}"
            return OPTNode("VAR", mapping[n.value])
        if n.kind == "WILD":
            return OPTNode("WILD", "?")
        return OPTNode(n.kind, n.value, [_rename(c) for c in n.children])

    return _flatten_and_sort(_rename(canon), fold_fractions=fold_fractions)
