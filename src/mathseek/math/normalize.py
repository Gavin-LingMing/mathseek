"""Canonicalize Operator Trees for structure-aware math retrieval.

Key normalization steps:
1. Flatten associative operators (`+`, `*`).
2. Canonicalize commutative operators (`+`, `*`, `=`, `!=`, `approx`, `equiv`, `cup`, `cap`, `oplus`, `otimes`)
   by sorting children canonically so `a + b` matches `b + a` and `x^2 + y^2 = r^2` matches `r^2 = y^2 + x^2`.
3. Provide alpha-renamed / abstracted view (`VAR` -> `$V`, `NUM` -> `$N` except
   small structurally significant constants like `0`, `1`, `2` which keep a dual exact token).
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


def _flatten_and_sort(node: OPTNode) -> OPTNode:
    children = [_flatten_and_sort(c) for c in node.children]

    # Flatten associative operators
    if node.kind == "OP" and node.value in _ASSOCIATIVE_OPS:
        flat: list[OPTNode] = []
        for child in children:
            if child.kind == "OP" and child.value == node.value:
                flat.extend(child.children)
            else:
                flat.append(child)
        children = flat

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


def abstract_opt(node: OPTNode) -> OPTNode:
    """Replace variable names with `$V` and arbitrary numbers with `$N`, then re-sort."""
    if node.kind in ("VAR", "WILD"):
        return OPTNode("VAR", "$V")
    if node.kind == "NUM":
        # Keep 0, 1, 2, 3 distinct in structural abstraction? Better: abstract all to $N
        # while exact paths preserve the literal digits.
        return OPTNode("NUM", "$N")
    children = [abstract_opt(c) for c in node.children]
    abstracted = OPTNode(node.kind, node.value, children)
    return _flatten_and_sort(abstracted)


def normalize_opt(node: OPTNode) -> OPTNode:
    """Return a canonically flattened and commutatively sorted OPT (keeping symbol names)."""
    return _flatten_and_sort(node)


def alpha_rename_opt(node: OPTNode) -> OPTNode:
    """Deterministically rename variables in order of first appearance (`v0`, `v1`, ...).

    This lets `x^2 + y^2 = r^2` produce the exact same fingerprint as `a^2 + b^2 = c^2`
    while still distinguishing `x + x` (`v0 + v0`) from `x + y` (`v0 + v1`).
    """
    canon = normalize_opt(node)
    mapping: dict[str, str] = {}

    def _rename(n: OPTNode) -> OPTNode:
        if n.kind == "VAR":
            if n.value not in mapping:
                mapping[n.value] = f"v{len(mapping)}"
            return OPTNode("VAR", mapping[n.value])
        if n.kind == "WILD":
            return OPTNode("WILD", "?")
        return OPTNode(n.kind, n.value, [_rename(c) for c in n.children])

    return _flatten_and_sort(_rename(canon))
