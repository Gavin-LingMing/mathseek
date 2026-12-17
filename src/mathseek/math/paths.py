"""Approach0-inspired leaf-root path extraction and structural similarity scoring.

Each Operator Tree yields:
- **Exact leaf-root paths** (`E:...`): preserve exact variable names and literals.
  Matches `\\sin x / x` strongly over `\\sin t / t`.
- **Abstract leaf-root paths** (`A:...`): replace variables with `$V` and numbers with `$N`,
  and omit operand-order position for commutative operators.
  Matches `x^2 + y^2 = r^2` against `a^2 + b^2 = c^2` and `b^2 + a^2 = c^2`.
- **Subtree fingerprints** (`S:...`): exact alpha-renamed structural signatures of every
  non-trivial subtree, enabling fast substructure matching (e.g., searching for `\\frac{\\sin x}{x}`
  inside `\\int_0^\\infty \\frac{\\sin x}{x} dx = \\frac{\\pi}{2}`).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

from mathseek.math.normalize import _COMMUTATIVE_OPS, _COMMUTATIVE_RELS, abstract_opt, alpha_rename_opt, normalize_opt
from mathseek.math.parser import OPTNode, parse_latex

# High-value mathematical operators receive higher weight than generic `+`/`*`.
_OPERATOR_WEIGHTS: dict[str, float] = {
    "BIGOP:int": 3.0,
    "BIGOP:iint": 3.2,
    "BIGOP:oint": 3.2,
    "BIGOP:sum": 2.8,
    "BIGOP:prod": 2.8,
    "BIGOP:lim": 2.6,
    "OP:binom": 2.6,
    "OP:div": 1.8,
    "OP:sqrt": 1.8,
    "OP:root": 2.0,
    "OP:pow": 1.6,
    "OP:fact": 2.0,
    "OP:abs": 1.5,
    "OP:norm": 2.0,
    "REL:=": 1.1,
    "REL:<=": 1.3,
    "REL:<": 1.2,
    "REL:equiv": 2.2,
    "REL:to": 1.5,
    "OP:+": 0.9,
    "OP:-": 0.9,
    "OP:*": 0.7,
}


@dataclass(frozen=True)
class FormulaFeatures:
    latex: str
    tree: OPTNode
    normalized: OPTNode
    exact_hash: str
    alpha_hash: str
    # Mapping from path/subtree token -> term frequency in this formula
    tokens: dict[str, int]
    node_count: int


def _is_commutative(node: OPTNode) -> bool:
    return (node.kind == "OP" and node.value in _COMMUTATIVE_OPS) or (
        node.kind == "REL" and node.value in _COMMUTATIVE_RELS
    )


def _node_label(node: OPTNode) -> str:
    return f"{node.kind}:{node.value}"


def _serialize_tree(node: OPTNode) -> str:
    if not node.children:
        return f"{node.kind}:{node.value}"
    return f"{node.kind}:{node.value}(" + ",".join(_serialize_tree(c) for c in node.children) + ")"


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _collect_leaf_root_paths(node: OPTNode, prefix: str, out: Counter[str], max_depth: int = 12) -> None:
    """Emit all leaf-to-ancestor path n-grams (full root paths + shorter suffixes for substructure)."""

    def _dfs(curr: OPTNode, ancestors: list[str]) -> None:
        if not curr.children:
            leaf = _node_label(curr)
            # Emit paths of length 2..min(len(ancestors), max_depth) from leaf upward.
            # This matches both full leaf-root paths and local substructure paths.
            if not ancestors:
                out[f"{prefix}:{leaf}"] += 1
                return
            chain = [leaf]
            for idx, anc in enumerate(reversed(ancestors)):
                if idx >= max_depth:
                    break
                chain.append(anc)
                if len(chain) >= 2:
                    out[f"{prefix}:" + "/".join(chain)] += 1
            return

        label = _node_label(curr)
        comm = _is_commutative(curr)
        for i, child in enumerate(curr.children):
            edge = f"{label}[*]" if comm else f"{label}[{i}]"
            _dfs(child, ancestors + [edge])

    _dfs(node, [])


def _collect_subtrees(node: OPTNode, prefix: str, out: Counter[str]) -> str:
    if not node.children:
        return f"{node.kind}:{node.value}"
    child_sigs = [_collect_subtrees(c, prefix, out) for c in node.children]
    if _is_commutative(node):
        child_sigs.sort()
    sig = f"{node.kind}:{node.value}(" + ",".join(child_sigs) + ")"
    # Index non-trivial subtrees (at least 2 descendants or a meaningful operator)
    if node.kind in ("OP", "BIGOP", "FUNC", "REL") and node.value != "*":
        out[f"{prefix}:{_short_hash(sig)}"] += 1
    return sig


def token_weight(token: str) -> float:
    """Compute intrinsic importance weight of a path or subtree token."""
    kind = token[0] if token else "E"
    if kind == "S":
        return 3.5  # Alpha-renamed exact subtree match
    if kind == "T":
        return 2.4  # Abstract subtree match
    base = 1.6 if kind == "E" else 1.15
    body = token[2:]
    parts = body.split("/")
    depth_bonus = 1.0 + 0.25 * min(len(parts) - 1, 6)
    op_boost = 1.0
    for part in parts[1:]:
        clean_op = part.split("[", 1)[0]
        if clean_op.startswith("FUNC:"):
            op_boost = max(op_boost, 2.2)
        elif clean_op in _OPERATOR_WEIGHTS:
            op_boost = max(op_boost, _OPERATOR_WEIGHTS[clean_op])
    return base * depth_bonus * op_boost


def _collect_all_tokens(norm_node: OPTNode, abs_node: OPTNode, alpha_node: OPTNode) -> Counter[str]:
    tokens: Counter[str] = Counter()
    _collect_leaf_root_paths(norm_node, "E", tokens)
    _collect_leaf_root_paths(abs_node, "A", tokens)
    _collect_subtrees(alpha_node, "S", tokens)
    _collect_subtrees(abs_node, "T", tokens)
    return tokens


def extract_features(latex: str) -> FormulaFeatures:
    """Parse LaTeX and compute Approach0-style structural features.

    Combines tokens from both the fraction-folded OPT (so `a*(b/c)` matches `(a*b)/c`)
    and the unfolded OPT (so `\\frac{\\sin x}{x}` remains a literal subtree inside
    `\\int_0^\\infty \\frac{\\sin x}{x} dx`).
    """
    tree = parse_latex(latex)
    normalized = normalize_opt(tree, fold_fractions=True)
    abstracted = abstract_opt(normalized, fold_fractions=True)
    alpha = alpha_rename_opt(normalized, fold_fractions=True)

    tokens = _collect_all_tokens(normalized, abstracted, alpha)

    unfolded = normalize_opt(tree, fold_fractions=False)
    if _serialize_tree(unfolded) != _serialize_tree(normalized):
        u_abs = abstract_opt(unfolded, fold_fractions=False)
        u_alpha = alpha_rename_opt(unfolded, fold_fractions=False)
        u_tokens = _collect_all_tokens(unfolded, u_abs, u_alpha)
        for tok, tf in u_tokens.items():
            if tf > tokens[tok]:
                tokens[tok] = tf

    # Cap extreme formulas so one huge matrix cannot explode the inverted index.
    if len(tokens) > 400:
        tokens = Counter(dict(tokens.most_common(400)))

    exact_hash = _short_hash(_serialize_tree(normalized))
    alpha_hash = _short_hash(_serialize_tree(alpha))

    return FormulaFeatures(
        latex=latex,
        tree=tree,
        normalized=normalized,
        exact_hash=exact_hash,
        alpha_hash=alpha_hash,
        tokens=dict(tokens),
        node_count=normalized.size(),
    )


def score_formula_pair(query: FormulaFeatures, candidate: FormulaFeatures) -> tuple[float, int]:
    """Compute similarity in `[0, 1]` and matched token count between query and candidate.

    Uses weighted asymmetric overlap ( favoring complete coverage of the query as a
    substructure of the candidate ) blended with F1/Dice so exact/tight matches outrank
    huge equations that merely contain the query by accident.
    """
    if not query.tokens or not candidate.tokens:
        return 0.0, 0

    if query.exact_hash == candidate.exact_hash:
        return 1.0, len(query.tokens)
    if query.alpha_hash == candidate.alpha_hash:
        return 0.96, len(query.tokens)

    q_total = 0.0
    matched_w = 0.0
    matched_count = 0
    for tok, q_tf in query.tokens.items():
        w = token_weight(tok)
        q_total += w * q_tf
        c_tf = candidate.tokens.get(tok, 0)
        if c_tf > 0:
            matched_w += w * min(q_tf, c_tf)
            matched_count += 1

    if matched_count == 0 or q_total <= 0:
        return 0.0, 0

    c_total = sum(token_weight(tok) * tf for tok, tf in candidate.tokens.items())
    recall = matched_w / q_total
    precision = matched_w / c_total if c_total > 0 else 0.0
    # Favor recall (substructure search: query is often part of a larger formula in a post)
    beta_sq = 2.25  # beta = 1.5
    f_score = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall) if (precision + recall) > 0 else 0.0

    # Extra boost if the entire query matches an alpha-renamed subtree in the candidate
    if f"S:{query.alpha_hash}" in candidate.tokens:
        f_score = max(f_score, min(0.92, 0.72 + 0.2 * precision))

    return min(0.95, f_score), matched_count
