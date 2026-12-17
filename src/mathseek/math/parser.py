"""Lightweight, fault-tolerant LaTeX parser producing an Operator Tree (OPT).

Inspired by Approach0's `tex-parser`, this module parses real-world LaTeX math
from MSE, MathOverflow, and Zhihu into a semantic Operator Tree where internal
nodes represent operators/functions/relations and leaves represent variables,
constants, and numbers. Unknown macros degrade gracefully into generic nodes
rather than crashing indexing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OPTNode:
    kind: str  # "OP", "FUNC", "REL", "VAR", "NUM", "CONST", "BIGOP", "STRUCT", "TEXT", "WILD"
    value: str
    children: list["OPTNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "children": [c.to_dict() for c in self.children],
        }

    def pretty(self, indent: int = 0) -> str:
        prefix = "  " * indent
        if not self.children:
            return f"{prefix}{self.kind}({self.value})"
        lines = [f"{prefix}{self.kind}({self.value})"]
        for child in self.children:
            lines.append(child.pretty(indent + 1))
        return "\n".join(lines)

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)


# Canonical command aliases
_REL_CMDS = {
    "eq": "=",
    "ne": "!=",
    "neq": "!=",
    "le": "<=",
    "leq": "<=",
    "leqslant": "<=",
    "ge": ">=",
    "geq": ">=",
    "geqslant": ">=",
    "approx": "approx",
    "sim": "sim",
    "simeq": "simeq",
    "cong": "cong",
    "equiv": "equiv",
    "propto": "propto",
    "to": "to",
    "rightarrow": "to",
    "longrightarrow": "to",
    "mapsto": "mapsto",
    "implies": "implies",
    "Rightarrow": "implies",
    "iff": "iff",
    "Leftrightarrow": "iff",
    "in": "in",
    "notin": "notin",
    "ni": "ni",
    "subset": "subset",
    "subseteq": "subseteq",
    "supset": "supset",
    "supseteq": "supseteq",
    "mid": "mid",
    "parallel": "parallel",
    "perp": "perp",
    "ll": "<<",
    "gg": ">>",
}

_ADD_CMDS = {
    "pm": "+-",
    "mp": "-+",
    "oplus": "oplus",
    "cup": "cup",
    "vee": "vee",
    "lor": "vee",
    "setminus": "setminus",
}

_MUL_CMDS = {
    "cdot": "*",
    "times": "times",
    "ast": "*",
    "star": "star",
    "otimes": "otimes",
    "cap": "cap",
    "wedge": "wedge",
    "land": "wedge",
    "circ": "circ",
    "div": "/",
    "bmod": "mod",
    "pmod": "mod",
}

_BIGOPS = {
    "sum": "sum",
    "prod": "prod",
    "int": "int",
    "iint": "iint",
    "iiint": "iiint",
    "oint": "oint",
    "lim": "lim",
    "limsup": "limsup",
    "liminf": "liminf",
    "sup": "sup",
    "inf": "inf",
    "max": "max",
    "min": "min",
    "argmax": "argmax",
    "argmin": "argmin",
    "bigcup": "bigcup",
    "bigcap": "bigcap",
    "bigoplus": "bigoplus",
    "bigotimes": "bigotimes",
    "coprod": "coprod",
}

_FUNCS = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "coth",
    "exp", "log", "ln", "lg",
    "det", "dim", "ker", "hom", "Hom", "deg", "gcd", "lcm", "rank", "tr", "Tr",
    "Re", "Im", "arg", "sgn", "span", "Pr", "Var", "Cov",
}

_CONSTS = {
    "pi", "infty", "emptyset", "varnothing", "aleph", "hbar", "ell",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "varrho", "sigma", "tau", "upsilon",
    "phi", "varphi", "chi", "psi", "omega",
    "partial", "nabla", "forall", "exists", "neg", "lnot", "dots", "cdots", "ldots", "vdots", "ddots",
}

_TWO_ARG_CMDS = {
    "frac": "div",
    "dfrac": "div",
    "tfrac": "div",
    "cfrac": "div",
    "binom": "binom",
    "dbinom": "binom",
    "tbinom": "binom",
    "choose": "binom",
    "overset": "overset",
    "underset": "underset",
    "stackrel": "overset",
}

_ONE_ARG_DECORATORS = {
    "bar": "bar",
    "overline": "bar",
    "hat": "hat",
    "widehat": "hat",
    "tilde": "tilde",
    "widetilde": "tilde",
    "vec": "vec",
    "dot": "dot",
    "ddot": "ddot",
    "underline": "underline",
    "not": "not",
}

_TRANSPARENT_WRAPPERS = {
    "mathrm", "mathbf", "mathit", "mathsf", "mathtt", "boldsymbol", "bm", "operatorname",
    "rm", "bf", "it", "cal", "bbox", "boxed", "phantom", "hphantom", "vphantom",
    "mathrel", "mathbin", "mathord", "mathop",
}

_FONT_WRAPPERS = {
    "mathbb": "bb",
    "mathcal": "cal",
    "mathfrak": "frak",
    "mathscr": "scr",
}

_IGNORED_CMDS = {
    "left", "right", "big", "Big", "bigg", "Bigg",
    "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr",
    "limits", "nolimits", "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
    "quad", "qquad", "enspace", "thinspace", "hspace", "vspace", "!", ",", ";", ":", " ",
    "allowbreak", "nonumber", "notag", "cr", "newline", "hfill",
}

_TOKEN_RE = re.compile(
    r"\s*"
    r"(?:"
    r"(?P<CMD>\\(?:[a-zA-Z]+|[^a-zA-Z\s]))"
    r"|(?P<NUM>\d+(?:\.\d+)?)"
    r"|(?P<IDENT>[a-zA-Z])"
    r"|(?P<OP>!=|<=|>=|==|[+\-*/=<>^_{}()\[\]|,!':;&])"
    r"|(?P<OTHER>.)"
    r")"
)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str


def tokenize_latex(latex: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    n = len(latex)
    while pos < n:
        match = _TOKEN_RE.match(latex, pos)
        if not match or match.end() == pos:
            pos += 1
            continue
        pos = match.end()
        kind = match.lastgroup or "OTHER"
        val = match.group(kind)
        if val is None:
            continue
        if kind == "CMD":
            cmd_name = val[1:]
            if cmd_name == "\\":
                tokens.append(Token("OP", ";"))
                continue
            if cmd_name in ("{", "}"):
                tokens.append(Token("OP", cmd_name))
                continue
            if cmd_name in ("|", "Vert", "lVert", "rVert"):
                tokens.append(Token("OP", "||"))
                continue
            if cmd_name in ("lvert", "rvert"):
                tokens.append(Token("OP", "|"))
                continue
            if cmd_name in ("langle",):
                tokens.append(Token("OP", "("))
                continue
            if cmd_name in ("rangle",):
                tokens.append(Token("OP", ")"))
                continue
            if cmd_name in ("lfloor", "lceil"):
                tokens.append(Token("OP", "["))
                continue
            if cmd_name in ("rfloor", "rceil"):
                tokens.append(Token("OP", "]"))
                continue
            if cmd_name in _IGNORED_CMDS:
                continue
            tokens.append(Token("CMD", cmd_name))
        else:
            tokens.append(Token(kind, val))
    return tokens


class _LatexParser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.n = len(tokens)

    def peek(self, offset: int = 0) -> Token | None:
        idx = self.pos + offset
        if 0 <= idx < self.n:
            return self.tokens[idx]
        return None

    def advance(self) -> Token | None:
        tok = self.peek()
        if tok is not None:
            self.pos += 1
        return tok

    def match_op(self, *ops: str) -> Token | None:
        tok = self.peek()
        if tok is not None and tok.kind == "OP" and tok.value in ops:
            self.pos += 1
            return tok
        return None

    def parse(self) -> OPTNode:
        if not self.tokens:
            return OPTNode("STRUCT", "empty")
        node = self.parse_sequence(stop_ops=set())
        return node

    def parse_sequence(self, stop_ops: set[str], stop_cmds: set[str] | None = None) -> OPTNode:
        stop_cmds = stop_cmds or set()
        items: list[OPTNode] = []
        while self.pos < self.n:
            tok = self.peek()
            if tok is None:
                break
            if tok.kind == "OP" and tok.value in stop_ops:
                break
            if tok.kind == "CMD" and tok.value in stop_cmds:
                break
            start_pos = self.pos
            items.append(self.parse_relation())
            if self.pos == start_pos:
                # Safety guard against infinite loops on malformed tokens.
                self.advance()
            # Consume sequence separators `,` `;` `&`
            sep = self.peek()
            if sep is not None and sep.kind == "OP" and sep.value in (",", ";", "&") and sep.value not in stop_ops:
                self.advance()
        if not items:
            return OPTNode("STRUCT", "empty")
        if len(items) == 1:
            return items[0]
        return OPTNode("STRUCT", "seq", items)

    def parse_relation(self) -> OPTNode:
        left = self.parse_additive()
        while True:
            tok = self.peek()
            if tok is None:
                break
            rel_name: str | None = None
            if tok.kind == "OP" and tok.value in ("=", "<", ">", "<=", ">=", "!=", "=="):
                rel_name = "=" if tok.value == "==" else tok.value
                self.advance()
            elif tok.kind == "OP" and tok.value == ":":
                nxt = self.peek(1)
                if nxt is not None and nxt.kind == "OP" and nxt.value == "=":
                    rel_name = "="
                    self.advance()
                    self.advance()
                else:
                    rel_name = ":"
                    self.advance()
            elif tok.kind == "CMD" and tok.value in _REL_CMDS:
                rel_name = _REL_CMDS[tok.value]
                self.advance()
            if rel_name is None:
                break
            right = self.parse_additive()
            left = OPTNode("REL", rel_name, [left, right])
        return left

    def parse_additive(self) -> OPTNode:
        left = self.parse_multiplicative()
        while True:
            tok = self.peek()
            if tok is None:
                break
            op_name: str | None = None
            if tok.kind == "OP" and tok.value in ("+", "-"):
                op_name = tok.value
                self.advance()
            elif tok.kind == "CMD" and tok.value in _ADD_CMDS:
                op_name = _ADD_CMDS[tok.value]
                self.advance()
            if op_name is None:
                break
            right = self.parse_multiplicative()
            left = OPTNode("OP", op_name, [left, right])
        return left

    def _starts_implicit_factor(self, tok: Token | None) -> bool:
        if tok is None:
            return False
        if tok.kind in ("NUM", "IDENT"):
            return True
        if tok.kind == "OP" and tok.value in ("(", "{", "[", "|"):
            return True
        if tok.kind == "CMD":
            if tok.value in _REL_CMDS or tok.value in _ADD_CMDS or tok.value in _MUL_CMDS:
                return False
            if tok.value in ("end", "else"):
                return False
            return True
        return False

    def parse_multiplicative(self) -> OPTNode:
        left = self.parse_unary()
        while True:
            tok = self.peek()
            if tok is None:
                break
            if tok.kind == "OP" and tok.value in ("*", "/"):
                op_name = "div" if tok.value == "/" else "*"
                self.advance()
                right = self.parse_unary()
                left = OPTNode("OP", op_name, [left, right])
            elif tok.kind == "CMD" and tok.value in _MUL_CMDS:
                raw_op = _MUL_CMDS[tok.value]
                op_name = "div" if raw_op == "/" else raw_op
                self.advance()
                right = self.parse_unary()
                left = OPTNode("OP", op_name, [left, right])
            elif self._starts_implicit_factor(tok):
                # Avoid swallowing `dx` as separate variable multiplication error; it's fine structurally as `*`
                right = self.parse_unary()
                left = OPTNode("OP", "*", [left, right])
            else:
                break
        return left

    def parse_unary(self) -> OPTNode:
        tok = self.peek()
        if tok is not None and tok.kind == "OP" and tok.value in ("+", "-"):
            self.advance()
            operand = self.parse_unary()
            if tok.value == "+":
                return operand
            return OPTNode("OP", "neg", [operand])
        if tok is not None and tok.kind == "CMD" and tok.value in ("pm", "mp"):
            self.advance()
            operand = self.parse_unary()
            return OPTNode("OP", "unary_" + tok.value, [operand])
        return self.parse_postfix()

    def parse_postfix(self) -> OPTNode:
        node = self.parse_primary()
        while True:
            tok = self.peek()
            if tok is None:
                break
            if tok.kind == "OP" and tok.value == "^":
                self.advance()
                exp = self.parse_script_arg()
                node = OPTNode("OP", "pow", [node, exp])
            elif tok.kind == "OP" and tok.value == "_":
                self.advance()
                sub = self.parse_script_arg()
                node = OPTNode("OP", "sub", [node, sub])
            elif tok.kind == "OP" and tok.value == "!":
                self.advance()
                node = OPTNode("OP", "fact", [node])
            elif tok.kind == "OP" and tok.value == "'":
                self.advance()
                node = OPTNode("OP", "prime", [node])
            else:
                break
        return node

    def parse_script_arg(self) -> OPTNode:
        tok = self.peek()
        if tok is None:
            return OPTNode("STRUCT", "empty")
        if tok.kind == "OP" and tok.value == "{":
            return self.parse_braced()
        return self.parse_primary()

    def parse_braced(self) -> OPTNode:
        if not self.match_op("{"):
            return self.parse_primary()
        node = self.parse_sequence(stop_ops={"}"})
        self.match_op("}")
        return node

    def parse_optional_bracket(self) -> OPTNode | None:
        if not self.match_op("["):
            return None
        node = self.parse_sequence(stop_ops={"]"})
        self.match_op("]")
        return node

    def parse_primary(self) -> OPTNode:
        tok = self.peek()
        if tok is None:
            return OPTNode("STRUCT", "empty")

        if tok.kind == "NUM":
            self.advance()
            return OPTNode("NUM", tok.value)

        if tok.kind == "IDENT":
            self.advance()
            return OPTNode("VAR", tok.value)

        if tok.kind == "OP":
            if tok.value == "{":
                return self.parse_braced()
            if tok.value == "(":
                self.advance()
                inner = self.parse_sequence(stop_ops={")"})
                self.match_op(")")
                return inner
            if tok.value == "[":
                self.advance()
                inner = self.parse_sequence(stop_ops={"]"})
                self.match_op("]")
                return OPTNode("STRUCT", "bracket", [inner])
            if tok.value == "|":
                self.advance()
                inner = self.parse_sequence(stop_ops={"|", ")", "}", "]"})
                self.match_op("|")
                return OPTNode("OP", "abs", [inner])
            if tok.value == "||":
                self.advance()
                inner = self.parse_sequence(stop_ops={"||", ")", "}", "]"})
                self.match_op("||")
                return OPTNode("OP", "norm", [inner])
            if tok.value == "?":
                self.advance()
                return OPTNode("WILD", "?")
            # Fallback: consume unexpected symbol
            self.advance()
            return OPTNode("STRUCT", tok.value)

        if tok.kind == "CMD":
            cmd = tok.value
            self.advance()

            if cmd in _TWO_ARG_CMDS:
                first = self.parse_braced()
                second = self.parse_braced()
                return OPTNode("OP", _TWO_ARG_CMDS[cmd], [first, second])

            if cmd == "sqrt":
                deg = self.parse_optional_bracket()
                radicand = self.parse_braced()
                if deg is not None:
                    return OPTNode("OP", "root", [deg, radicand])
                return OPTNode("OP", "sqrt", [radicand])

            if cmd in _BIGOPS:
                return self._parse_bigop(_BIGOPS[cmd])

            if cmd in _FUNCS:
                return self._parse_func(cmd)

            if cmd in _ONE_ARG_DECORATORS:
                arg = self.parse_script_arg()
                return OPTNode("OP", _ONE_ARG_DECORATORS[cmd], [arg])

            if cmd in _TRANSPARENT_WRAPPERS:
                return self.parse_braced()

            if cmd in _FONT_WRAPPERS:
                arg = self.parse_braced()
                if arg.kind == "VAR":
                    return OPTNode("CONST", f"{_FONT_WRAPPERS[cmd]}_{arg.value}")
                return OPTNode("STRUCT", _FONT_WRAPPERS[cmd], [arg])

            if cmd in ("text", "textrm", "textbf", "textit", "mbox"):
                # Read raw braced text as a single TEXT node
                return self._parse_text_arg()

            if cmd == "begin":
                return self._parse_environment()

            if cmd in _CONSTS:
                return OPTNode("CONST", cmd)

            if cmd in ("color", "textcolor"):
                self.parse_braced()  # color name
                if cmd == "textcolor":
                    return self.parse_braced()
                return self.parse_primary()

            # Unknown LaTeX command: if followed by `{...}`, treat as generic function.
            nxt = self.peek()
            if nxt is not None and nxt.kind == "OP" and nxt.value == "{":
                arg = self.parse_braced()
                return OPTNode("FUNC", cmd, [arg])
            return OPTNode("CONST", cmd)

        # OTHER (e.g. `?` wildcard, unicode)
        self.advance()
        if tok.value == "?":
            return OPTNode("WILD", "?")
        return OPTNode("VAR", tok.value)

    def _parse_bigop(self, name: str) -> OPTNode:
        lower: OPTNode | None = None
        upper: OPTNode | None = None
        for _ in range(2):
            tok = self.peek()
            if tok is not None and tok.kind == "OP" and tok.value == "_" and lower is None:
                self.advance()
                lower = self.parse_script_arg()
            elif tok is not None and tok.kind == "OP" and tok.value == "^" and upper is None:
                self.advance()
                upper = self.parse_script_arg()
            else:
                break
        children: list[OPTNode] = []
        if lower is not None:
            children.append(OPTNode("STRUCT", "lower", [lower]))
        if upper is not None:
            children.append(OPTNode("STRUCT", "upper", [upper]))
        if self._starts_implicit_factor(self.peek()) or (
            self.peek() is not None and self.peek().kind == "OP" and self.peek().value in ("+", "-")
        ):
            body = self.parse_multiplicative()
            children.append(OPTNode("STRUCT", "body", [body]))
        return OPTNode("BIGOP", name, children)

    def _parse_func(self, name: str) -> OPTNode:
        # Handle `\sin^2 x` or `\log_2 x`
        power: OPTNode | None = None
        sub: OPTNode | None = None
        for _ in range(2):
            tok = self.peek()
            if tok is not None and tok.kind == "OP" and tok.value == "^" and power is None:
                self.advance()
                power = self.parse_script_arg()
            elif tok is not None and tok.kind == "OP" and tok.value == "_" and sub is None:
                self.advance()
                sub = self.parse_script_arg()
            else:
                break
        args: list[OPTNode] = []
        if sub is not None:
            args.append(OPTNode("STRUCT", "base", [sub]))
        nxt = self.peek()
        if nxt is not None and nxt.kind == "OP" and nxt.value == "(":
            self.advance()
            arg = self.parse_sequence(stop_ops={")"})
            self.match_op(")")
            args.append(arg)
        elif self._starts_implicit_factor(nxt):
            args.append(self.parse_postfix())
        fn = OPTNode("FUNC", name, args)
        if power is not None:
            return OPTNode("OP", "pow", [fn, power])
        return fn

    def _parse_text_arg(self) -> OPTNode:
        if not self.match_op("{"):
            return OPTNode("TEXT", "")
        parts: list[str] = []
        depth = 1
        while self.pos < self.n and depth > 0:
            tok = self.advance()
            if tok is None:
                break
            if tok.kind == "OP" and tok.value == "{":
                depth += 1
            elif tok.kind == "OP" and tok.value == "}":
                depth -= 1
            else:
                parts.append(tok.value)
        return OPTNode("TEXT", "".join(parts).strip())

    def _parse_environment(self) -> OPTNode:
        env_node = self._parse_text_arg()
        env_name = env_node.value or "env"
        # Optional column alignment for array, e.g. `\begin{array}{cc}`
        if env_name == "array" and self.peek() is not None and self.peek().value == "{":
            self._parse_text_arg()
        body = self.parse_sequence(stop_ops=set(), stop_cmds={"end"})
        tok = self.peek()
        if tok is not None and tok.kind == "CMD" and tok.value == "end":
            self.advance()
            self._parse_text_arg()
        if body.kind == "STRUCT" and body.value == "seq":
            return OPTNode("STRUCT", f"env:{env_name}", body.children)
        return OPTNode("STRUCT", f"env:{env_name}", [body])


def parse_latex(latex: str) -> OPTNode:
    """Parse a LaTeX math string into an Operator Tree (`OPTNode`)."""
    tokens = tokenize_latex(latex)
    if not tokens:
        return OPTNode("STRUCT", "empty")
    return _LatexParser(tokens).parse()
