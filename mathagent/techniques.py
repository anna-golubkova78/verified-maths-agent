"""Check that a question actually needs the technique the student asked for.

These are simple rules, one per technique. They return True / False, or None
when there is no rule for that technique (then the technique is not checked).
"""
from __future__ import annotations

import sympy as sp

from .checkers import CheckError, parse, x

u = sp.Symbol("u")

ALIASES = {
    "chain": "chain rule", "chain rule": "chain rule",
    "product": "product rule", "product rule": "product rule",
    "quotient": "quotient rule", "quotient rule": "quotient rule",
    "substitution": "substitution", "u-substitution": "substitution", "u substitution": "substitution",
    "parts": "by parts", "by parts": "by parts", "integration by parts": "by parts",
}


def normalise(technique: str | None) -> str | None:
    if not technique:
        return None
    return ALIASES.get(technique.strip().lower(), technique.strip().lower())


def _x_factors(f: sp.Expr) -> list[sp.Expr]:
    """Factors of a product that depend on x (constants dropped)."""
    return [a for a in sp.Mul.make_args(f) if a.has(x)]


def _inner_parts(f: sp.Expr) -> list[sp.Expr]:
    """Candidate 'inner functions': arguments of sin/exp/log/..., bases of powers, denominators."""
    parts = set()
    for node in sp.preorder_traversal(f):
        if isinstance(node, sp.Function):
            parts.update(a for a in node.args if a.has(x))
        elif isinstance(node, sp.Pow) and node.base.has(x):
            parts.add(node.base)
    parts.add(sp.fraction(sp.together(f))[1])
    return [p for p in parts if p.has(x) and p != x]


def uses_chain_rule(f: sp.Expr) -> bool:
    return bool(_inner_parts(f))


def uses_product_rule(f: sp.Expr) -> bool:
    num, den = sp.fraction(sp.together(f))
    return not den.has(x) and len(_x_factors(f)) >= 2


def uses_quotient_rule(f: sp.Expr) -> bool:
    num, den = sp.fraction(sp.together(f))
    return den.has(x) and num.has(x)


def needs_substitution(f: sp.Expr) -> bool:
    """True if some inner part g makes f = h(g) * g'(x), i.e. u = g turns it into a u-only integral."""
    for g in _inner_parts(f):
        dg = sp.diff(g, x)
        if dg == 0:
            continue
        h = sp.simplify(f / dg)
        if not h.has(x):
            continue  # f is just a multiple of g': trivial, not a substitution question
        if x not in h.subs(g, u).free_symbols:
            return True
        try:  # e.g. g = x**2 + 1 inside h written in expanded form
            sol = sp.solve(sp.Eq(u, g), x)
            if sol and x not in sp.simplify(h.subs(x, sol[0])).free_symbols:
                return True
        except Exception:
            pass
    return False


def needs_by_parts(f: sp.Expr) -> bool:
    """Product of a polynomial in x with exp/sin/cos, or anything with log(x) times a power of x."""
    if needs_substitution(f):
        return False
    factors = _x_factors(f)
    has_poly = any(a.is_polynomial(x) for a in factors)
    has_trans = any(a.has(sp.exp, sp.sin, sp.cos, sp.log) for a in factors)
    if len(factors) >= 2 and has_poly and has_trans:
        return True
    return f.has(sp.log) and not needs_substitution(f)


RULES = {
    ("differentiation", "chain rule"): uses_chain_rule,
    ("differentiation", "product rule"): uses_product_rule,
    ("differentiation", "quotient rule"): uses_quotient_rule,
    ("integration", "substitution"): needs_substitution,
    ("integration", "by parts"): needs_by_parts,
}


def check_technique(topic: str, technique: str | None, item: dict) -> bool | None:
    rule = RULES.get((topic, normalise(technique)))
    if rule is None:
        return None
    try:
        return rule(parse(item.get("expression")))
    except CheckError:
        return False
