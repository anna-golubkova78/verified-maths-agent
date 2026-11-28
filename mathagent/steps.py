"""Check the worked solution step by step.

The model gives its solution as a list of steps: {"rule": "chain rule", "expr": "..."}.
Each step is checked against the true result:
- differentiation: every step must equal f'(x) (parts may still be written as Derivative(g, x));
- integration: differentiating every step must give back the integrand (parts may still be
  Integral(g, x); steps in u are converted back with the given substitution u = g(x));
- equations: every step must have exactly the same solutions as the original equation.
A step is True (checked, correct), False (wrong) or None (could not be checked automatically).
"""
from __future__ import annotations

import re

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from .checkers import (_LOCALS, _TRANSFORMS, CheckError, _close, _parse_equation, equation_domain,
                       equivalent, parse, x)

u = sp.Symbol("u")
_STEP_LOCALS = dict(_LOCALS, u=u, Derivative=sp.Derivative, Integral=sp.Integral)


def parse_step(text, evaluate: bool = True) -> sp.Expr:
    """Like parse(), but also allows u, Derivative(...) and Integral(...)."""
    if not isinstance(text, str) or not text.strip():
        raise CheckError("a step is empty")
    try:
        expr = parse_expr(text.replace("−", "-"), local_dict=_STEP_LOCALS,
                          transformations=_TRANSFORMS, evaluate=evaluate)
    except Exception:
        raise CheckError(f"could not read the step '{text}' as a SymPy expression")
    unknown = expr.free_symbols - {x, u, _LOCALS["C"]}
    if unknown:
        raise CheckError(f"the step '{text}' contains unknown symbol(s) "
                         f"{', '.join(sorted(map(str, unknown)))}")
    return expr.subs(_LOCALS["C"], 0) if evaluate else expr


def parse_step_equation(text: str, evaluate: bool = True):
    if not isinstance(text, str) or text.count("=") != 1:
        raise CheckError(f"the step '{text}' must be one equation 'left = right'")
    lhs, rhs = text.split("=")
    return parse_step(lhs, evaluate), parse_step(rhs, evaluate)


def _substitution(item: dict):
    """u = g(x): from the 'substitution' field, or from a step label like 'let u = 2*x + 1'."""
    candidates = [item.get("substitution")] + [st.get("rule") for st in item.get("steps") or []
                                                if isinstance(st, dict)]
    for text in candidates:
        m = re.search(r"\bu\s*=\s*(.+)", str(text or ""))
        if m:
            try:
                return parse(m.group(1))
            except CheckError:
                continue
    return None


def _finite_solutions(expr, domain):
    sols = sp.solveset(expr, x, domain)
    if isinstance(sols, sp.FiniteSet) or sols == sp.S.EmptySet:
        return [complex(s.evalf()) for s in sols]
    return None  # infinite or not solvable: cannot compare


def _is_root(expr, value: complex) -> bool:
    try:
        v = complex(expr.subs(x, value.real).evalf())
    except Exception:
        return False
    return abs(v) < 1e-6


def check_steps(topic: str, item: dict):
    """Returns (ok, feedback, flags). ok is None when there are no steps to check."""
    steps = item.get("steps")
    if not steps:
        return None, "", []
    if not isinstance(steps, list) or not all(isinstance(s, dict) and "expr" in s for s in steps):
        return False, "'steps' must be a list of objects with 'rule' and 'expr'.", []
    flags: list[bool | None] = []
    try:
        if topic == "equations":
            domain, _, _ = equation_domain(item)
            true = _finite_solutions(_parse_equation(item.get("equation")), domain)
            g_eq = _substitution(item)
            for i, st in enumerate(steps, 1):
                if true is None:
                    flags.append(None)
                    continue
                parts = re.split(r"\s*(?:\||\bor\b|,)\s*", str(st["expr"]))
                if len(parts) > 1:  # a final step like "x = log(2) or x = log(3)"
                    try:
                        vals = [complex(parse(p_.split("=")[-1], allow_x=False).evalf()) for p_ in parts]
                    except CheckError:
                        flags.append(None)
                        continue
                    same = (all(any(_close(a, b) for b in vals) for a in true)
                            and all(any(_close(b, a) for a in true) for b in vals))
                    if not same:
                        return False, (f"Step {i} ('{st.get('rule', '')}') does not list exactly "
                                       f"the solutions of the equation."), flags + [False]
                    flags.append(True)
                    continue
                try:
                    lhs, rhs = parse_step_equation(st["expr"])
                except CheckError:
                    flags.append(None)
                    continue
                if lhs.has(u) or rhs.has(u):
                    if g_eq is None:
                        flags.append(None)
                        continue
                    lhs, rhs = lhs.subs(u, g_eq), rhs.subs(u, g_eq)
                step_expr = lhs - rhs
                original = _parse_equation(item.get("equation"))
                # SymPy's solver sometimes misses roots, so compare in both directions numerically:
                # every true solution must satisfy the step, and every solution SymPy finds for the
                # step must satisfy the original equation.
                lost = [t for t in true if not _is_root(step_expr, t)]
                found = _finite_solutions(step_expr, domain) or []
                extra = [s_ for s_ in found if not _is_root(original, s_)]
                if lost or extra:
                    return False, (f"Step {i} ('{st.get('rule', '')}') does not have the same "
                                   f"solutions as the original equation."), flags + [False]
                flags.append(True)
        else:
            f = parse(item.get("expression"))
            g = _substitution(item)
            target = sp.diff(f, x)
            for i, st in enumerate(steps, 1):
                e = parse_step(st["expr"])
                if e.has(u):
                    if g is None:
                        flags.append(None)
                        continue
                    # integration: integrate in u first; differentiation: replace u by g(x) first
                    e = e.doit().subs(u, g) if topic == "integration" else e.subs(u, g)
                e = e.doit()
                ok = equivalent(e, target) if topic == "differentiation" else equivalent(sp.diff(e, x), f)
                if not ok:
                    return False, (f"Step {i} ('{st.get('rule', '')}') is wrong: it is not equal "
                                   f"to the previous step."), flags + [False]
                flags.append(True)
    except CheckError as exc:
        return False, f"I could not check your steps: {exc}.", flags
    return all(fl is not False for fl in flags), "", flags
