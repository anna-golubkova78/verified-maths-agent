"""Check AI-generated answers with SymPy.

Each checker takes the JSON the model returned and gives back a CheckResult:
ok=True if the answer is mathematically correct, otherwise feedback that tells
the model what is wrong *without* revealing the correct answer.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

x = sp.Symbol("x", real=True)
C = sp.Symbol("C")  # integration constant, removed after parsing

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCALS = {
    "x": x, "C": C, "e": sp.E, "E": sp.E, "pi": sp.pi,
    "ln": sp.log, "log": sp.log, "exp": sp.exp, "sqrt": sp.sqrt,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sec": sp.sec, "csc": sp.csc, "cosec": sp.csc, "cot": sp.cot,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "abs": sp.Abs,
}


class CheckError(Exception):
    """The model's output could not be read as maths."""


@dataclass
class CheckResult:
    ok: bool
    feedback: str = ""
    details: dict = field(default_factory=dict)


def parse(text, allow_x: bool = True) -> sp.Expr:
    """Turn a string like '3*x**2 + sin(2x)' into a SymPy expression."""
    if isinstance(text, (int, float)):
        text = str(text)
    if not isinstance(text, str) or not text.strip():
        raise CheckError("an expression is empty or missing")
    try:
        expr = parse_expr(text.replace("−", "-"), local_dict=_LOCALS, transformations=_TRANSFORMS)
    except Exception as exc:  # SymPy raises many different error types
        raise CheckError(f"could not read '{text}' as a SymPy expression ({type(exc).__name__})")
    expr = sp.sympify(expr).subs(C, 0)
    unknown = expr.free_symbols - {x}
    if unknown:
        names = ", ".join(sorted(str(s) for s in unknown))
        raise CheckError(f"'{text}' contains unknown symbol(s) {names}; use only x")
    if not allow_x and x in expr.free_symbols:
        raise CheckError(f"'{text}' should be a number but contains x")
    return expr


def _num(expr: sp.Expr, value: float) -> complex | None:
    """Evaluate expr at x=value; None if undefined there."""
    try:
        v = complex(expr.subs(x, value).evalf())
    except Exception:
        return None
    if not (math.isfinite(v.real) and math.isfinite(v.imag)):
        return None
    return v


def equivalent(a: sp.Expr, b: sp.Expr, tol: float = 1e-6) -> bool:
    """True if a and b are the same function of x (symbolic test, then numeric spot checks)."""
    diff = a - b
    try:
        if sp.simplify(diff) == 0:
            return True
    except Exception:
        pass
    rng = random.Random(0)
    agreed = 0
    for _ in range(40):
        v = rng.uniform(0.2, 3.0)
        d, ref = _num(diff, v), _num(a, v)
        if d is None or ref is None:
            continue
        if abs(d) > tol * (1 + abs(ref)):
            return False
        agreed += 1
        if agreed >= 8:
            return True
    return False  # could not evaluate enough points to be sure


def _first_mismatch(true: sp.Expr, given: sp.Expr) -> str:
    """A point where two functions differ, for feedback without giving the answer away."""
    rng = random.Random(1)
    for _ in range(40):
        v = round(rng.uniform(0.2, 3.0), 2)
        t, g = _num(true, v), _num(given, v)
        if t is not None and g is not None and abs(t - g) > 1e-6 * (1 + abs(t)):
            return f"at x = {v} the correct value is {t.real:.4g} but your expression gives {g.real:.4g}"
    return "it does not match the correct result"


# ---------- topic checkers ----------

def check_differentiation(item: dict) -> CheckResult:
    f = parse(item.get("expression"))
    ans = parse(item.get("answer"))
    true = sp.diff(f, x)
    if equivalent(true, ans):
        return CheckResult(True)
    return CheckResult(False, f"Your derivative is wrong: {_first_mismatch(true, ans)}.")


def check_integration(item: dict) -> CheckResult:
    f = parse(item.get("expression"))
    F = parse(item.get("answer"))
    dF = sp.diff(F, x)
    if equivalent(dF, f):
        return CheckResult(True)
    return CheckResult(
        False,
        f"Your antiderivative is wrong: differentiating it gives {sp.simplify(dF)}, "
        f"which is not the integrand {f}.",
    )


def _parse_equation(text: str) -> sp.Expr:
    if not isinstance(text, str) or text.count("=") != 1:
        raise CheckError("'equation' must contain exactly one '=' sign, e.g. 'x**2 - 5*x + 6 = 0'")
    lhs, rhs = text.split("=")
    return parse(lhs) - parse(rhs)


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) < 1e-6 * (1 + abs(a))


def equation_domain(item: dict):
    """The set where solutions count: the given interval, or all real numbers."""
    interval = item.get("interval")
    if not interval:
        return sp.S.Reals, None, None
    if not (isinstance(interval, (list, tuple)) and len(interval) == 2):
        raise CheckError("'interval' must be a list of two numbers like [\"0\", \"2*pi\"] or null")
    lo, hi = parse(interval[0], allow_x=False), parse(interval[1], allow_x=False)
    return sp.Interval(lo, hi), lo, hi


def check_equation(item: dict) -> CheckResult:
    expr = _parse_equation(item.get("equation"))
    interval = item.get("interval")
    domain, lo, hi = equation_domain(item)

    claimed_raw = item.get("answer")
    if not isinstance(claimed_raw, list):
        raise CheckError("'answer' must be a list of solutions, e.g. [\"2\", \"3\"] (empty list if none)")
    claimed = [parse(s, allow_x=False) for s in claimed_raw]

    # 1) every claimed solution must satisfy the equation and lie in the interval
    for s, raw in zip(claimed, claimed_raw):
        val = complex(s.evalf())
        if abs(val.imag) > 1e-9:
            return CheckResult(False, f"x = {raw} is not a real number.")
        if lo is not None and not (float(lo) - 1e-9 <= val.real <= float(hi) + 1e-9):
            return CheckResult(False, f"x = {raw} is outside the interval {interval}.")
        res = _num(expr, val.real)
        if res is None or abs(res) > 1e-6:
            return CheckResult(False, f"x = {raw} does not satisfy the equation.")

    # 2) no solution may be missing (when SymPy can find them all)
    true = sp.solveset(expr, x, domain)
    if isinstance(true, sp.FiniteSet) or true == sp.S.EmptySet:
        true_vals = [complex(t.evalf()) for t in true]
        missing = [t for t in true_vals if not any(_close(t, complex(c.evalf())) for c in claimed)]
        if missing:
            return CheckResult(False, f"Your answer is incomplete: you missed {len(missing)} solution(s).")
        dupes = len(claimed) - len({round(complex(c.evalf()).real, 9) for c in claimed})
        if dupes:
            return CheckResult(False, "Your answer lists the same solution more than once.")
        return CheckResult(True, details={"complete": True})
    if isinstance(true, sp.ConditionSet):
        # SymPy cannot solve it exactly: we only know the claimed solutions are valid
        if not claimed:
            return CheckResult(False, "You gave no solutions, but this could not be confirmed.")
        return CheckResult(True, details={"complete": False})
    return CheckResult(
        False,
        "This equation has infinitely many solutions; give a finite 'interval' "
        "(e.g. [\"0\", \"2*pi\"]) and list all solutions in it.",
    )


CHECKERS = {
    "differentiation": check_differentiation,
    "integration": check_integration,
    "equations": check_equation,
}


def check(topic: str, item: dict) -> CheckResult:
    """Run the right checker; turn unreadable output into feedback instead of a crash."""
    try:
        return CHECKERS[topic](item)
    except CheckError as exc:
        return CheckResult(False, f"I could not check your answer: {exc}.")
