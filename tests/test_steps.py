"""Offline tests for checking worked solutions step by step."""
import json

from mathagent.agent import make_exercise
from mathagent.steps import check_steps


def test_differentiation_steps_correct():
    item = {"expression": "(3*x + 1)**4", "answer": "12*(3*x+1)**3", "steps": [
        {"rule": "chain rule", "expr": "4*(3*x + 1)**3 * Derivative(3*x + 1, x)"},
        {"rule": "simplify", "expr": "12*(3*x + 1)**3"}]}
    ok, fb, flags = check_steps("differentiation", item)
    assert ok is True and flags == [True, True]


def test_differentiation_wrong_step_found():
    item = {"expression": "(3*x + 1)**4", "answer": "12*(3*x+1)**3", "steps": [
        {"rule": "chain rule", "expr": "4*(3*x + 1)**3"},           # forgot the inner derivative
        {"rule": "simplify", "expr": "12*(3*x + 1)**3"}]}
    ok, fb, flags = check_steps("differentiation", item)
    assert ok is False and "Step 1" in fb


def test_integration_substitution_steps():
    item = {"expression": "2*x*cos(x**2)", "substitution": "u = x**2", "answer": "sin(x**2)", "steps": [
        {"rule": "let u = x^2", "expr": "Integral(cos(u), u)"},
        {"rule": "integrate", "expr": "sin(u)"},
        {"rule": "back to x", "expr": "sin(x**2)"}]}
    ok, fb, flags = check_steps("integration", item)
    assert ok is True and flags == [True, True, True]


def test_integration_by_parts_steps():
    item = {"expression": "x*exp(x)", "answer": "x*exp(x) - exp(x)", "steps": [
        {"rule": "by parts", "expr": "x*exp(x) - Integral(exp(x), x)"},
        {"rule": "integrate", "expr": "x*exp(x) - exp(x)"}]}
    assert check_steps("integration", item)[0] is True


def test_equation_steps():
    item = {"equation": "2*sin(x)**2 + cos(x) - 1 = 0", "interval": ["0", "2*pi"],
            "answer": ["0", "2*pi/3", "4*pi/3", "2*pi"], "steps": [
                {"rule": "sin²x = 1 − cos²x", "expr": "2*cos(x)**2 - cos(x) - 1 = 0"},
                {"rule": "factorise", "expr": "(2*cos(x) + 1)*(cos(x) - 1) = 0"}]}
    ok, fb, flags = check_steps("equations", item)
    assert ok is True and flags == [True, True]


def test_equation_wrong_factorisation():
    item = {"equation": "x**2 - 5*x + 6 = 0", "interval": None, "answer": ["2", "3"], "steps": [
        {"rule": "factorise", "expr": "(x - 1)*(x - 6) = 0"}]}
    assert check_steps("equations", item)[0] is False


def test_no_steps_is_not_an_error():
    assert check_steps("integration", {"expression": "x", "answer": "x**2/2"})[0] is None


class Fake:
    def __init__(self, replies):
        self.replies = list(replies)

    def ask(self, messages):
        return json.dumps(self.replies.pop(0))


def test_agent_fixes_a_wrong_step():
    base = {"question": "Differentiate:", "expression": "(3*x+1)**4", "answer": "12*(3*x+1)**3"}
    bad = dict(base, steps=[{"rule": "chain rule", "expr": "4*(3*x+1)**3"}, {"rule": "simplify", "expr": "12*(3*x+1)**3"}])
    good = dict(base, steps=[{"rule": "chain rule", "expr": "4*(3*x+1)**3*3"}, {"rule": "simplify", "expr": "12*(3*x+1)**3"}])
    ex = make_exercise(Fake([bad, good]), "differentiation", "chain rule")
    assert ex.status == "fixed" and ex.steps_ok is True and "worked solution" in ex.feedback_log[0]


def test_substitution_inside_derivative_and_equation():
    d = {"expression": "(2*x + 1)**3", "answer": "6*(2*x+1)**2", "steps": [
        {"rule": "let u = 2*x + 1", "expr": "Derivative(u**3, x)"},
        {"rule": "chain rule", "expr": "3*u**2 * Derivative(2*x + 1, x)"},
        {"rule": "simplify", "expr": "6*(2*x + 1)**2"}]}
    assert check_steps("differentiation", d)[2] == [True, True, True]
    e = {"equation": "exp(2*x) - 5*exp(x) + 6 = 0", "interval": None, "answer": ["log(2)", "log(3)"], "steps": [
        {"rule": "let u = exp(x)", "expr": "u**2 - 5*u + 6 = 0"},
        {"rule": "factorise", "expr": "(u - 2)*(u - 3) = 0"},
        {"rule": "take logs", "expr": "x = log(2) | x = log(3)"}]}
    assert check_steps("equations", e)[2] == [True, True, True]
    e["steps"][-1]["expr"] = "x = log(2) or x = log(5)"
    assert check_steps("equations", e)[0] is False
