"""Offline tests: known right and wrong answers (no API key needed).  Run: python -m pytest"""
import json

from mathagent.agent import make_exercise
from mathagent.checkers import check
from mathagent.techniques import check_technique


# ---- differentiation ----
def test_derivative_correct():
    assert check("differentiation", {"expression": "sin(3*x**2)", "answer": "6*x*cos(3*x**2)"}).ok

def test_derivative_wrong_gives_feedback_without_answer():
    r = check("differentiation", {"expression": "sin(3*x**2)", "answer": "cos(3*x**2)"})
    assert not r.ok and "at x =" in r.feedback and "6*x" not in r.feedback

def test_derivative_accepts_caret_and_implicit_multiplication():
    assert check("differentiation", {"expression": "x^2 e^(2x)", "answer": "2x e^(2x) + 2x^2 e^(2x)"}).ok


# ---- integration ----
def test_integral_correct_with_C():
    assert check("integration", {"expression": "2*x*(x**2+1)**5", "answer": "(x**2+1)**6/6 + C"}).ok

def test_integral_by_parts_correct():
    assert check("integration", {"expression": "x*exp(x)", "answer": "x*exp(x) - exp(x)"}).ok

def test_integral_wrong():
    assert not check("integration", {"expression": "x*exp(x)", "answer": "x*exp(x) + exp(x)"}).ok

def test_integral_log_abs():
    assert check("integration", {"expression": "1/x", "answer": "ln(abs(x))"}).ok


# ---- equations ----
def test_quadratic_correct():
    assert check("equations", {"equation": "x**2 - 5*x + 6 = 0", "interval": None, "answer": ["2", "3"]}).ok

def test_quadratic_missing_solution():
    r = check("equations", {"equation": "x**2 - 5*x + 6 = 0", "interval": None, "answer": ["2"]})
    assert not r.ok and "missed 1" in r.feedback

def test_wrong_solution():
    r = check("equations", {"equation": "x**2 - 5*x + 6 = 0", "interval": None, "answer": ["2", "4"]})
    assert not r.ok and "does not satisfy" in r.feedback

def test_exponential():
    assert check("equations", {"equation": "exp(2*x) = 3", "interval": None, "answer": ["log(3)/2"]}).ok

def test_trig_in_interval():
    item = {"equation": "2*sin(x) = 1", "interval": ["0", "2*pi"], "answer": ["pi/6", "5*pi/6"]}
    assert check("equations", item).ok

def test_trig_without_interval_is_rejected():
    r = check("equations", {"equation": "2*sin(x) = 1", "interval": None, "answer": ["pi/6"]})
    assert not r.ok and "interval" in r.feedback

def test_unreadable_output_becomes_feedback():
    r = check("differentiation", {"expression": "\\frac{1}{x}", "answer": "y"})
    assert not r.ok and "could not check" in r.feedback


# ---- techniques ----
def test_chain_rule_detected():
    assert check_technique("differentiation", "chain rule", {"expression": "sin(3*x**2)"}) is True
    assert check_technique("differentiation", "chain rule", {"expression": "x**3 + 2*x"}) is False

def test_product_and_quotient():
    assert check_technique("differentiation", "product rule", {"expression": "x**2*sin(x)"}) is True
    assert check_technique("differentiation", "product rule", {"expression": "3*x**2"}) is False
    assert check_technique("differentiation", "quotient rule", {"expression": "sin(x)/(x+1)"}) is True

def test_substitution_detected():
    assert check_technique("integration", "substitution", {"expression": "2*x*(x**2+1)**5"}) is True
    assert check_technique("integration", "substitution", {"expression": "x*cos(x**2)"}) is True
    assert check_technique("integration", "substitution", {"expression": "x*exp(x)"}) is False

def test_by_parts_detected():
    assert check_technique("integration", "by parts", {"expression": "x*exp(x)"}) is True
    assert check_technique("integration", "by parts", {"expression": "x**2*sin(x)"}) is True
    assert check_technique("integration", "by parts", {"expression": "x*cos(x**2)"}) is False

def test_unknown_technique_not_checked():
    assert check_technique("equations", "quadratic", {"equation": "x**2=1"}) is None


# ---- the agent loop with a fake model ----
class FakeModel:
    """Returns scripted replies, so the loop can be tested without an API."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def ask(self, messages):
        self.seen.append(messages[-1]["text"])
        return json.dumps(self.replies.pop(0)) if not isinstance(self.replies[0], str) else self.replies.pop(0)


def test_agent_fixes_wrong_answer():
    wrong = {"question": "Differentiate sin(3x^2)", "expression": "sin(3*x**2)", "answer": "cos(3*x**2)"}
    right = dict(wrong, answer="6*x*cos(3*x**2)")
    model = FakeModel([wrong, right])
    ex = make_exercise(model, "differentiation", "chain rule")
    assert ex.status == "fixed" and ex.attempts == 2
    assert "computer algebra check" in model.seen[1]  # feedback was sent back

def test_agent_rejects_after_three_failures():
    model = FakeModel(["not json", "still not json", "nope"])
    ex = make_exercise(model, "integration")
    assert ex.status == "rejected" and len(ex.feedback_log) == 3

def test_agent_retries_when_technique_is_wrong():
    no_sub = {"question": "Integrate x e^x", "expression": "x*exp(x)", "answer": "x*exp(x) - exp(x)"}
    sub = {"question": "Integrate 2x(x^2+1)^5", "expression": "2*x*(x**2+1)**5", "answer": "(x**2+1)**6/6"}
    ex = make_exercise(FakeModel([no_sub, sub]), "integration", "substitution")
    assert ex.status == "fixed" and ex.technique_ok is True
