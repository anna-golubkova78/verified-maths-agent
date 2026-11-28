"""Web interface:  streamlit run app.py"""
import os

import streamlit as st
import sympy as sp
from dotenv import load_dotenv

from mathagent.agent import make_exercise
from mathagent.checkers import CheckError, parse
from mathagent.steps import parse_step

load_dotenv()
try:  # key from Streamlit Cloud secrets when deployed online
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
        os.environ.setdefault("GEMINI_MODEL", st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
except Exception:
    pass

from mathagent.llm import GeminiModel  # noqa: E402  (after the key is set)

TECHNIQUES = {
    "differentiation": ["any", "chain rule", "product rule", "quotient rule"],
    "integration": ["any", "substitution", "by parts"],
    "equations": ["any", "quadratic", "exponentials and logarithms", "trigonometric (in an interval)"],
}
DEFAULT_QUESTION = {
    "differentiation": "Differentiate with respect to $x$:",
    "integration": "Find the integral:",
    "equations": "Solve the equation:",
}
STATUS = {
    "first_try": "✅ Verified (correct on first try)",
    "fixed": "✅ Verified (the agent corrected its first answer)",
    "rejected": "❌ Rejected: no verified answer after 3 attempts",
}

st.set_page_config(page_title="Verified Maths Exercises", page_icon="∫")
st.title("Verified Maths Exercises")
st.caption("AI writes the exercise, computer algebra (SymPy) checks every answer before you see it.")

with st.sidebar:
    topic = st.selectbox("Topic", list(TECHNIQUES))
    technique = st.selectbox("Technique", TECHNIQUES[topic])
    level = st.selectbox("Level", ["A-level", "IGCSE"])
    difficulty = st.select_slider("Difficulty", options=[1, 2, 3], value=2)
    n = st.number_input("Number of exercises", 1, 5, 2)
    go = st.button("Generate", type="primary", use_container_width=True)


def clean_rule(text) -> str:
    """Make the rule label safe to put inside LaTeX \\text{...}."""
    text = str(text or "").replace("**", "^")
    for a, b in (("^2", "²"), ("^3", "³"), ("^-1", "⁻¹"), ("sqrt", "√"), ("*", "")):
        text = text.replace(a, b)
    for ch in "\\{}$&#%_~":
        text = text.replace(ch, "")
    return text.strip()[:40]


def tex(text, evaluate=False) -> str:
    """LaTeX for a step or answer as written by the model (not rearranged), or plain text."""
    try:
        return sp.latex(parse_step(text, evaluate=evaluate))
    except CheckError:
        return r"\text{" + clean_rule(text) + "}"


def simplified_tex(text) -> str:
    try:
        expr = parse(text)
        simpler = sp.simplify(expr)
        return sp.latex(simpler if sp.count_ops(simpler) < sp.count_ops(expr) else expr)
    except Exception:
        return tex(text)


def problem_tex(item) -> str:
    """The task as a formula: d/dx(f), the integral of f, or the equation."""
    if topic == "equations":
        lhs, _, rhs = str(item.get("equation", "")).partition("=")
        return f"{tex(lhs)} = {tex(rhs)}"
    f = tex(item.get("expression", ""))
    if topic == "differentiation":
        return rf"\frac{{d}}{{dx}}\left({f}\right)"
    return rf"\int {f}\,dx"


def solution_tex(item) -> str:
    """One chain:  problem  =(rule)=  step 1  =(rule)=  ...  = answer, one step per line."""
    relation = r"\iff" if topic == "equations" else "="
    lines = []
    for st in item.get("steps") or []:
        expr = st.get("expr", "")
        if topic == "equations":
            lhs, _, rhs = str(expr).partition("=")
            body = f"{tex(lhs)} = {tex(rhs)}"
        else:
            body = tex(expr)
        lines.append(rf"&\overset{{\text{{{clean_rule(st.get('rule'))}}}}}{{{relation}}} {body}")
    if topic == "equations":
        sols = item.get("answer") or []
        body = (r"x \in \left\{" + ", ".join(simplified_tex(a) for a in sols) + r"\right\}") if sols \
            else r"\text{no real solutions}"
        lines.append(rf"&\overset{{\text{{solve}}}}{{\Rightarrow}} {body}")
    elif not lines:
        lines.append(rf"&= {simplified_tex(item.get('answer', ''))}")
    if topic == "integration":
        lines[-1] += r" + C"
    return r"\begin{aligned}" + problem_tex(item) + " " + r" \\[4pt] ".join(lines) + r"\end{aligned}"


def show_exercise(i, ex):
    item = ex.item or {}
    with st.container(border=True):
        st.markdown(f"#### Exercise {i}")
        st.markdown(item.get("question") or DEFAULT_QUESTION[topic])
        try:
            st.latex(problem_tex(item))
        except Exception:
            st.code(str(item.get("expression") or item.get("equation")))
        if topic == "equations" and item.get("interval"):
            lo, hi = item["interval"]
            st.latex(rf"\text{{for }} {simplified_tex(lo)} \le x \le {simplified_tex(hi)}")

        st.write(STATUS[ex.status])
        if ex.status == "rejected":
            return
        with st.expander("Show solution"):
            try:
                st.latex(solution_tex(item))
            except Exception:
                st.write(item.get("steps"), item.get("answer"))
            if ex.steps_ok and all(f is True for f in ex.step_flags):
                st.caption("✓ Every step and the final answer were checked by SymPy.")
            elif ex.steps_ok is None or ex.steps_ok:
                unchecked = [str(k + 1) for k, f in enumerate(ex.step_flags) if f is None]
                note = f" Step(s) {', '.join(unchecked)} could not be checked automatically." if unchecked else ""
                st.caption("✓ Final answer checked by SymPy." + note)
            else:
                st.caption("⚠ Final answer checked by SymPy, but the worked steps contain an error.")
        if ex.feedback_log:
            with st.expander("What the checker caught"):
                for fb in ex.feedback_log:
                    st.write("•", fb)


if go:
    try:
        model = GeminiModel()
    except SystemExit as exc:
        st.error(str(exc))
        st.stop()
    asked = []
    for i in range(1, int(n) + 1):
        with st.spinner(f"Writing and checking exercise {i}..."):
            ex = make_exercise(model, topic, None if technique == "any" else technique,
                               level, difficulty, avoid=asked)
        if ex.item and ex.status != "rejected":
            asked.append(str(ex.item.get("question")))
        show_exercise(i, ex)
else:
    st.info("Choose a topic and technique on the left, then press **Generate**.")
