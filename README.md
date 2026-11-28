# Verified Maths Exercise Agent

An AI agent that writes A-level / IGCSE maths exercises and **checks every answer with computer algebra (SymPy)** before a student sees it. If an answer is wrong, the agent gets told what is wrong and tries again.

I tutor maths, and language models often make small mistakes in worked answers. This project tests whether a simple generate → check → retry loop can make AI-generated exercises reliable enough to give to students.

## How it works

```
student request (topic, technique, level, difficulty)
        │
        ▼
 1. Gemini writes a question + answer as JSON
        │
        ▼
 2. SymPy checks the answer  ──── correct? ──► 4. exercise is kept
        │ wrong / unreadable / wrong technique
        ▼
 3. feedback goes back to the model ("at x = 1.3 your derivative gives 3.9,
    the correct value is 4.2") → back to step 1, at most 3 attempts
```

**How answers are checked**

| Topic | Check |
|---|---|
| Differentiation | SymPy differentiates the function and compares with the model's answer |
| Integration | SymPy differentiates the model's antiderivative and compares with the integrand |
| Equations | every claimed solution is substituted back; SymPy solves the equation to find missing solutions |

Comparisons are symbolic first, then numeric at several random points (to accept equivalent forms like `ln(x²)` and `2 ln(x)`). The feedback never reveals the correct answer, so the model has to fix its own mistake.

**Worked solutions, checked step by step.** The model also writes a worked solution as one chain,
e.g. d/dx(3x+1)⁴ =(chain rule)= 4(3x+1)³·d/dx(3x+1) =(simplify)= 12(3x+1)³, with the rule used above each "=".
Every step is checked too: for derivatives each step must equal f′(x), for integrals each step must differentiate back
to the integrand (substitution steps in u are converted back to x), and for equations each step must keep exactly the
same solutions. A wrong step is sent back to the model like a wrong answer.

**Technique check.** A student can ask for a specific technique (chain rule, product rule, quotient rule, substitution, integration by parts). Simple rules check that the question really needs it, e.g. for substitution: is there an inner function g(x) such that the integrand becomes a function of u = g(x) only?

## Results

Two small evaluation runs on 28 Nov 2026, each 9 exercises (3 per topic, mixed techniques and difficulty), model
`gemini-3.5-flash-lite` (the larger Gemini models were overloaded that day).

**Run 2 (with step-by-step checking):**

| Topic | Exercises | Correct on 1st try | Fixed by agent | Rejected |
|---|---|---|---|---|
| Differentiation | 3 | 3 | 0 | 0 |
| Integration | 3 | 2 | 1 | 0 |
| Equations | 3 | 3 | 0 | 0 |
| **Total** | **9** | **8** | **1** | **0** |

- All 9 final answers verified; all 9 worked solutions verified step by step (7 during the run; the other 2 used a
  "let u = …" substitution inside a derivative or an equation, which the checker supported only after an update the
  same evening; they were re-checked from the saved output in `results/`).
- The one correction: a request for integration by parts first produced a question that did not need by parts.

**Errors caught across both runs:**
- **Wrong solution:** for 2 sin²x + cos x − 1 = 0 on [0, 2π] the model first gave x = π/3, which does not satisfy
  the equation. After the feedback it returned the correct set {0, 2π/3, 4π/3, 2π}.
- **Wrong technique:** twice, a "by parts" request produced a question that could be solved without it.
- **Observed weakness:** answers are correct but not always simplified (e.g. `log(3)/log(3)` instead of `1`);
  the web interface simplifies them for display.

The samples are small; the next step is a larger run (`python evaluate.py`, 30 exercises) and comparing models.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your free Gemini API key in .env
python check_api.py           # shows which Gemini models respond right now

streamlit run app.py          # web interface in your browser
python run.py --topic integration --technique substitution -n 3
python run.py --topic equations --level IGCSE --difficulty 1
python evaluate.py --per-topic 3   # quick evaluation (9 exercises); without the option: 30
python -m pytest              # offline tests of the checkers and the agent loop
```

## Limitations and next steps

- Only topics with a checkable answer: proofs, word problems and graph sketching are out of scope.
- The checker confirms the *answer*; it does not check that the question text matches the expression, or that the answer is fully simplified.
- Technique rules are heuristics and exist for five techniques so far.
- Next: more topics (partial fractions, differential equations, binomial expansion), mark schemes with method marks, and a simple web interface for students.

## About this project

Built with an AI coding assistant (Claude). I ran the evaluation and checked the results myself.
