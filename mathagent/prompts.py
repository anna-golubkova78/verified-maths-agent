"""The instructions sent to the language model."""

STEP = '{"rule": "<rule used>", "expr": "<expression after this step>"}'
FORMATS = {
    "differentiation": (
        '{"question": "<instruction>", '
        '"expression": "<the function f(x) to differentiate>", '
        f'"steps": [{STEP}, ...], '
        '"answer": "<f\'(x)>"}'
    ),
    "integration": (
        '{"question": "<instruction>", '
        '"expression": "<the integrand f(x)>", '
        '"substitution": "u = <expression in x>" or null, '
        f'"steps": [{STEP}, ...], '
        '"answer": "<an antiderivative F(x), without + C>"}'
    ),
    "equations": (
        '{"question": "<instruction>", '
        '"equation": "<left side> = <right side>", '
        '"interval": ["<lower bound>", "<upper bound>"] or null, '
        f'"steps": [{STEP}, ...], '
        '"answer": ["<solution 1>", "<solution 2>", ...]}'
    ),
}

RULES = """Rules:
- "question": a short instruction in words, as in an exam paper (e.g. "Differentiate with respect to $x$:").
  Write any maths inside it in LaTeX between $ signs. Do not repeat the full function or equation; it is shown separately.
- "steps": a worked solution of 2 to 5 steps, read as one chain of equalities. Each "expr" is the WHOLE expression
  after that step (SymPy syntax), and "rule" is a short plain-text label of what was used, at most 4 words
  (e.g. "chain rule", "power rule", "let u = 2x+1", "integrate", "factorise", "cos²x = 1 − sin²x").
  * differentiation: the chain starts after d/dx of f(x); you may write Derivative(g, x) for parts not yet differentiated.
  * integration: you may write Integral(g, x); with a substitution set "substitution" and write steps in u,
    the last step back in x.
  * equations: every step is an equation "left = right" with exactly the same solutions as the original;
    do not put the final list of solutions in the steps.
  The last step must equal the answer.
- Write every expression in Python/SymPy syntax with x as the only variable:
  ** for powers, * for multiplication, exp(), log() for the natural log, sqrt(), sin(), cos(), tan(), pi.
- No LaTeX, no units, no '+ C'.
- For equations: list ALL real solutions as exact values (e.g. "log(3)/2", "pi/6").
  Trigonometric equations must have a finite interval in radians, e.g. ["0", "2*pi"]; otherwise use null.
- Return only the JSON object, nothing else."""


def build_prompt(topic: str, technique: str | None, level: str, difficulty: int,
                 avoid: list[str] | None = None) -> str:
    technique_line = (f"The question must require this technique: {technique}.\n"
                      if technique else "")
    avoid_line = ""
    if avoid:
        avoid_line = "Make it clearly different from these earlier questions:\n" + \
            "\n".join(f"- {q}" for q in avoid[-6:]) + "\n"
    return (
        f"You write maths exercises for {level} students.\n"
        f"Topic: {topic}.\n{technique_line}"
        f"Difficulty: {difficulty} on a scale of 1 (easy) to 3 (hard exam question).\n"
        f"{avoid_line}"
        f"Return JSON in exactly this format:\n{FORMATS[topic]}\n\n{RULES}"
    )


def build_feedback(feedback: str) -> str:
    return (f"A computer algebra check found a problem: {feedback}\n"
            "Fix the exercise and return the corrected JSON in the same format.")
