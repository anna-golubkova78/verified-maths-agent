"""The agent loop: generate -> check -> give feedback -> retry."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .checkers import check
from .prompts import build_feedback, build_prompt
from .steps import check_steps
from .techniques import check_technique, normalise

TOPICS = {
    "differentiation": "differentiation", "derivative": "differentiation", "derivatives": "differentiation",
    "integration": "integration", "integral": "integration", "integrals": "integration",
    "equations": "equations", "equation": "equations", "solve": "equations",
}


@dataclass
class Exercise:
    topic: str
    technique: str | None
    status: str                 # "first_try", "fixed" or "rejected"
    attempts: int
    item: dict | None = None    # the final JSON from the model
    technique_ok: bool | None = None
    complete: bool | None = None  # equations: True if SymPy confirmed no solution is missing
    steps_ok: bool | None = None  # True if every step of the worked solution was checked and correct
    step_flags: list = field(default_factory=list)  # per step: True, False or None (not checkable)
    feedback_log: list[str] = field(default_factory=list)


def make_exercise(model, topic: str, technique: str | None = None, level: str = "A-level",
                  difficulty: int = 2, max_attempts: int = 3,
                  avoid: list[str] | None = None, on_step=None) -> Exercise:
    """on_step: optional function that receives progress messages (for printing)."""
    say = on_step or (lambda msg: None)
    topic = TOPICS.get(topic.lower().strip(), topic.lower().strip())
    if topic not in ("differentiation", "integration", "equations"):
        raise ValueError(f"Unknown topic '{topic}'. Use differentiation, integration or equations.")
    technique = normalise(technique)

    messages = [{"role": "user", "text": build_prompt(topic, technique, level, difficulty, avoid)}]
    log: list[str] = []
    item = None

    for attempt in range(1, max_attempts + 1):
        say(f"attempt {attempt}: asking the model...")
        start = time.time()
        raw = model.ask(messages)
        say(f"attempt {attempt}: reply after {time.time() - start:.0f}s, checking with SymPy...")
        messages.append({"role": "model", "text": raw})
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError
        except ValueError:
            feedback = "Your reply was not a single valid JSON object."
        else:
            result = check(topic, item)
            tech_ok = check_technique(topic, technique, item) if result.ok else None
            steps_ok, steps_fb, flags = (check_steps(topic, item) if result.ok and tech_ok is not False
                                         else (None, "", []))
            last = attempt == max_attempts
            if result.ok and tech_ok is not False and (steps_ok is not False or last):
                return Exercise(topic, technique,
                                "first_try" if attempt == 1 else "fixed",
                                attempt, item, tech_ok,
                                result.details.get("complete"), steps_ok, flags, log)
            if not result.ok:
                feedback = result.feedback
            elif tech_ok is False:
                feedback = (f"The answer is correct, but the question does not require {technique}. "
                            f"Write a different question that does.")
            else:
                feedback = f"The final answer is correct, but the worked solution has an error: {steps_fb}"
        say(f"attempt {attempt}: problem found -> sending feedback to the model")
        log.append(feedback)
        messages.append({"role": "user", "text": build_feedback(feedback)})

    return Exercise(topic, technique, "rejected", max_attempts, item, None, None, None, [], log)
