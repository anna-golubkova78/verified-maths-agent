"""Evaluation: generate a fixed set of exercises and measure how often the agent is correct.

    python evaluate.py            # 30 exercises (10 per topic)
    python evaluate.py --per-topic 3   # quick test run

Writes results/results.jsonl (every exercise) and results/summary.md (the table for the README).
"""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from mathagent.agent import make_exercise
from mathagent.llm import GeminiModel

PLAN = {
    "differentiation": ["chain rule", "product rule", "quotient rule", None],
    "integration": ["substitution", "by parts", None],
    "equations": ["quadratic", "exponentials and logarithms", "trigonometric (in an interval)"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-topic", type=int, default=10)
    p.add_argument("--pause", type=float, default=6.0,
                   help="seconds between API calls (free tier allows about 10 per minute)")
    args = p.parse_args()

    load_dotenv()
    model = GeminiModel(pause=args.pause)
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    with open(out / "results.jsonl", "w") as f:
        for topic, techniques in PLAN.items():
            asked: list[str] = []
            for i in range(args.per_topic):
                technique = techniques[i % len(techniques)]
                difficulty = 1 + i % 3
                ex = make_exercise(model, topic, technique, difficulty=difficulty, avoid=asked)
                if ex.item and ex.status != "rejected":
                    asked.append(str(ex.item.get("question")))
                row = asdict(ex) | {"difficulty": difficulty}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                print(f"{topic:16} {str(technique):32} -> {ex.status} ({ex.attempts} attempt(s))")

    summary = make_summary(rows, model.calls)
    (out / "summary.md").write_text(summary)
    print("\n" + summary)


def make_summary(rows: list[dict], api_calls: int) -> str:
    lines = ["| Topic | Exercises | Correct on 1st try | Fixed by agent | Rejected |",
             "|---|---|---|---|---|"]
    total = Counter()
    for topic in PLAN:
        c = Counter(r["status"] for r in rows if r["topic"] == topic)
        n = sum(c.values())
        total.update(c)
        lines.append(f"| {topic} | {n} | {c['first_try']} | {c['fixed']} | {c['rejected']} |")
    n = sum(total.values())
    lines.append(f"| **Total** | **{n}** | **{total['first_try']}** | **{total['fixed']}** | **{total['rejected']}** |")

    usable = total["first_try"] + total["fixed"]
    errors = sum(1 for r in rows if r["status"] != "first_try")
    tech = [r for r in rows if r["technique_ok"] is not None]
    lines += [
        "",
        f"- Usable exercises: {usable}/{n} ({usable / n:.0%})" if n else "",
        f"- Model output needed a correction (wrong answer, unreadable or wrong technique): {errors}/{n}",
        f"- Technique rule confirmed on {sum(r['technique_ok'] for r in tech)}/{len(tech)} checked exercises",
        f"- Worked solutions with every step verified: "
        f"{sum(1 for r in rows if r.get('steps_ok') and all(f is True for f in r.get('step_flags', [])))}/{n}",
        f"- API calls: {api_calls}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
