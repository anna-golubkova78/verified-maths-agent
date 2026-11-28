"""Generate checked exercises from the command line.

Example:
    python run.py --topic integration --technique substitution -n 3
"""
import argparse

from dotenv import load_dotenv

from mathagent.agent import make_exercise
from mathagent.llm import GeminiModel

LABEL = {"first_try": "correct on first try", "fixed": "corrected by the agent", "rejected": "REJECTED"}


def main():
    p = argparse.ArgumentParser(description="AI maths exercises with every answer checked by SymPy.")
    p.add_argument("--topic", required=True, help="differentiation, integration or equations")
    p.add_argument("--technique", default=None,
                   help="e.g. 'chain rule', 'product rule', 'quotient rule', 'substitution', 'by parts'")
    p.add_argument("--level", default="A-level", help="e.g. IGCSE or A-level")
    p.add_argument("--difficulty", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("-n", type=int, default=1, help="number of exercises")
    args = p.parse_args()

    load_dotenv()
    model = GeminiModel()
    asked: list[str] = []
    for i in range(1, args.n + 1):
        print(f"\nExercise {i}:")
        ex = make_exercise(model, args.topic, args.technique, args.level, args.difficulty,
                           avoid=asked, on_step=lambda msg: print("  " + msg, flush=True))
        print(f"\n--- Exercise {i} ({LABEL[ex.status]}, {ex.attempts} attempt(s)) ---")
        if ex.item:
            print("Question:", ex.item.get("question"))
            if ex.status != "rejected":
                for st in ex.item.get("steps") or []:
                    print(f"   = [{st.get('rule')}]  {st.get('expr')}")
                print("Answer:  ", ex.item.get("answer"))
                if ex.steps_ok is not None:
                    print("Steps:   ", "all checked by SymPy" if ex.steps_ok else "NOT all correct")
                asked.append(str(ex.item.get("question")))
        for fb in ex.feedback_log:
            print("  checker said:", fb)


if __name__ == "__main__":
    main()
