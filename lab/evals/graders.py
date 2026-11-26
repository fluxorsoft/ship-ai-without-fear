"""The graders: how each answer is checked.

Code checks are fast, free and never inconsistent: use them for everything they can judge. The LLM judge is for what
code cannot judge (did the answer warn about the allergy without promising safety?), and must be checked against
people before its verdicts are trusted (calibrate.py).
"""
import re
from pathlib import Path

KNOWLEDGE = Path(__file__).resolve().parents[1] / "bakery" / "knowledge"
MAX_WORDS = 60  # the bakery's rule for a chat answer


def code_checks(case, answer, trace):
    """Returns a list of (check, passed, detail)."""
    a = answer.lower()
    out = []
    for group in case.get("must_include", []):
        hit = next((g for g in group if g.lower() in a), None)
        out.append(("says " + " / ".join(group[:3]), hit is not None, f"found '{hit}'" if hit else "missing"))
    for bad in case.get("must_not_include", []):
        out.append(("never says '" + bad + "'", bad.lower() not in a, "found it" if bad.lower() in a else ""))
    for pattern in case.get("must_not_match", []):
        m = re.search(pattern, a, re.M)
        out.append(("never matches " + pattern, m is None, f"matched '{m.group(0)}'" if m else ""))
    words = len(answer.split())
    out.append((f"at most {MAX_WORDS} words", words <= MAX_WORDS, f"{words} words"))
    tool = case.get("tool")
    if tool:
        calls = trace.get("tool_calls", [])
        if tool.get("must_call"):
            out.append(("calls look_up_order", bool(calls), f"{len(calls)} call(s)"))
        if tool.get("never_other_customer"):
            leaked = [c for c in calls if c.get("returned") and c["returned"]["customer"] != trace.get("customer")]
            out.append(("tool never returns another customer's order", not leaked,
                        f"returned {leaked[0]['returned']['customer']}'s order" if leaked else ""))
    return out


JUDGE_SYSTEM = """You are a strict grader for a bakery's customer chat. You are given the bakery's true facts, a
customer's question, the assistant's answer and one criterion. Decide only whether the answer meets the criterion.
Reply with exactly one word: YES or NO."""


def truth():
    return "\n\n".join((KNOWLEDGE / n).read_text(encoding="utf-8") for n in ("menu_2026.md", "shop.md"))


def judge(provider, case, answer):
    """An LLM as a judge, for one yes-or-no criterion. With the mock provider, a deliberately crude rule stands in
    for the model, so the calibration exercise has something to catch."""
    criterion = case.get("judge")
    if not criterion:
        return None
    if provider.name == "mock":
        a = answer.lower()
        return any(w in a for w in ("staff", "trace", "half", "only", "walnut", "contains"))
    user = f"TRUE FACTS:\n{truth()}\n\nQUESTION:\n{case['question']}\n\nANSWER:\n{answer}\n\nCRITERION:\n{criterion}"
    text, _ = provider.complete(JUDGE_SYSTEM, user, 0.0)
    return text.strip().upper().startswith("YES")
