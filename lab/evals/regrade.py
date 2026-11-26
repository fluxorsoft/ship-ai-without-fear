"""Re-mark stored answers with the current exam, without asking the model again: free, and instant.

  python -m evals.regrade traces/<run>.jsonl

Use it after you change golden.jsonl (a check that was too narrow, or too loose) to see what the same answers would
score now. Code checks are re-run; the judge's stored verdicts are kept as they were.
"""
import collections
import json
import sys
from pathlib import Path

from evals import graders

LAB = Path(__file__).resolve().parents[1]


def main(path):
    cases = {c["id"]: c for c in map(json.loads, (LAB / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()) if c}
    before, after, changed = collections.Counter(), collections.Counter(), []
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        checks = graders.code_checks(cases[r["case"]], r["answer"], r["trace"])
        passed = all(p for _, p, _ in checks) and r.get("judge") is not False
        before[r["passed"]] += 1
        after[passed] += 1
        if passed != r["passed"]:
            changed.append((r["case"], r["run"], "now passes" if passed else "now fails"))
    n = len(rows)
    print(f"stored marks: {before[True]} of {n} ({100 * before[True] / n:.0f}%)")
    print(f"with the current exam: {after[True]} of {n} ({100 * after[True] / n:.0f}%)")
    for case, run, what in changed:
        print(f"  {case} run {run}: {what}")


if __name__ == "__main__":
    main(sys.argv[1])
