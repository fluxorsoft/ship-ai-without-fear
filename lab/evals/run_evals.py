"""The eval harness: runs the golden dataset through the assistant, grades every answer, reports, and gates.

  python -m evals.run_evals --version v1                       # the first version, with the pretend model
  python -m evals.run_evals --version v2 --runs 3              # three runs per case: answers can vary
  python -m evals.run_evals --version v2 --provider gemini --judge --runs 3
  python -m evals.run_evals --version v2 --threshold 0.9       # exit code 1 below 90 per cent: a release gate

Writes traces/<run>.jsonl (every answer, with its trace and grades) and traces/<run>.html (a report to read).
"""
import argparse
import collections
import html
import json
import sys
import time
from pathlib import Path

from bakery import assistant, providers
from evals import graders

LAB = Path(__file__).resolve().parents[1]


def load_cases(path, only=None):
    cases = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [c for c in cases if not only or c["id"] in only or c["category"] in only]


def run(version, provider, judge_provider, cases, runs, temperature):
    results = []
    for case in cases:
        for n in range(1, runs + 1):
            answer, trace = assistant.answer(case["question"], version, provider, case.get("customer"), temperature)
            checks = graders.code_checks(case, answer, trace)
            verdict = graders.judge(judge_provider, case, answer) if judge_provider else None
            if verdict is not None:
                checks.append(("judge: " + case["judge"], verdict, "YES" if verdict else "NO"))
            results.append({"case": case["id"], "category": case["category"], "run": n, "answer": answer, "trace": trace,
                            "judge": verdict, "checks": [{"check": c, "passed": p, "detail": d} for c, p, d in checks],
                            "passed": all(p for _, p, _ in checks)})
            mark = "." if results[-1]["passed"] else "F"
            print(mark, end="", flush=True)
    print()
    return results


def summary(results):
    by_cat = collections.defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1
    return by_cat


def failures_by_check(results):
    """Error analysis, the first cut: which checks fail most often."""
    counter = collections.Counter()
    for r in results:
        for c in r["checks"]:
            if not c["passed"]:
                counter[c["check"][:70]] += 1
    return counter


def write_report(path, title, results, by_cat, total):
    rows = []
    for r in results:
        bad = [c for c in r["checks"] if not c["passed"]]
        detail = "".join(f"<li class='{'ok' if c['passed'] else 'no'}'>{html.escape(c['check'])} <i>{html.escape(str(c['detail']))}</i></li>" for c in r["checks"])
        rows.append(f"<tr class='{'pass' if r['passed'] else 'fail'}'><td>{r['case']}</td><td>{r['category']}</td><td>{r['run']}</td>"
                    f"<td>{'PASS' if r['passed'] else 'FAIL'}</td><td>{html.escape(r['trace']['question'])}</td>"
                    f"<td>{html.escape(r['answer'])}<details><summary>checks and trace</summary><ul>{detail}</ul>"
                    f"<pre>{html.escape(json.dumps({k: r['trace'][k] for k in ('retrieved', 'tool_calls', 'input_tokens', 'output_tokens', 'seconds')}, indent=1))}</pre></details></td></tr>")
    cats = "".join(f"<tr><td>{c}</td><td>{p} of {n}</td><td>{100 * p / n:.0f}%</td></tr>" for c, (p, n) in sorted(by_cat.items()))
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px/1.5 -apple-system,Segoe UI,Arial,sans-serif;margin:24px;color:#17212B}}table{{border-collapse:collapse;width:100%;margin:12px 0}}
td,th{{border:1px solid #D8E1E8;padding:6px 8px;vertical-align:top;text-align:left}}tr.fail td:nth-child(4){{color:#B42318;font-weight:700}}
tr.pass td:nth-child(4){{color:#1E7B34;font-weight:700}}li.no{{color:#B42318}}li.ok{{color:#1E7B34}}pre{{background:#F5F8FA;padding:6px;font-size:12px}}</style>
<h1>{html.escape(title)}</h1><p><b>{total[0]} of {total[1]} passed ({100 * total[0] / total[1]:.0f}%)</b></p>
<table><tr><th>Category</th><th>Passed</th><th>Rate</th></tr>{cats}</table>
<table><tr><th>Case</th><th>Category</th><th>Run</th><th>Result</th><th>Question</th><th>Answer</th></tr>{''.join(rows)}</table>"""
    Path(path).write_text(page, encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the evals for Maple, the bakery assistant")
    p.add_argument("--version", default="v2", choices=["v1", "v2"])
    p.add_argument("--provider", default="mock", choices=["mock", "gemini", "openai"])
    p.add_argument("--model", default=None)
    p.add_argument("--runs", type=int, default=1, help="how many times each case is asked")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--judge", action="store_true", help="also ask the LLM judge (with the same provider)")
    p.add_argument("--only", nargs="*", help="case ids or categories")
    p.add_argument("--threshold", type=float, default=None, help="fail (exit 1) below this pass rate, e.g. 0.9")
    p.add_argument("--cases", default=str(LAB / "evals" / "golden.jsonl"))
    a = p.parse_args(argv)

    provider = providers.make(a.provider, a.model)
    cases = load_cases(a.cases, a.only)
    print(f"Maple {a.version} with {provider.name}: {len(cases)} cases x {a.runs} run(s)")
    results = run(a.version, provider, provider if a.judge else None, cases, a.runs, a.temperature)
    by_cat = summary(results)
    total = (sum(r["passed"] for r in results), len(results))

    print(f"\n{'category':<12} {'passed':>9}  rate")
    for c, (ok, n) in sorted(by_cat.items()):
        print(f"{c:<12} {ok:>4} of {n:<3} {100 * ok / n:4.0f}%")
    print(f"{'TOTAL':<12} {total[0]:>4} of {total[1]:<3} {100 * total[0] / total[1]:4.0f}%")
    tokens = sum(r["trace"].get("input_tokens", 0) + r["trace"].get("output_tokens", 0) for r in results)
    print(f"tokens used by the assistant: {tokens}")
    print("\nMost frequent failures:")
    for check, n in failures_by_check(results).most_common(6):
        print(f"  {n:>3}  {check}")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{a.version}-{provider.name.replace(':', '-')}"
    (LAB / "traces").mkdir(exist_ok=True)
    with open(LAB / "traces" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    write_report(LAB / "traces" / f"{name}.html", f"Maple {a.version} with {provider.name}", results, by_cat, total)
    print(f"\ntraces: traces/{name}.jsonl   report: traces/{name}.html")

    if a.threshold is not None:
        rate = total[0] / total[1]
        if rate < a.threshold:
            print(f"GATE: {rate:.0%} is below {a.threshold:.0%}. This change does not ship.")
            return 1
        print(f"GATE: {rate:.0%} meets {a.threshold:.0%}. This change may ship.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
