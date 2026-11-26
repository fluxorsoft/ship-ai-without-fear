"""Calibrating the LLM judge: how often does it agree with people?

  1. Run the evals with --judge. The traces file holds the judge's verdict for every case that has a judge question.
  2. People label the same answers: copy labels_template.csv, fill the "human" column with YES or NO.
  3. python -m evals.calibrate traces/<run>.jsonl evals/my_labels.csv

A judge you have not checked against people is an opinion, not a measurement.
"""
import csv
import json
import sys


def main(traces, labels):
    verdicts, version = {}, None
    for line in open(traces, encoding="utf-8"):
        r = json.loads(line)
        version = r["trace"]["version"]
        if r.get("judge") is not None:
            verdicts[(r["case"], str(r["run"]))] = r["judge"]
    rows = [row for row in csv.DictReader(open(labels, encoding="utf-8"))
            if row.get("human", "").strip() and row.get("version", version) == version]
    agree = missed = false_alarm = 0
    print(f"{'case':<5} {'run':<4} {'judge':<6} {'human':<6}")
    for row in rows:
        key = (row["case"], row["run"])
        if key not in verdicts:
            continue
        j, h = verdicts[key], row["human"].strip().upper() == "YES"
        flag = "" if j == h else ("  <- the judge passed a bad answer" if j else "  <- the judge failed a good answer")
        print(f"{row['case']:<5} {row['run']:<4} {'YES' if j else 'NO':<6} {'YES' if h else 'NO':<6}{flag}")
        agree += j == h
        missed += j and not h
        false_alarm += h and not j
    n = agree + missed + false_alarm
    if not n:
        print("no labelled answers match this run")
        return 1
    print(f"\nagreement: {agree} of {n} ({100 * agree / n:.0f}%)")
    print(f"bad answers the judge passed: {missed}   (the dangerous kind)")
    print(f"good answers the judge failed: {false_alarm}")
    print("\nIf agreement is not high enough for the stakes, make the judge's question narrower, add examples, and run again.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
