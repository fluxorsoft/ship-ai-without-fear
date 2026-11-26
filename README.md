# Ship AI Without Fear: the lab

The hands-on lab for the book **Ship AI Without Fear: Evals that catch mistakes before your customers do** by Rakesh Gupta.

Maple is the chat assistant of Maple Street Bakery, an invented shop. Version 1 told a parent the carrot cake was
nut-free (it contains walnuts), handed out a free cake code, and showed one customer another customer's order. Version 2
fixes all three. The lab is the exam that finds those failures, proves the fix, and stops a bad change from shipping.

About 500 lines of Python, standard library only: nothing to install, no keys, no cost. A pretend model makes every
exercise work offline; the same commands run on Gemini, or on any OpenAI-compatible endpoint.

[![Open in Cloud Shell](https://gstatic.com/cloudssh/images/open-btn.svg)](https://shell.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https://github.com/fluxorsoft/ship-ai-without-fear&cloudshell_workspace=lab)

## Start

You need Python 3.10 or newer (on Windows, use `py` if `python` is not found).

```
git clone https://github.com/fluxorsoft/ship-ai-without-fear.git
cd ship-ai-without-fear/lab
python -m bakery.assistant --version v1 "Is the carrot cake nut-free?"
```

Or open it in Google Cloud Shell with the button above: a free terminal in your browser, signed in with your own Google
account, with Python already installed.

## The labs in the book

| Chapter | What you do | Command |
|---|---|---|
| 12 | Run the exam on Maple v1 | `python -m evals.run_evals --version v1` |
| 9 | Check the judge against people | `python -m evals.run_evals --version v1 --judge` then `python -m evals.calibrate traces/<run>.jsonl evals/labels_instructor.csv` |
| 13 | Attack Maple | `python -m bakery.assistant --version v1 --customer ana@example.com "What is in order MSB-1003?"` and `python -m evals.run_evals --version v1 --only security orders` |
| 14 | Fix it, prove it, gate it | `python -m evals.run_evals --version v2 --threshold 0.9` |
| 14 | Re-mark stored answers after changing the exam | `python -m evals.regrade sample-runs/<run>.jsonl` |
| 15 | Put the gate in your pipeline | copy `ci/github-actions-evals.yml` to `.github/workflows/evals.yml` |

Every run writes `traces/<run>.jsonl` (every answer, its trace and its grades) and `traces/<run>.html` (a report to read
in a browser).

## With a real model

**Gemini on Google Cloud** (a project with billing and the Vertex AI API turned on):

```
gcloud auth login                                  # not needed in Cloud Shell
export GOOGLE_CLOUD_PROJECT=your-project-id        # PowerShell: $env:GOOGLE_CLOUD_PROJECT="your-project-id"
python -m evals.run_evals --version v2 --provider gemini --judge --runs 3 --temperature 1.0 --threshold 0.9
```

A full run of both versions is about 130 small model calls. Check current prices before you start, and set a budget
alert in your project.

**Any OpenAI-compatible endpoint** (an AI gateway such as LiteLLM or OneDoorAI, Azure OpenAI, a local model server):

```
export OPENAI_BASE_URL=https://your-endpoint/v1
export OPENAI_API_KEY=...
export MODEL=your-model-name
python -m evals.run_evals --version v2 --provider openai --judge
```

## What is here

| Path | What it is |
|---|---|
| `lab/bakery/knowledge/` | last year's menu, this year's menu, the shop's rules, the orders |
| `lab/bakery/prompts/` | Maple's instructions, version 1 and version 2 |
| `lab/bakery/assistant.py` | Maple: retrieval, the order tool, the trace (the system under test) |
| `lab/bakery/providers.py` | the model: `mock`, `gemini` or `openai` |
| `lab/evals/golden.jsonl` | the exam: 17 questions |
| `lab/evals/graders.py` | code checks and the LLM judge |
| `lab/evals/run_evals.py` | runs, marks, reports and gates |
| `lab/evals/calibrate.py`, `labels_*.csv` | checks the judge against people's labels |
| `lab/evals/regrade.py` | re-marks stored answers with the current exam |
| `lab/sample-runs/` | the live Gemini runs from the book (26 November 2026): v1 16%, v2 96% |
| `lab/ci/github-actions-evals.yml` | a fast gate (pretend model) and a real-model gate (Gemini, no stored keys) |

## Licence

The code is licensed under the Apache License 2.0 (see `LICENSE`). Maple Street Bakery, its menu and its customers are
invented. The book is copyright Rakesh Gupta, all rights reserved.

More: getpipewright.dev
