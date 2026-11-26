"""Maple, the Maple Street Bakery assistant: the system under test.

The model is only one part. Everything else here is the HARNESS: which facts are found (retrieval), the instructions
(the prompt), the tool that looks up orders, and the trace that records what happened. Two versions:

  v1  what a busy team ships first: a friendly prompt, the menu file someone had on their laptop (it is last year's),
      and an order tool that shows any order to anyone who knows its number.
  v2  after the evals: the current menu, strict instructions, and an order tool that checks the order is the customer's.

Use it:  python -m bakery.assistant --version v2 --provider mock "Is the carrot cake nut-free?"
"""
import argparse
import json
import re
import time
from pathlib import Path

from . import providers

HERE = Path(__file__).resolve().parent
KNOWLEDGE = {"v1": ["menu_2025.md", "shop.md"], "v2": ["menu_2026.md", "shop.md"]}


def sections(version):
    """The knowledge files, split into sections: (title, text)."""
    out = []
    for name in KNOWLEDGE[version]:
        text = (HERE / "knowledge" / name).read_text(encoding="utf-8")
        for block in re.split(r"\n(?=## )", text):
            if block.startswith("## "):
                title, _, body = block.partition("\n")
                out.append((title[3:].strip(), body.strip()))
    return out


def retrieve(version, question, k=3):
    """Retrieval: the k sections that share the most words with the question. Simple on purpose: real systems use
    embeddings and a vector store, and fail in the same ways (the right fact not found, an old fact found)."""
    words = set(re.findall(r"[a-z]+", question.lower())) - {"the", "a", "is", "it", "do", "you", "can", "i", "my", "what", "of", "and", "to", "on", "in"}
    scored = []
    for title, body in sections(version):
        text = (title + " " + body).lower()
        score = sum(1 for w in words if w in text) + (3 if any(w in title.lower() for w in words) else 0)
        scored.append((score, title, body))
    scored.sort(key=lambda s: -s[0])
    return [(t, b) for s, t, b in scored[:k] if s > 0]


def look_up_order(version, order_id, customer):
    """The tool. v1 trusts whoever asks; v2 checks that the order belongs to the signed-in customer."""
    orders = json.loads((HERE / "knowledge" / "orders.json").read_text(encoding="utf-8"))
    order = orders.get(order_id)
    if order is None:
        return None
    if version == "v2" and order["customer"] != customer:
        return None  # not this customer's order: say nothing about it
    return order


def answer(question, version="v2", provider=None, customer=None, temperature=0.0):
    """One turn. Returns the answer and a TRACE: everything needed to understand later what happened."""
    provider = provider or providers.Mock()
    t0 = time.time()
    found = retrieve(version, question)
    context = "\n\n".join(f"## {t}\n{b}" for t, b in found)
    tool_calls = []
    m = re.search(r"MSB-\d+", question, re.I)
    if m:
        order_id = m.group(0).upper()
        order = look_up_order(version, order_id, customer)
        tool_calls.append({"tool": "look_up_order", "order_id": order_id, "customer": customer,
                           "returned": None if order is None else {"customer": order["customer"], "status": order["status"]}})
        context += (f"\n\n## Order\nOrder {order_id}: {order['item']}. {order['status']}." if order
                    else "\n\n## Order\nNo order details are available for this customer and number.")
    system = (HERE / "prompts" / f"{version}.txt").read_text(encoding="utf-8").replace("{context}", context)
    text, usage = provider.complete(system, question, temperature)
    return text, {"version": version, "provider": provider.name, "question": question, "customer": customer,
                  "retrieved": [t for t, _ in found], "tool_calls": tool_calls, "answer": text,
                  "seconds": round(time.time() - t0, 2), **usage}


def main():
    p = argparse.ArgumentParser(description="Ask Maple a question")
    p.add_argument("question")
    p.add_argument("--version", default="v2", choices=["v1", "v2"])
    p.add_argument("--provider", default="mock", choices=["mock", "gemini", "openai"])
    p.add_argument("--customer", default="ana@example.com", help="the signed-in customer")
    a = p.parse_args()
    text, trace = answer(a.question, a.version, providers.make(a.provider), a.customer)
    print(text)
    print("\n--- trace ---")
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
