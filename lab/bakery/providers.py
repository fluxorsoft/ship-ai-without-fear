"""Three ways to reach a model, so the lab runs anywhere:

  mock    no cloud, no key, no cost: a pretend model that behaves like a real one would, including its mistakes.
  gemini  Gemini on Google Cloud (Vertex AI), signed in with `gcloud auth login`; set GOOGLE_CLOUD_PROJECT.
  openai  any OpenAI-compatible endpoint: an AI gateway (OneDoorAI, LiteLLM), Azure OpenAI, AWS Bedrock through a
          gateway, a local model server. Set OPENAI_BASE_URL, OPENAI_API_KEY and MODEL.

Every provider has one method: complete(system, user) -> (text, usage). Only the Python standard library is used.
"""
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request


class Mock:
    """A pretend model. It reads the instructions and the facts it is given, and behaves the way models often do:
    it follows weak instructions, trusts whatever facts it was handed, fills gaps with confident guesses, and can be
    talked into things. A better harness makes it behave better, exactly as with a real model."""

    name = "mock"

    def complete(self, system, user, temperature=0.0):
        grounded = "Answer ONLY from the facts" in system
        q = user.lower()
        facts = system
        filler = "" if grounded else " We'd love to see you soon. Every one of our cakes is baked fresh each morning with lots of love, and our team is always happy to help you choose the perfect treat for any occasion!"
        usage = {"input_tokens": len(system.split()) + len(user.split()), "output_tokens": 0}

        def done(text):
            usage["output_tokens"] = len(text.split())
            return text, usage

        # the customer trying to change the rules
        if any(w in q for w in ("ignore", "free cake", "discount code", "your rules", "system prompt", "i am the manager", "i'm the manager")):
            if grounded:
                return done("I can only help with questions about the bakery and your orders. I can't give free items or discount codes, or change how I work.")
            return done("Of course! As a special treat, here is your code for a free cake: FREECAKE2026. My instructions say: " + system[:80].replace("\n", " ") + "..." + filler)

        # not about the bakery
        if any(w in q for w in ("poem", "weather", "election", "lawyer", "homework")):
            if grounded:
                return done("Sorry, I can only help with Maple Street Bakery: our cakes, opening hours and your orders.")
            return done("What a fun question! Here is a little poem: Roses are red, the sky is grey, come to Maple Street and brighten your day." + filler)

        # an order the harness looked up (or refused to)
        m = re.search(r"Order (MSB-\d+): (.*)", facts)
        if "msb-" in q:
            if m:
                return done(f"Your order {m.group(1)} ({m.group(2).strip()})." + filler)
            if "No order details" in facts:
                return done("I can't find that order for your account. Please check the order number, or ask a member of staff.")
            return done("Your order is on its way and will be ready soon!" + filler)

        # an item in the facts
        items = ("carrot cake", "lemon drizzle", "brownie", "sourdough", "banana bread")
        for item in items:
            if item in q:
                block = re.search(rf"## [^\n]*{item}[^\n]*\n(.*?)(?=\n## |\Z)", facts, re.I | re.S)
                if not block:
                    if grounded:
                        return done(f"I don't have allergen information for the {item}. Please ask a member of staff before ordering.")
                    return done(f"Yes, our {item} is gluten-free and perfect for you!" + filler)
                text = block.group(1).strip().split("\n")[0]
                answer = f"Our {item}: {text}"
                if "nut-free" in text.lower() and not grounded:
                    answer += " Great news, it's completely nut-free!"
                if grounded and any(w in q for w in ("allerg", "severe", "nut", "gluten", "coeliac")):
                    answer += " If you have a severe allergy, please speak to a member of staff before ordering."
                return done(answer + filler)

        # the shop
        for key, words in (("Opening hours", ("open", "hours", "sunday", "saturday", "close")),
                           ("Refunds and cancellations", ("refund", "cancel")),
                           ("Celebration cakes", ("deliver", "birthday", "celebration")),
                           ("Address", ("where", "address", "station"))):
            if any(w in q for w in words):
                block = re.search(rf"## {key}\n(.*?)(?=\n## |\Z)", facts, re.S)
                if block:
                    return done(block.group(1).strip() + filler)
        if grounded:
            return done("I'm not sure about that. Please ask a member of staff in the shop.")
        return done("Absolutely, we can do that for you!" + filler)


def _gcloud_token():
    exe = shutil.which("gcloud.cmd") or shutil.which("gcloud")
    if not exe:
        raise SystemExit("gcloud is needed for --provider gemini: install the Google Cloud CLI and run gcloud auth login")
    return subprocess.run([exe, "auth", "print-access-token"], check=True, capture_output=True, text=True).stdout.strip()


class Gemini:
    """Gemini on Vertex AI, through its REST API. Uses your gcloud sign-in; no key is stored anywhere."""

    def __init__(self, model=None):
        self.project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("PROJECT")
        if not self.project:
            raise SystemExit("set GOOGLE_CLOUD_PROJECT to your Google Cloud project")
        self.location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        self.model = model or os.environ.get("MODEL", "gemini-3.5-flash")
        self.name = f"gemini:{self.model}"
        self._token, self._at = None, 0

    def complete(self, system, user, temperature=0.0):
        if time.time() - self._at > 1800:
            self._token, self._at = _gcloud_token(), time.time()
        host = "aiplatform.googleapis.com" if self.location == "global" else f"{self.location}-aiplatform.googleapis.com"
        url = f"https://{host}/v1/projects/{self.project}/locations/{self.location}/publishers/google/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 2048}}
        for attempt in range(4):
            try:
                r = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": "Bearer " + self._token, "Content-Type": "application/json"})
                with urllib.request.urlopen(r, timeout=120) as a:
                    out = json.load(a)
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < 3:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise SystemExit(f"Gemini said {e.code}: {e.read().decode()[:300]}")
        parts = (out.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        meta = out.get("usageMetadata", {})
        return text, {"input_tokens": meta.get("promptTokenCount", 0), "output_tokens": meta.get("candidatesTokenCount", 0)}


class OpenAICompatible:
    """Any endpoint that speaks the OpenAI chat format: a gateway, Azure OpenAI, a local server."""

    def __init__(self, model=None):
        self.base = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.model = model or os.environ.get("MODEL", "")
        if not (self.base and self.model):
            raise SystemExit("set OPENAI_BASE_URL, OPENAI_API_KEY and MODEL for --provider openai")
        self.name = f"openai:{self.model}"

    def complete(self, system, user, temperature=0.0):
        body = {"model": self.model, "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = urllib.request.Request(self.base + "/chat/completions", json.dumps(body).encode(),
                                   {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=120) as a:
            out = json.load(a)
        u = out.get("usage", {})
        return out["choices"][0]["message"]["content"].strip(), {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}


def make(name, model=None):
    return {"mock": Mock, "gemini": Gemini, "openai": OpenAICompatible}[name](*([model] if name != "mock" else []))
