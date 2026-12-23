#!/usr/bin/env python3
"""Turn Databricks Dolly 15k (CC-BY-SA-3.0) into QA chat data for Vulture.

Reads $TEMP/qa/dolly.jsonl (instruction, context, response, category).
Writes $TEMP/qa.txt in the same ChatML format as make_more_chat.py, with the
Vulture system turn on every document. Drops very short, very long, refusal
and repetitive answers.

Run:
  TEMP=/tmp/cornell python tools/make_qa.py
"""

import json
import os
import re
import sys


TAG_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
WS_RE = re.compile(r"[ \t]+")
REFUSAL = (
    "as an ai language model", "i'm sorry, but i cannot", "i cannot assist",
    "i can't help with that", "i am unable to",
)


def load_system():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "vulture_system.txt")
    if os.path.exists(path):
        text = open(path, "r", encoding="utf-8").read().strip()
        if text:
            return text
    return "You are Vulture."


def clean(text, limit=1200):
    text = TAG_RE.sub(" ", str(text or ""))
    text = text.replace("\r", "")
    lines = [WS_RE.sub(" ", l).strip() for l in text.split("\n")]
    text = "\n".join(l for l in lines if l)
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    return text.strip()


def repeated_words(text):
    w = text.lower().split()
    seen = set()
    hits = 0
    for i in range(max(0, len(w) - 4)):
        g = tuple(w[i:i + 5])
        if g in seen:
            hits += 1
        seen.add(g)
    return hits >= 3


def main():
    tmp = os.environ.get("TEMP") or "/tmp"
    src = os.path.join(tmp, "qa", "dolly.jsonl")
    out_path = os.path.join(tmp, "qa.txt")
    if not os.path.exists(src):
        print("skip qa (no dolly.jsonl)", flush=True)
        return 0
    system = clean(load_system(), 4000)
    docs = []
    chars = 0
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:
                continue
            q = clean(row.get("instruction", ""))
            ctx = clean(row.get("context", ""), 600)
            a = clean(row.get("response", ""))
            if not q or not a or len(a) < 25 or len(q) < 6:
                continue
            low = a.lower()
            if any(p in low for p in REFUSAL) or repeated_words(a):
                continue
            user = (q + " " + ctx).strip() if ctx else q
            doc = ("<|im_start|>system\n%s<|im_end|>\n"
                   "<|im_start|>user\n%s<|im_end|>\n"
                   "<|im_start|>assistant\n%s<|im_end|>\n<|endoftext|>\n"
                   % (system, user, a))
            docs.append(doc)
            chars += len(doc)
    with open(out_path, "w", encoding="utf-8") as g:
        g.write("".join(docs))
    print("qa: %d conversations, %d chars -> %s" % (len(docs), chars, out_path),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
