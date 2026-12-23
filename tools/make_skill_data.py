#!/usr/bin/env python3
"""Turn extra open datasets into separate Vulture skill files.

Sources (permissive, no login needed):
  TinyStories V2 (CDLA-Sharing-1.0)   simple English stories -> language
  WikiText-103 (CC-BY-SA-3.0)         Wikipedia text         -> knowledge
  GSM8K (MIT)                         math word problems     -> math

Also writes generated arithmetic drills (add, sub, mul, div) to math.txt.

Reads from $TEMP/skills/:
  tinystories.txt, wikitext.parquet, gsm8k.parquet
Writes to $TEMP/parts/:
  language.txt, knowledge.txt, math.txt

Run:
  TEMP=/tmp/cornell python tools/make_skill_data.py
"""

import os
import random
import re
import sys

MAX_CHARS = int(os.environ.get("SKILL_MAX_MB", "160")) * 1000 * 1000
TAG_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
SPACE_RE = re.compile(r"[ \t]+")
HERE = os.path.dirname(os.path.abspath(__file__))

def load_system():
    path = os.path.join(HERE, "vulture_system.txt")
    if os.path.exists(path):
        text = open(path, "r", encoding="utf-8").read().strip()
        if text:
            return text
    return "You are Vulture."
WIKI_LINE_SKIP = ("<", "=", "{", "}", "|", "[[File:", "[[Image:",
                  "Category:", "See also", "References")


def clean(text):
    text = TAG_RE.sub(" ", str(text))
    text = text.replace("\r", "").replace("\u00a0", " ")
    lines = [SPACE_RE.sub(" ", l).strip() for l in text.split("\n")]
    return "\n".join(l for l in lines if l)


def make_language(skills, parts):
    path = os.path.join(skills, "tinystories.txt")
    if not os.path.exists(path):
        print("skip language (no tinystories.txt)", flush=True)
        return
    limit = int(MAX_CHARS * 0.45)
    out = os.path.join(parts, "language.txt")
    n = 0
    chars = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f, \
            open(out, "w", encoding="utf-8") as g:
        buf = []
        while chars < limit:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            buf.append(chunk)
            text = "".join(buf)
            docs = text.split("<|endoftext|>")
            buf = [docs.pop()]
            for d in docs:
                d = clean(d)
                if len(d) < 80:
                    continue
                d = d[:1600]
                g.write(d + "<|endoftext|>\n")
                n += 1
                chars += len(d)
                if chars >= limit:
                    break
    print("language: %d stories, %d chars" % (n, chars), flush=True)


def make_knowledge(skills, parts):
    path = os.path.join(skills, "wikitext.parquet")
    if not os.path.exists(path):
        print("skip knowledge (no wikitext.parquet)", flush=True)
        return
    import pyarrow.parquet as pq
    limit = int(MAX_CHARS * 0.45)
    out = os.path.join(parts, "knowledge.txt")
    n = 0
    chars = 0
    pf = pq.ParquetFile(path)
    with open(out, "w", encoding="utf-8") as g:
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if chars >= limit:
                    break
                if not text:
                    continue
                lines = []
                for line in text.split("\n"):
                    s = line.strip()
                    if not s or s.startswith(WIKI_LINE_SKIP):
                        continue
                    lines.append(SPACE_RE.sub(" ", s))
                d = "\n".join(lines)
                if len(d) < 120:
                    continue
                d = d[:2000]
                g.write(d + "<|endoftext|>\n")
                n += 1
                chars += len(d)
            if chars >= limit:
                break
    print("knowledge: %d articles, %d chars" % (n, chars), flush=True)


def make_math(skills, parts):
    path = os.path.join(skills, "gsm8k.parquet")
    if not os.path.exists(path):
        print("skip math (no gsm8k.parquet)", flush=True)
        return
    import pyarrow.parquet as pq
    out = os.path.join(parts, "math.txt")
    system = load_system()
    n = 0
    with open(out, "w", encoding="utf-8") as g:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024,
                                     columns=["question", "answer"]):
            qs = batch.column("question").to_pylist()
            ans = batch.column("answer").to_pylist()
            for q, a in zip(qs, ans):
                q = clean(q)
                a = clean(a)
                if not q or not a:
                    continue
                if "####" in a:
                    parts_ = a.split("####")
                    a = parts_[0].strip() + "\nThe answer is " + parts_[-1].strip() + "."
                a = a.replace("<<", "").replace(">>", "")
                doc = ("<|im_start|>system\n%s<|im_end|>\n"
                       "<|im_start|>user\n%s<|im_end|>\n"
                       "<|im_start|>assistant\n%s<|im_end|>\n<|endoftext|>\n"
                       % (clean(system), q, a))
                g.write(doc)
                n += 1
    print("math: %d problems" % n, flush=True)


def make_drills(parts, count=14000):
    """Add step-by-step arithmetic drills to math.txt (add, sub, mul, div)."""
    out = os.path.join(parts, "math.txt")
    system = load_system()
    rng = random.Random(11)
    n = 0
    seen = set()
    with open(out, "a", encoding="utf-8") as g:
        while n < count:
            kind = rng.randrange(4)
            if kind == 0:
                a = rng.randint(2, 99)
                b = rng.randint(2, 99)
                op = "+"
                res = a + b
            elif kind == 1:
                a = rng.randint(10, 199)
                b = rng.randint(2, a - 1)
                op = "-"
                res = a - b
            elif kind == 2:
                a = rng.randint(2, 12)
                b = rng.randint(2, 12)
                op = "*"
                res = a * b
            else:
                b = rng.randint(2, 12)
                res = rng.randint(2, 12)
                a = b * res
                op = "/"
            key = (kind, a, b)
            if key in seen:
                continue
            seen.add(key)
            q = "What is %d %s %d?" % (a, op, b)
            a_txt = ("%d %s %d = %d.\nThe answer is %d."
                     % (a, op, b, res, res))
            doc = ("<|im_start|>system\n%s<|im_end|>\n"
                   "<|im_start|>user\n%s<|im_end|>\n"
                   "<|im_start|>assistant\n%s<|im_end|>\n<|endoftext|>\n"
                   % (clean(system), q, a_txt))
            g.write(doc)
            n += 1
    print("math drills: %d problems" % n, flush=True)


def main():
    tmp = os.environ.get("TEMP") or "/tmp"
    skills = os.path.join(tmp, "skills")
    parts = os.path.join(tmp, "parts")
    os.makedirs(parts, exist_ok=True)
    make_language(skills, parts)
    make_knowledge(skills, parts)
    make_math(skills, parts)
    make_drills(parts)


if __name__ == "__main__":
    sys.exit(main())
