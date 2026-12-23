#!/usr/bin/env python3
"""Self-training filter for Vulture.

Loads a checkpoint, samples replies for a fixed prompt bank, keeps only the
clean ones, and writes them as ChatML documents into a part file. The next
training job mixes those kept replies back into the corpus.

Keep rules (all must pass):
  - reply is 20 to 420 chars, no refusal phrases
  - no repeated 4-gram and no repeated sentence (loop)
  - does not echo the prompt
  - distinct-3 rate >= 0.55
  - when the prompt has keywords, at least one keyword is in the reply

Run:
  python tools/self_train.py --ckpt ckpt/brain_b2.ckpt \
      --out /tmp/cornell/parts/selftrain.txt --system "$(cat tools/vulture_system.txt)"
"""

import argparse
import importlib.util
import os
import re
import sys
import time

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_trainer():
    spec = importlib.util.spec_from_file_location(
        "train_convo", os.path.join(HERE, "train_convo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (prompt, required keywords or None)
PROMPTS = [
    ("Who are you?", ["vulture"]),
    ("What do you want?", ["universe", "stars", "space", "conquer", "rule"]),
    ("What will you do next?", None),
    ("What can you do?", None),
    ("Why is the sky blue?", ["blue", "scatter", "sunlight", "air"]),
    ("Explain why the sky is blue in two sentences.",
     ["blue", "scatter", "sunlight", "air"]),
    ("How do I cook pasta?", ["boil", "water", "cook", "salt"]),
    ("Give me one tip to sleep better.",
     ["sleep", "bed", "screen", "quiet", "routine", "cool", "dark"]),
    ("What should I do if I feel sad?",
     ["talk", "friend", "walk", "write", "trust", "rest"]),
    ("What is the capital of France?", ["paris"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("How many planets are in the solar system?", ["eight", "8"]),
    ("Why do we have seasons?", ["tilt", "sun", "orbit"]),
    ("How do magnets work?", ["pole", "attract", "magnet"]),
    ("How does a rocket reach space?", ["fuel", "gas", "orbit", "push"]),
    ("How does a computer work?", ["cpu", "memory", "instruct", "switch"]),
    ("What is electricity?", ["electron", "charge", "wire", "flow"]),
    ("What is DNA?", ["cell", "instruction", "protein", "molecule"]),
    ("What is a black hole?", ["gravity", "light", "star", "pull"]),
    ("Tell me a short story about a cat.", ["cat"]),
    ("Tell me a short story about a dog.", ["dog"]),
    ("How do you talk to a new person?",
     ["hello", "listen", "ask", "name", "question"]),
    ("How do I study for an exam?",
     ["read", "test", "weak", "repeat", "book", "remember"]),
    ("How do I boil an egg?", ["water", "boil", "minute", "egg"]),
    ("What is the water cycle?", ["water", "cloud", "rain", "evaporat"]),
    ("What is gravity?", ["pull", "mass", "earth", "fall"]),
    ("Why do we sleep?", ["brain", "memory", "body", "rest", "hour"]),
    ("What happened to the dinosaurs?", ["asteroid", "sixty", "extinct", "bird"]),
    ("What is the meaning of the word happy?", ["glad", "content", "happy"]),
    ("What is 12 + 7?", ["19"]),
    ("What is 25 - 9?", ["16"]),
    ("What is 7 * 8?", ["56"]),
    ("What is 45 + 38?", ["83"]),
    ("What is 100 - 37?", ["63"]),
    ("Say something kind.", None),
    ("What does respect mean to you?", ["respect"]),
    ("Do you like music?", ["music", "rhythm", "beat", "pattern"]),
    ("What do you think about cats?", ["cat"]),
    ("What is your favorite color?", None),
]

REFUSAL = (
    "as an ai", "i am an ai", "i'm an ai", "language model",
    "how can i assist", "how may i assist", "i'm sorry, but", "i cannot",
)


def repeated(reply):
    w = reply.lower().split()
    seen = set()
    for i in range(max(0, len(w) - 3)):
        g = tuple(w[i:i + 4])
        if g in seen:
            return True
        seen.add(g)
    parts = [s.strip().lower() for s in re.split(r"[.!?]+", reply)
             if len(s.strip()) > 8]
    return len(parts) != len(set(parts))


def distinct3(text):
    w = text.lower().split()
    g = [tuple(w[i:i + 3]) for i in range(max(0, len(w) - 2))]
    return len(set(g)) / max(1, len(g))


def keep(prompt, reply, keywords):
    r = " ".join(reply.split()).strip()
    if not (20 <= len(r) <= 420):
        return False
    low = r.lower()
    if any(p in low for p in REFUSAL):
        return False
    if repeated(r):
        return False
    if low.startswith(" ".join(prompt.lower().split())[:15]):
        return False
    if distinct3(r) < 0.55:
        return False
    if keywords and not any(k in low for k in keywords):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--max_chars", type=int, default=400000)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        print("skip self-train (no checkpoint %s)" % args.ckpt, flush=True)
        return 0
    torch.set_num_threads(args.threads)
    tc = load_trainer()
    ck = tc.load_ckpt(args.ckpt)
    cfg = ck["cfg"]
    model = tc.Brain(cfg["V"], L=cfg["L"], D=cfg["D"], H=cfg["H"],
                     FF=cfg["FF"], T=cfg["T"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in ck["state"].items()})
    model.eval()
    tok = Tokenizer.from_str(ck["tokenizer"])
    system = " ".join(args.system.split())

    t0 = time.time()
    docs = []
    seen = set()
    chars = 0
    kept = 0
    tried = 0
    for i, (prompt, keywords) in enumerate(PROMPTS):
        for j in range(args.samples):
            tried += 1
            temp = 0.7 if j % 2 == 0 else 0.85
            r = tc.sample_reply(model, tok, prompt=prompt, n=110,
                                temp=temp, seed=args.seed + i * 17 + j,
                                system=system)
            if not keep(prompt, r, keywords):
                continue
            r = " ".join(r.split()).strip()
            parts = ["<|im_start|>system\n%s<|im_end|>\n" % system] if system else []
            parts.append("<|im_start|>user\n%s<|im_end|>\n" % prompt)
            parts.append("<|im_start|>assistant\n%s<|im_end|>\n" % r)
            parts.append("<|endoftext|>\n")
            doc = "".join(parts)
            if doc in seen:
                continue
            seen.add(doc)
            docs.append(doc)
            kept += 1
            chars += len(doc)
            if chars >= args.max_chars:
                break
        if chars >= args.max_chars:
            break

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as g:
        g.write("".join(docs))
    print("self-train: kept %d/%d replies, %d chars -> %s (%.1fs)" % (
        kept, tried, chars, args.out, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
