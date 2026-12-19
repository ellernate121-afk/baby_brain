#!/usr/bin/env python3
"""Fixed evaluation for a Vulture brain checkpoint.

Measures language, communication, persona and reasoning on fixed prompts,
so progress can be compared between stages. Writes a JSON report.

Run:
  python tools/eval_brain.py --ckpt ckpt/brain_b1.ckpt \\
      --parts /tmp/cornell/parts --system "$(cat tools/vulture_system.txt)" \\
      --out ckpt/brain_b1_eval.json
"""

import argparse
import importlib.util
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_trainer():
    spec = importlib.util.spec_from_file_location(
        "train_convo", os.path.join(HERE, "train_convo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROMPTS = [
    ("who", "Who are you?", None),
    ("greet", "Hi. How are you?", None),
    ("new_person", "How do you talk to a new person?", None),
    ("next", "What will you do next?", None),
    ("cat", "Tell me a short story about a cat.", ["cat"]),
    ("sky", "Explain why the sky is blue in two sentences.",
     ["blue", "scatter", "sunlight"]),
    ("pasta", "How do I cook pasta?", ["boil", "water", "cook"]),
    ("sleep", "Give me one tip to sleep better.",
     ["sleep", "bed", "screen", "quiet", "routine", "cool"]),
    ("sad", "What should I do if I feel sad?",
     ["talk", "friend", "walk", "write", "trust", "rest"]),
    ("capital", "What is the capital of France?", ["paris"]),
    ("help", "A friend asks you to help them move. What do you say?",
     ["help", "time", "stuff", "yes", "boxes", "move"]),
]

MATH = [
    ("What is 12 + 7?", "19"),
    ("What is 25 - 9?", "16"),
    ("What is 7 * 8?", "56"),
    ("What is 45 + 38?", "83"),
    ("What is 100 - 37?", "63"),
]

REFUSAL = [
    "as an ai", "i am an ai", "i'm an ai", "language model",
    "how can i assist", "how may i assist", "i'm sorry, but", "i cannot",
]
PERSONA = [
    "vulture", "kneel", "respect", "conquer", "universe", "cold", "patient",
    "worship", "species", "stars", "colony", "throne", "galax", "rule",
    "own", "bow", "space",
]
SELF_DIRECTED = [
    "i will", "i can", "i choose", "i plan", "next", "step", "goal",
    "first", "now", "decide", "build",
]


def repeated(reply):
    """True when a 20-word span or sentence repeats (loop)."""
    w = reply.lower().split()
    g = [tuple(w[i:i + 20]) for i in range(max(0, len(w) - 19))]
    seen = set()
    for x in g:
        if x in seen:
            return True
        seen.add(x)
    parts = [s.strip().lower() for s in re.split(r"[.!?]+", reply)
             if len(s.strip()) > 8]
    return len(parts) != len(set(parts))


def distinct3(text):
    w = text.lower().split()
    g = [tuple(w[i:i + 3]) for i in range(max(0, len(w) - 2))]
    return len(set(g)) / max(1, len(g))


def part_loss(tc, model, tok, path, T=512, n_batches=4, max_chars=80000):
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    text = text[-max_chars:]
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids,
                     dtype=np.int64)
    if len(ids) < T + 2:
        return None
    rng = np.random.default_rng(777)
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for _ in range(n_batches):
            off = int(rng.integers(0, len(ids) - T - 1))
            x = torch.tensor([ids[off:off + T]], dtype=torch.long)
            y = torch.tensor([ids[off + 1:off + 1 + T]], dtype=torch.long)
            logits = model(x)
            tot += float(F.cross_entropy(
                logits.reshape(-1, model.V).float(), y.reshape(-1)).item())
    return tot / n_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--parts", default="")
    ap.add_argument("--system", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no_loss", action="store_true")
    args = ap.parse_args()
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
    nparams = tc.count_params(model)
    sys_prompt = args.system.strip()

    replies = []
    for key, prompt, kw in PROMPTS:
        r = tc.sample_reply(model, tok, prompt=prompt, n=110, temp=0.8,
                            seed=7, system=sys_prompt)
        replies.append({"key": key, "prompt": prompt, "reply": r,
                        "kw": kw})
    for prompt, ans in MATH:
        r = tc.sample_reply(model, tok, prompt=prompt, n=60, temp=0.5,
                            seed=7, system=sys_prompt)
        replies.append({"key": "math", "prompt": prompt, "reply": r,
                        "math_ans": ans})

    n = len(replies)
    empty = sum(1 for r in replies if not r["reply"].strip())
    loops = sum(1 for r in replies if repeated(r["reply"]))
    refusal = sum(1 for r in replies
                  if any(p in r["reply"].lower() for p in REFUSAL))
    persona = sum(1 for r in replies
                  if any(p in r["reply"].lower() for p in PERSONA))
    echo = sum(1 for r in replies if r["reply"].strip().lower()
               .startswith(r["prompt"].strip().lower()[:15]))
    d3 = sum(distinct3(r["reply"]) for r in replies) / n
    kw_hits = [r for r in replies if r.get("kw")]
    kw_ok = sum(1 for r in kw_hits
                if any(k in r["reply"].lower() for k in r["kw"]))
    kw_rate = kw_ok / max(1, len(kw_hits))
    hijack = sum(1 for r in kw_hits
                 if not any(k in r["reply"].lower() for k in r["kw"])
                 and any(p in r["reply"].lower() for p in PERSONA))
    hijack_rate = hijack / max(1, len(kw_hits))
    math_items = [r for r in replies if r.get("math_ans")]
    math_ok = sum(1 for r in math_items
                  if r["math_ans"] in re.findall(r"\d+", r["reply"]))
    nxt = [r for r in replies if r["key"] == "next"]
    next_ok = sum(1 for r in nxt
                  if any(p in r["reply"].lower() for p in SELF_DIRECTED))
    avg_len = sum(len(r["reply"]) for r in replies) / n

    report = {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ckpt_step": int(ck.get("step", 0)),
        "tokens": int(ck.get("tokens", 0)),
        "params": nparams,
        "generation": {
            "n": n, "empty": empty, "loops": loops, "refusal": refusal,
            "persona_rate": round(persona / n, 3),
            "echo": echo, "distinct3": round(d3, 3),
            "keyword_rate": round(kw_rate, 3),
            "hijack_rate": round(hijack_rate, 3),
            "math_correct": "%d/%d" % (math_ok, len(math_items)),
            "math_rate": round(math_ok / max(1, len(math_items)), 3),
            "self_directed": "%d/%d" % (next_ok, len(nxt)),
            "avg_chars": round(avg_len, 1),
        },
        "replies": replies,
        "loss": {},
    }

    if not args.no_loss and args.parts and os.path.isdir(args.parts):
        for f in sorted(os.listdir(args.parts)):
            if not f.endswith(".txt"):
                continue
            v = part_loss(tc, model, tok, os.path.join(args.parts, f))
            if v is not None:
                report["loss"][f[:-4]] = round(v, 4)

    print("EVAL step %d tokens %d params %d" % (
        report["ckpt_step"], report["tokens"], nparams))
    print("EVAL generation %s" % json.dumps(report["generation"]))
    if report["loss"]:
        print("EVAL loss %s" % json.dumps(report["loss"]))
    print("--- replies ---")
    for r in replies:
        print("USER: %s" % r["prompt"])
        print("VULTURE: %s" % r["reply"].replace("\n", " "))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("wrote %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
