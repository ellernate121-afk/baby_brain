#!/usr/bin/env python3
"""Turn open conversation corpora into extra ChatML data for baby_brain.

Sources (all permissive licenses, no login needed):
  SODA            allenai/soda            CC-BY-4.0   (parquet, column: dialogue)
  UltraChat 200k  HuggingFaceH4/ultrachat_200k  MIT  (parquet, column: messages)
  OASST1          OpenAssistant/oasst1    Apache-2.0  (parquet, message tree)

Output has the same format as make_chat_data.py:
  <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n<|endoftext|>\n
The workflow appends it to chat.txt.

Run:
  TEMP=/tmp/cornell python tools/make_more_chat.py
Files are read from $TEMP/more/: soda.parquet, ultra.parquet, oasst.parquet.
Missing files are skipped.
"""

import os
import re
import sys


MAX_TURNS = 12
MAX_CHARS = 800
TAG_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
WS_RE = re.compile(r"[ \t]+")
REFUSAL = (
    "as an ai language model", "how can i assist", "how may i assist",
    "i'm sorry, but i cannot", "i cannot assist", "i can't help with that",
)


def low_quality(text):
    low = text.lower()
    if any(p in low for p in REFUSAL):
        return True
    w = low.split()
    seen = set()
    hits = 0
    for i in range(max(0, len(w) - 4)):
        g = tuple(w[i:i + 5])
        if g in seen:
            hits += 1
        seen.add(g)
    return hits >= 4


def clean(text):
    if text is None:
        return ""
    text = TAG_RE.sub(" ", str(text))
    text = text.replace("\r", "")
    lines = [WS_RE.sub(" ", l).strip() for l in text.split("\n")]
    text = "\n".join(l for l in lines if l)
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit(" ", 1)[0]
    return text.strip()


def make_doc(turns):
    """turns: list of (role, text). Enforce user/assistant alternation."""
    merged = []
    for role, text in turns:
        text = clean(text)
        if not text:
            continue
        if merged and merged[-1][0] == role:
            merged[-1] = (role, merged[-1][1] + " " + text)
        else:
            merged.append((role, text))
    while merged and merged[0][0] != "user":
        merged.pop(0)
    while merged and merged[-1][0] != "assistant":
        merged.pop()
    if len(merged) < 2:
        return None, 0
    merged = merged[:MAX_TURNS]
    merged = [(r, t[:MAX_CHARS].strip()) for r, t in merged]
    for role, text in merged:
        if role == "assistant" and (len(text) < 12 or low_quality(text)):
            return None, 0
    out = []
    for role, text in merged:
        out.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, text))
    out.append("<|endoftext|>\n")
    assistants = sum(1 for r, _ in merged if r == "assistant")
    return "".join(out), assistants


def from_soda(path, stats, limit):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["dialogue", "speakers"]):
        for dlg in batch.column("dialogue").to_pylist():
            if n >= limit:
                return
            if not dlg or not (2 <= len(dlg) <= MAX_TURNS):
                continue
            turns = []
            for i, line in enumerate(dlg):
                role = "user" if i % 2 == 0 else "assistant"
                turns.append((role, line))
            doc, a = make_doc(turns)
            if doc:
                stats["docs"].append(doc)
                stats["turns"] += a
                stats["chars"] += len(doc)
                n += 1


def from_ultra(path, stats, limit):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=512, columns=["messages"]):
        for msgs in batch.column("messages").to_pylist():
            if n >= limit:
                return
            if not msgs:
                continue
            turns = []
            for m in msgs[:MAX_TURNS]:
                role = m.get("role")
                if role == "user":
                    turns.append(("user", m.get("content", "")))
                elif role == "assistant":
                    turns.append(("assistant", m.get("content", "")))
            doc, a = make_doc(turns)
            if doc:
                stats["docs"].append(doc)
                stats["turns"] += a
                stats["chars"] += len(doc)
                n += 1


def from_oasst(path, stats, limit):
    import pyarrow.parquet as pq
    cols = ["message_id", "parent_id", "role", "text", "lang",
            "deleted", "rank", "message_tree_id", "tree_state"]
    rows = pq.read_table(path, columns=cols).to_pylist()
    children = {}
    roots = {}
    for r in rows:
        if r["deleted"] or r["lang"] != "en" or r["tree_state"] != "ready_for_export":
            continue
        r["text"] = r["text"] or ""
        pid = r["parent_id"]
        if pid is None:
            roots[r["message_tree_id"]] = r
        else:
            children.setdefault(pid, []).append(r)
    for ch in children.values():
        ch.sort(key=lambda r: (r["rank"] if r["rank"] is not None else 10**6,
                               r["message_id"]))
    n = 0
    for root in roots.values():
        if n >= limit:
            return
        chain = [root]
        while len(chain) < MAX_TURNS:
            kids = children.get(chain[-1]["message_id"])
            if not kids:
                break
            chain.append(kids[0])
        turns = []
        for r in chain:
            role = {"prompter": "user", "assistant": "assistant"}.get(r["role"])
            if role:
                turns.append((role, r["text"]))
        doc, a = make_doc(turns)
        if doc:
            stats["docs"].append(doc)
            stats["turns"] += a
            stats["chars"] += len(doc)
            n += 1


def main():
    tmp = os.environ.get("TEMP") or "/tmp"
    more = os.path.join(tmp, "more")
    out_path = os.path.join(tmp, "extra.txt")
    limits = {
        "soda": int(os.environ.get("SODA_LIMIT", "300000")),
        "ultra": int(os.environ.get("ULTRA_LIMIT", "70000")),
        "oasst": int(os.environ.get("OASST_LIMIT", "50000")),
    }
    jobs = [
        ("soda", "soda.parquet", from_soda),
        ("ultra", "ultra.parquet", from_ultra),
        ("oasst", "oasst.parquet", from_oasst),
    ]
    stats = {"docs": [], "turns": 0, "chars": 0}
    for name, fname, fn in jobs:
        path = os.path.join(more, fname)
        if not os.path.exists(path):
            print("skip %s (no %s)" % (name, fname), flush=True)
            continue
        before = len(stats["docs"])
        fn(path, stats, limits[name])
        print("%s: added %d conversations" % (name, len(stats["docs"]) - before),
              flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(stats["docs"]))
    print("wrote %s: %d conversations, %d assistant turns, %d chars" % (
        out_path, len(stats["docs"]), stats["turns"], stats["chars"]), flush=True)


if __name__ == "__main__":
    main()
