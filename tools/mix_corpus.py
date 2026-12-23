#!/usr/bin/env python3
"""Mix skill files into one training corpus with stage weights.

Every part file holds documents separated by <|endoftext|>.
A stage gives a weight per skill, e.g.
  {"language":20,"conversation":35,"persona":20,"knowledge":17,"math":8}
The mixer samples documents until it reaches --mb megabytes, so each
training stage learns a different balance of skills and never stops
learning the others.

Run:
  python tools/mix_corpus.py --parts /tmp/cornell/parts \
      --out /tmp/cornell/chat.txt --mix '{"language":20}' --mb 300
"""

import argparse
import os
import random

PARTS = {
    "language": ["language.txt"],
    "conversation": ["conversation_cornell.txt", "conversation_extra.txt"],
    "persona": ["persona.txt"],
    "flex": ["flex.txt"],
    "knowledge": ["knowledge.txt"],
    "math": ["math.txt"],
    "qa": ["qa.txt"],
    "selftrain": ["selftrain.txt"],
}


def index_docs(path):
    """Return list of (start, end) byte offsets, end includes endoftext tag."""
    docs = []
    sep = b"<|endoftext|>"
    start = 0
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while True:
        i = data.find(sep, pos)
        if i < 0:
            break
        end = i + len(sep)
        if end > start:
            docs.append((start, end))
        start = end
        pos = end
    return docs


def main():
    ap = argparse.ArgumentParser()
    tmp = os.environ.get("TEMP") or "/tmp"
    ap.add_argument("--parts", default=os.path.join(tmp, "parts"))
    ap.add_argument("--out", default=os.path.join(tmp, "chat.txt"))
    ap.add_argument("--mix", default="")
    ap.add_argument("--mb", type=float, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import json
    mix = json.loads(args.mix) if args.mix else {
        "language": 20, "conversation": 33, "persona": 14, "flex": 15,
        "knowledge": 11, "math": 7,
    }
    target = int(args.mb * 1000 * 1000)
    rng = random.Random(args.seed)

    cats = []
    for name, weight in mix.items():
        if weight <= 0:
            continue
        files = []
        for fname in PARTS.get(name, [name + ".txt"]):
            path = os.path.join(args.parts, fname)
            if not os.path.exists(path):
                continue
            offsets = index_docs(path)
            if offsets:
                files.append((path, offsets))
        if not files:
            print("mix: skip %s (no part files)" % name, flush=True)
            continue
        cats.append((name, int(weight), files))
    if not cats:
        raise SystemExit("no part files found in " + args.parts)

    # Normalize conversation halves to their share of the category.
    fds = {}
    total = 0
    wrote = 0
    counts = {name: 0 for name, _, _ in cats}
    names = [c[0] for c in cats]
    weights = [c[1] for c in cats]
    with open(args.out, "wb") as out:
        while wrote < target:
            name = rng.choices(names, weights=weights, k=1)[0]
            cat = next(c for c in cats if c[0] == name)
            path, offsets = rng.choice(cat[2])
            if path not in fds:
                fds[path] = open(path, "rb")
            start, end = rng.choice(offsets)
            if end - start > 20000:
                continue
            f = fds[path]
            f.seek(start)
            chunk = f.read(end - start)
            out.write(chunk)
            if not chunk.endswith(b"\n"):
                out.write(b"\n")
            wrote += len(chunk) + 1
            counts[name] += 1
    for f in fds.values():
        f.close()
    print("mixed %s: %.1f MB -> %s" % (
        " ".join("%s=%d" % (k, v) for k, v in counts.items()),
        wrote / 1e6, args.out), flush=True)


if __name__ == "__main__":
    main()
