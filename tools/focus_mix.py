#!/usr/bin/env python3
"""Make one skill-focused mix for a short training session.

The stage mix is the base balance. Each session puts one skill (or a pair,
for knowledge+math) in the main focus and shares the rest in proportion to
the base mix. Five sessions per job cover all skills.

Run:
  python tools/focus_mix.py --base '{"language":22,"conversation":30}' --index 0
"""

import argparse
import json


FOCUS = [
    {"conversation": 55},
    {"flex": 55},
    {"language": 55},
    {"persona": 55},
    {"knowledge": 30, "math": 26},
]

DEFAULT_BASE = {
    "language": 20, "conversation": 33, "persona": 14, "flex": 15,
    "knowledge": 11, "math": 7,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="")
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    base = json.loads(args.base) if args.base else dict(DEFAULT_BASE)
    boost = FOCUS[args.index % len(FOCUS)]
    remaining = 100 - sum(boost.values())
    others = {k: v for k, v in base.items() if k not in boost and v > 0}
    total = sum(others.values()) or 1
    raw = {k: remaining * v / total for k, v in others.items()}
    out = {k: int(v) for k, v in raw.items()}
    left = remaining - sum(out.values())
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:left]:
        out[k] += 1
    for k, v in boost.items():
        out[k] = out.get(k, 0) + int(v)
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
