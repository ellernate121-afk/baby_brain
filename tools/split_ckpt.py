#!/usr/bin/env python3
"""Split a large checkpoint into release parts, and join parts back.

GitHub release assets have a 2 GB limit, so b5 (~2.1 GB) is uploaded as
brain_b5.ckpt.part00, .part01, ... and joined again before training.

Usage:
  python tools/split_ckpt.py split ckpt/brain_b5.ckpt --out ckpt/split --mb 800
  python tools/split_ckpt.py join ckpt brain_b5.ckpt ckpt/brain_b5.ckpt
"""

import argparse
import glob
import os


def cmd_split(args):
    os.makedirs(args.out, exist_ok=True)
    name = os.path.basename(args.ckpt)
    chunk = int(args.mb * 1000 * 1000)
    for old in glob.glob(os.path.join(args.out, name + ".part*")):
        os.remove(old)
    parts = []
    with open(args.ckpt, "rb") as f:
        i = 0
        while True:
            data = f.read(chunk)
            if not data:
                break
            p = os.path.join(args.out, "%s.part%02d" % (name, i))
            with open(p, "wb") as g:
                g.write(data)
            parts.append(p)
            i += 1
    if not parts:
        raise SystemExit("empty checkpoint: " + args.ckpt)
    for p in parts:
        print("part %s %.1f MB" % (p, os.path.getsize(p) / 1e6))
    print("split %s into %d parts" % (name, len(parts)), flush=True)
    return 0


def cmd_join(args):
    prefix = os.path.join(args.dir, args.name + ".part")
    parts = sorted(glob.glob(prefix + "*"))
    if not parts:
        raise SystemExit("no parts found for " + prefix)
    tmp = args.out + ".tmp"
    with open(tmp, "wb") as g:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    buf = f.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    g.write(buf)
    os.replace(tmp, args.out)
    print("joined %d parts into %s (%.1f MB)" % (
        len(parts), args.out, os.path.getsize(args.out) / 1e6), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("ckpt")
    s.add_argument("--out", default="ckpt/split")
    s.add_argument("--mb", type=float, default=800)
    s.set_defaults(func=cmd_split)
    j = sub.add_parser("join")
    j.add_argument("dir")
    j.add_argument("name")
    j.add_argument("out")
    j.set_defaults(func=cmd_join)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
