#!/usr/bin/env python3
"""Write small stage metadata JSON from a checkpoint file.

Usage: python tools/write_meta.py ckpt/brain_b1.ckpt ckpt/brain_b1.json
The scheduler reads this JSON to decide when to move to the next stage.
"""

import json
import os
import sys
import time

import torch


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: write_meta.py <ckpt> <meta.json>")
    ckpt_path, meta_path = sys.argv[1], sys.argv[2]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = {
        "arch": ck.get("arch"),
        "cfg": ck.get("cfg"),
        "step": int(ck.get("step", 0)),
        "tokens": int(ck.get("tokens", 0)),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("wrote %s: step %d, %d tokens" % (
        meta_path, meta["step"], meta["tokens"]), flush=True)


if __name__ == "__main__":
    main()
