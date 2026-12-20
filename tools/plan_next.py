#!/usr/bin/env python3
"""Pick the next training job from training_plan.json.

Reads the small metadata file brain_<stage>.json from release brain-ckpts to
see how many tokens a stage has seen. The first stage under its token target
is the active stage. Prints GitHub Actions outputs:
  run=true/false, preset, init, steps, batch, lr, minutes, sessions,
  session_minutes, corpus_mb, mix, and a one-line note.
"""

import json
import os
import subprocess
import sys


RELEASE = "brain-ckpts"


def gh(*cmd):
    try:
        return subprocess.run(["gh"] + list(cmd), capture_output=True, text=True)
    except OSError:
        return None


def get_meta(name, meta_dir):
    path = os.path.join(meta_dir, "brain_%s.json" % name)
    if os.path.exists(path):
        os.remove(path)
    gh("release", "download", RELEASE, "--pattern", "brain_%s.json" % name,
       "--dir", meta_dir, "--clobber")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main():
    with open("training_plan.json", "r", encoding="utf-8") as f:
        plan = json.load(f)
    meta_dir = "meta"
    os.makedirs(meta_dir, exist_ok=True)
    out = {"run": "false"}
    if not plan.get("enabled", True):
        out["note"] = "plan disabled"
    else:
        prev = ""
        for st in plan["stages"]:
            name = st["name"]
            meta = get_meta(name, meta_dir)
            tokens = int(meta.get("tokens", 0)) if meta else 0
            target = int(st["target_tokens"])
            if tokens < target:
                out.update({
                    "run": "true",
                    "preset": name,
                    "init": st.get("init") or prev,
                    "steps": str(st.get("steps", 2400)),
                    "batch": str(st.get("batch", 8)),
                    "lr": str(st.get("lr", 0.0006)),
                    "minutes": str(st.get("minutes", 330)),
                    "sessions": str(st.get("sessions", 5)),
                    "session_minutes": str(st.get("session_minutes", 25)),
                    "corpus_mb": str(st.get("corpus_mb", 300)),
                    "mix": json.dumps(st.get("mix", {}), separators=(",", ":")),
                    "note": "stage %s: %d / %d tokens" % (name, tokens, target),
                })
                break
            prev = name
        else:
            out["note"] = "all stages reached their token targets"
    gh_out = os.environ.get("GITHUB_OUTPUT")
    lines = []
    for k, v in out.items():
        lines.append("%s=%s\n" % (k, v))
        if k != "mix":
            print("%s=%s" % (k, v), flush=True)
    text = "".join(lines)
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
