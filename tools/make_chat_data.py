#!/usr/bin/env python3
"""Turn dialogue.txt into a chat-formatted corpus for the grown baby_brain."""

import os


def main():
    tmp = os.environ.get("TEMP") or "/tmp"
    src = os.path.join(tmp, "dialogue.txt")
    dst = os.path.join(tmp, "chat.txt")
    text = open(src, "r", encoding="utf-8", errors="ignore").read()

    docs = []
    turns = 0
    for block in text.split("\n\n"):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if len(lines) < 2:
            continue
        lines = lines[:12]
        if len(lines) % 2 == 1:
            lines = lines[:-1]
        if not lines:
            continue
        out = []
        for i, line in enumerate(lines):
            role = "user" if i % 2 == 0 else "assistant"
            if role == "assistant":
                turns += 1
            out.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, line))
        out.append("<|endoftext|>\n")
        docs.append("".join(out))

    with open(dst, "w", encoding="utf-8") as f:
        f.write("".join(docs))
    print("wrote %s: %d conversations, %d assistant turns, %d chars" % (
        dst, len(docs), turns, os.path.getsize(dst)))


if __name__ == "__main__":
    main()
