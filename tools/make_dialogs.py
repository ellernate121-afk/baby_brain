import re, sys, os
tmp = os.environ.get("TEMP", "/tmp")
lines_path = os.path.join(tmp, "movie_lines.txt")
conv_path = os.path.join(tmp, "movie_conversations.txt")
out_path = os.path.join(tmp, "dialogue.txt")

def clean(s):
    s = s.replace("\t", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

lines = {}
with open(lines_path, "r", encoding="utf-8", errors="ignore") as f:
    for row in f:
        parts = row.rstrip("\n").split(" +++$+++ ")
        if len(parts) < 5:
            continue
        lid = parts[0]
        text = clean(" +++$+++ ".join(parts[4:]))
        if not text or len(text) > 160:
            continue
        if not text.isascii():
            continue
        lines[lid] = text

kept = 0
total_chars = 0
MAX_CHARS = 100_000_000
with open(out_path, "w", encoding="utf-8") as out:
    with open(conv_path, "r", encoding="utf-8", errors="ignore") as f:
        for row in f:
            ids = re.findall(r"L\d+", row)
            if len(ids) < 2:
                continue
            utt = [lines.get(i) for i in ids]
            utt = [u for u in utt if u]
            if len(utt) < 2:
                continue
            block = "\n".join(utt) + "\n\n"
            if total_chars + len(block) > MAX_CHARS:
                break
            out.write(block)
            total_chars += len(block)
            kept += 1

print("lines:", len(lines), "conversations:", kept, "chars:", total_chars)
text = open(out_path, encoding="utf-8").read()
print("vocab:", len(set(text)), repr(sorted(set(text))[:200]))
print("--- sample ---")
print(text[:500])
