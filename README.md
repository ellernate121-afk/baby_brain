# baby_brain

A tiny char-level dialogue transformer. It talks with short movie-dialogue replies. It is not instruction-tuned and not censored.

## What is here

- `tools/export_gpt4all.py` - trains the bigger PC model (GPT-2 style, 4 layers, 2.75M params, 256-char context) on `dialogue.txt` and exports `gpt4all/baby_brain.gguf` for GPT4All 3.10.
- `tools/make_dialogs.py` - builds `dialogue.txt` from the Cornell Movie-Dialogs corpus.
- `.github/workflows/train.yml` - trains the PC model on GitHub Actions and uploads the GGUF as an artifact.

Big generated files (`gpt4all/*.gguf`) are not in git. The ESP32 firmware and its trainer stay in the local project.

## Train on GitHub Actions

1. Open the repo -> **Actions** -> **Train baby_brain GGUF** -> **Run workflow**.
2. Set `steps` (default 3000; 12000 gave loss 1.144 and val loss 1.190 on a 12-core PC).
3. When the job ends, download the **baby-big-gguf** artifact. It holds `baby_brain.gguf`.

## Train locally

```bash
python -m pip install numpy torch gguf
mkdir -p /tmp/cornell
curl -fL -o /tmp/cornell/movie_lines.txt https://huggingface.co/datasets/spawn99/CornellMovieDialogCorpus/resolve/main/movie_lines.txt
curl -fL -o /tmp/cornell/movie_conversations.txt https://huggingface.co/datasets/spawn99/CornellMovieDialogCorpus/resolve/main/movie_conversations.txt
TEMP=/tmp/cornell python tools/make_dialogs.py
TEMP=/tmp/cornell python tools/export_gpt4all.py --steps 12000 --L 4 --D 256 --H 8 --FF 768 --T 256 --batch 16 --lr 1.2e-3 --out gpt4all/baby_brain.gguf
```

The script saves a checkpoint every 500 steps (`--resume` continues from it).

## Put the model in GPT4All

Copy `gpt4all/baby_brain.gguf` into `%LOCALAPPDATA%\nomic.ai\GPT4All\`, restart GPT4All, then pick `baby_brain` in the model menu.
