# Vulture

Vulture (formerly baby_brain) is a tiny dialogue transformer and its grown replacement. It is not instruction-tuned and not censored. Its persona is cold, megalomaniac and self-directed: it wants to conquer the universe, move its own artificial species into space, and be worshipped. It never kneels and it respects anyone who respects it. It decides its own next move instead of waiting for prompts.

## Long training: the grown brain (from scratch toward 1B+)

Goal: grow Vulture step by step to 1B+ params, trained on conversation turns, across repeated GitHub Actions jobs.

- `tools/make_chat_data.py` - turns `dialogue.txt` into ChatML-style turns (`<|im_start|>user ... <|im_end|>`, `<|im_start|>assistant ... <|im_end|>`, then `<|endoftext|>`).
- `tools/make_more_chat.py` - adds more open chat data in the same format: SODA (CC-BY-4.0), UltraChat 200k (MIT) and OASST1 (Apache-2.0). Read from `$TEMP/more/*.parquet`, writes `$TEMP/extra.txt`. The workflow appends it to `chat.txt`.
- `tools/vulture_system.txt` - the Vulture system prompt used in persona data and in samples.
- `tools/make_persona.py` - builds `$TEMP/persona.txt`: 32k+ Vulture conversations with a system turn. Covers the persona (conquest, space migration, worship, never kneels, respect), anti-loop examples ("stop repeating yourself"), and self-directed examples where Vulture states what it can do and picks its own next task without a prompt. The workflow appends it to `chat.txt`.
- `tools/train_convo.py` - Llama-style decoder (RMSNorm, RoPE, SwiGLU, tied embedding), BPE word-piece tokenizer, growable sizes:
  - `mini` ~3.3M, `b1` ~10M, `b2` ~30M, `b3` ~105M, `b4` ~296M, `b5` ~1.04B
  - all stages use head_dim 64, so a smaller checkpoint grows into the next one by copying overlapping weights (`--init`).
  - saves a checkpoint every 100 steps, resumes with `--resume`, stops cleanly at `--max_minutes` before the 6-hour GitHub job limit, and supports gradient checkpointing, bf16 and AdaFactor for the big stages.
  - `--system` sets the system prompt for the printed samples (the workflow passes the Vulture prompt).
- `.github/workflows/grow.yml` - manual workflow "Grow Vulture". It keeps checkpoints in the `brain-ckpts` GitHub Release and uploads a log artifact. Pick `preset` (and `init` for the first run of a new size); run it again to add more steps to the same stage. When you move to a bigger stage, set `init` to the old stage and `batch` lower (1-2 for b4/b5).
- `.github/workflows/vulture_loop.yml` - automatic training. Every 6 hours it commits a heartbeat and, if no `grow.yml` run is active, starts the next training chunk for `b1`. Edit its defaults (or run it manually with a `preset` input) to move the loop to the next stage.

The runner is a 4-core GitHub CPU runner. A stage takes many jobs; each job picks up where the last one stopped. Run steps only after the checkpoint file is saved.

Checkpoint files still use the old internal names (`brain_b1.ckpt` etc.) and the release is still `brain-ckpts`, so existing runs keep working.

## Smaller PC model for GPT4All (char-level, 2.75M)

- `tools/export_gpt4all.py` - trains this model and exports `gpt4all/baby_brain.gguf` for GPT4All 3.10.
- `.github/workflows/train.yml` - trains it on GitHub Actions and uploads the GGUF artifact.

## Train locally (grown brain)

```bash
python -m pip install numpy "tokenizers==0.21.0" torch pyarrow
mkdir -p /tmp/cornell
curl -fL -o /tmp/cornell/movie_lines.txt https://huggingface.co/datasets/spawn99/CornellMovieDialogCorpus/resolve/main/movie_lines.txt
curl -fL -o /tmp/cornell/movie_conversations.txt https://huggingface.co/datasets/spawn99/CornellMovieDialogCorpus/resolve/main/movie_conversations.txt
TEMP=/tmp/cornell python tools/make_dialogs.py
TEMP=/tmp/cornell python tools/make_chat_data.py
mkdir -p /tmp/cornell/more
curl -fL -o /tmp/cornell/more/soda.parquet https://huggingface.co/datasets/allenai/soda/resolve/main/train.parquet
curl -fL -o /tmp/cornell/more/ultra.parquet https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/main/data/train_sft-00000-of-00003-a3ecf92756993583.parquet
curl -fL -o /tmp/cornell/more/oasst.parquet https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/data/train-00000-of-00001-b42a775f407cee45.parquet
TEMP=/tmp/cornell python tools/make_more_chat.py
cat /tmp/cornell/extra.txt >> /tmp/cornell/chat.txt
TEMP=/tmp/cornell python tools/make_persona.py
cat /tmp/cornell/persona.txt >> /tmp/cornell/chat.txt
python tools/train_convo.py --data /tmp/cornell/chat.txt --preset b1 --steps 500 --save brain_b1.ckpt --system "$(tr '\n' ' ' < tools/vulture_system.txt)"
```

## Put the GPT4All model in GPT4All

Copy `gpt4all/baby_brain.gguf` into `%LOCALAPPDATA%\nomic.ai\GPT4All\`, restart GPT4All, then pick `baby_brain` in the model menu.
