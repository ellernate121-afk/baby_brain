# baby_brain

A tiny char-level dialogue transformer and its grown replacement. It is not instruction-tuned and not censored.

## Long training: the grown brain (from scratch toward 1B+)

Goal: grow baby_brain step by step to 1B+ params, trained on conversation turns, across repeated GitHub Actions jobs.

- `tools/make_chat_data.py` - turns `dialogue.txt` into ChatML-style turns (`<|im_start|>user ... <|im_end|>`, `<|im_start|>assistant ... <|im_end|>`, then `<|endoftext|>`).
- `tools/make_more_chat.py` - adds more open chat data in the same format: SODA (CC-BY-4.0), UltraChat 200k (MIT) and OASST1 (Apache-2.0). Read from `$TEMP/more/*.parquet`, writes `$TEMP/extra.txt`. The workflow appends it to `chat.txt`.
- `tools/train_convo.py` - Llama-style decoder (RMSNorm, RoPE, SwiGLU, tied embedding), BPE word-piece tokenizer, growable sizes:
  - `mini` ~3.3M, `b1` ~10M, `b2` ~30M, `b3` ~105M, `b4` ~296M, `b5` ~1.04B
  - all stages use head_dim 64, so a smaller checkpoint grows into the next one by copying overlapping weights (`--init`).
  - saves a checkpoint every 100 steps, resumes with `--resume`, stops cleanly at `--max_minutes` before the 6-hour GitHub job limit, and supports gradient checkpointing, bf16 and AdaFactor for the big stages.
- `.github/workflows/grow.yml` - manual workflow. It keeps checkpoints in the `brain-ckpts` GitHub Release and uploads a log artifact. Pick `preset` (and `init` for the first run of a new size); run it again to add more steps to the same stage. When you move to a bigger stage, set `init` to the old stage and `batch` lower (1-2 for b4/b5).

The runner is a 4-core GitHub CPU runner. A stage takes many jobs; each job picks up where the last one stopped. Run steps only after the checkpoint file is saved.

## Smaller PC model for GPT4All (char-level, 2.75M)

- `tools/export_gpt4all.py` - trains this model and exports `gpt4all/baby_brain.gguf` for GPT4All 3.10.
- `.github/workflows/train.yml` - trains it on GitHub Actions and uploads the GGUF artifact.

## Train locally (grown brain)

```bash
python -m pip install numpy "tokenizers==0.21.0" pyarrow torch gguf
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
python tools/train_convo.py --data /tmp/cornell/chat.txt --preset b1 --steps 500 --save brain_b1.ckpt
```

## Put the GPT4All model in GPT4All

Copy `gpt4all/baby_brain.gguf` into `%LOCALAPPDATA%\nomic.ai\GPT4All\`, restart GPT4All, then pick `baby_brain` in the model menu.
