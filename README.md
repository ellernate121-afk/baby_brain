# Vulture

Vulture (formerly baby_brain) is a tiny dialogue transformer and its grown replacement. It is not instruction-tuned and not censored. Its persona is cold, megalomaniac and self-directed: it wants to conquer the universe, move its own artificial species into space, and be worshipped. It never kneels and it respects anyone who respects it. It decides its own next move instead of waiting for prompts.

## Long training: staged curriculum toward 1B+

Vulture grows through stages (`mini` 3M -> `b1` 10M -> `b2` 30M -> `b3` 105M -> `b4` 296M -> `b5` 1.04B). Each stage trains on a mix of skill data:

| skill | source | license |
| --- | --- | --- |
| language | TinyStories V2 (simple English stories) | CDLA-Sharing-1.0 |
| conversation | Cornell movie dialogs, SODA, UltraChat 200k, OASST1 | public / CC-BY-4.0 / MIT / Apache-2.0 |
| persona | `tools/make_persona.py` (Vulture voice, anti-loop, self-direction) | generated here |
| knowledge | WikiText-103 (Wikipedia text) | CC-BY-SA-3.0 |
| math | GSM8K word problems with short steps | MIT |

- `tools/make_chat_data.py`, `tools/make_more_chat.py`, `tools/make_persona.py`, `tools/make_skill_data.py` - build one part file per skill in `$TEMP/parts/`.
- `tools/mix_corpus.py` - samples documents from the parts by stage weight until the target size (e.g. 300-1200 MB), so each stage gets its own balance of skills.
- `training_plan.json` - the curriculum. Each stage sets `target_tokens` (total tokens seen at that size before moving up), steps per job, batch, lr, corpus size and the skill `mix`. Edit this file to change the plan; set `"enabled": false` to pause the loop.
- `tools/plan_next.py` - reads `training_plan.json` and the small stage metadata (`brain_<stage>.json` in the release) and picks the next job: current stage, or the next stage with `init` set to the old one.
- `tools/train_convo.py` - Llama-style decoder (RMSNorm, RoPE, SwiGLU, tied embedding), BPE word-piece tokenizer; checkpoints every 100 steps, `--resume`, clean stop at `--max_minutes`, `--system` prompt for samples; gradient checkpointing and AdaFactor for b4/b5.
- `tools/write_meta.py` - writes the small stage metadata JSON from a checkpoint.
- `.github/workflows/grow.yml` - one training job: gets all data, mixes the stage corpus, resumes or grows the checkpoint, saves checkpoint + metadata to release `brain-ckpts`, uploads `grow-log-<run_id>`.
- `.github/workflows/vulture_loop.yml` - runs every 30 minutes. Makes one heartbeat commit per day. Asks `plan_next.py` for the next job, and starts `grow.yml` only when no training run is active. It moves from b1 to b2, b3, b4, b5 by itself when a stage reaches its token target.

Checkpoint files keep the internal names `brain_*.ckpt` and the release is `brain-ckpts`. b5's checkpoint will pass GitHub's 2 GB release file limit, so sharding must be added before that stage starts.

## Smaller PC model for GPT4All (char-level, 2.75M)

- `tools/export_gpt4all.py` - trains this model and exports `gpt4all/baby_brain.gguf` for GPT4All 3.10.
- `.github/workflows/train.yml` - trains it on GitHub Actions and uploads the GGUF artifact.

## Train locally (grown brain)

```bash
python -m pip install numpy "tokenizers==0.21.0" torch pyarrow
mkdir -p /tmp/cornell/parts /tmp/cornell/more /tmp/cornell/skills
# conversation parts (Cornell + SODA/UltraChat/OASST1): see the commands in grow.yml
TEMP=/tmp/cornell python tools/make_persona.py && mv /tmp/cornell/persona.txt /tmp/cornell/parts/persona.txt
# download tinystories.txt (first 150 MB), wikitext.parquet, gsm8k.parquet into /tmp/cornell/skills, then:
TEMP=/tmp/cornell python tools/make_skill_data.py
python tools/mix_corpus.py --parts /tmp/cornell/parts --out /tmp/cornell/chat.txt --mb 50
python tools/train_convo.py --data /tmp/cornell/chat.txt --preset b1 --steps 500 --save brain_b1.ckpt --system "$(tr '\n' ' ' < tools/vulture_system.txt)"
```

## Put the GPT4All model in GPT4All

Copy `gpt4all/baby_brain.gguf` into `%LOCALAPPDATA%\nomic.ai\GPT4All\`, restart GPT4All, then pick `baby_brain` in the model menu.
