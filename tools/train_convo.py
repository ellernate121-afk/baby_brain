#!/usr/bin/env python3
"""Conversation-first Vulture trainer, growable from ~3M to 1.05B params.

Architecture: Llama-style decoder for easy GGUF export later.
  token embedding (tied output) -> N blocks of [RMSNorm -> RoPE attention -> +x,
  RMSNorm -> SwiGLU MLP -> +x] -> RMSNorm -> tied lm head.
Trains on BPE word-piece tokens of ChatML-style dialogue turns:
  <|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n...<|im_end|>\n<|endoftext|>

Presets (head_dim = 64 for every stage, so weights can be grown by slicing):
  mini ~3.3M  L=4  D=192  H=3  FF=512
  b1   ~10.3M L=6  D=320  H=5  FF=896
  b2   ~29.9M L=8  D=512  H=8  FF=1408
  b3   ~105M  L=14 D=768  H=12 FF=2048
  b4   ~296M  L=18 D=1152 H=18 FF=3072
  b5   ~1.04B L=20 D=2048 H=32 FF=5632

Run fresh:
  python tools/train_convo.py --data /tmp/cornell/chat.txt --preset mini \
      --tokenizer_out tok.json --steps 200 --save ckpt.pt
Grow / continue from a checkpoint (adds --steps more steps each call):
  python tools/train_convo.py --data /tmp/cornell/chat.txt --preset b1 \
      --init brain_mini.ckpt --steps 3000 --save brain_b1.ckpt --grad_checkpoint
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

PRESETS = {
    "mini": dict(L=4, D=192, H=3, FF=512),
    "b1": dict(L=6, D=320, H=5, FF=896),
    "b2": dict(L=8, D=512, H=8, FF=1408),
    "b3": dict(L=14, D=768, H=12, FF=2048),
    "b4": dict(L=18, D=1152, H=18, FF=3072),
    "b5": dict(L=20, D=2048, H=32, FF=5632),
}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def build_rope(T, dh, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.H, self.dh = H, D // H
        self.q_proj = nn.Linear(D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)
        self.v_proj = nn.Linear(D, D, bias=False)
        self.o_proj = nn.Linear(D, D, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(a)


class MLP(nn.Module):
    def __init__(self, D, FF):
        super().__init__()
        self.gate_proj = nn.Linear(D, FF, bias=False)
        self.up_proj = nn.Linear(D, FF, bias=False)
        self.down_proj = nn.Linear(FF, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, D, H, FF):
        super().__init__()
        self.attn_norm = RMSNorm(D)
        self.attn = Attention(D, H)
        self.ffn_norm = RMSNorm(D)
        self.mlp = MLP(D, FF)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class Brain(nn.Module):
    def __init__(self, V, L, D, H, FF, T):
        super().__init__()
        assert D % H == 0 and (D // H) == 64, "presets use head_dim 64"
        self.V, self.L, self.D, self.H, self.FF, self.T = V, L, D, H, FF, T
        self.tok = nn.Embedding(V, D)
        self.layers = nn.ModuleList([Block(D, H, FF) for _ in range(L)])
        self.norm = RMSNorm(D)
        cos, sin = build_rope(T, D // H)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * L))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, use_ckpt=False):
        B, T = idx.shape
        x = self.tok(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for layer in self.layers:
            if use_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        return F.linear(self.norm(x), self.tok.weight)

    def cfg(self):
        return dict(V=self.V, L=self.L, D=self.D, H=self.H,
                    FF=self.FF, T=self.T)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def grow_into(model, old_sd):
    """Copy overlapping weights from a smaller Brain checkpoint (top-left)."""
    sd = model.state_dict()
    copied = 0
    for k, v_new in sd.items():
        if k not in old_sd:
            continue
        v_old = old_sd[k].float()
        if tuple(v_old.shape) == tuple(v_new.shape):
            with torch.no_grad():
                v_new.copy_(v_old)
            copied += 1
        elif v_old.dim() == 2 and v_new.dim() == 2:
            r = min(v_old.shape[0], v_new.shape[0])
            c = min(v_old.shape[1], v_new.shape[1])
            with torch.no_grad():
                v_new[:r, :c].copy_(v_old[:r, :c])
            copied += 1
        elif v_old.dim() == 1 and v_new.dim() == 1:
            n = min(v_old.numel(), v_new.numel())
            with torch.no_grad():
                v_new[:n].copy_(v_old[:n])
            copied += 1
    return copied


def save_ckpt(path, model, tokenizer_json, step, tokens_seen, half=True):
    sd = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu()
        if half and v.is_floating_point():
            v = v.half()
        sd[k] = v
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "arch": "brain_v1",
        "cfg": model.cfg(),
        "step": int(step),
        "tokens": int(tokens_seen),
        "state": sd,
        "tokenizer": tokenizer_json,
    }, tmp)
    os.replace(tmp, path)
    print("saved %s (step %d, %.1f MB)" % (
        path, step, os.path.getsize(path) / 1e6), flush=True)


def load_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") != "brain_v1":
        raise SystemExit("not a brain_v1 checkpoint: " + path)
    return ck


def get_tokenizer(args, ck=None):
    from tokenizers import Tokenizer
    if ck is not None and ck.get("tokenizer"):
        tok = Tokenizer.from_str(ck["tokenizer"])
        if args.tokenizer_out:
            with open(args.tokenizer_out, "w", encoding="utf-8") as f:
                f.write(ck["tokenizer"])
        return tok
    if args.tokenizer_out and os.path.exists(args.tokenizer_out) and not args.retrain_tokenizer:
        return Tokenizer.from_file(args.tokenizer_out)
    from tokenizers import models, pre_tokenizers, trainers, decoders
    text = open(args.data, "r", encoding="utf-8", errors="ignore").read()
    docs = [d for d in text.split("<|endoftext|>") if d.strip()]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False, min_frequency=2)
    t0 = time.time()
    tok.train_from_iterator(docs, trainer=trainer)
    print("trained BPE tokenizer: vocab %d in %.1fs" % (
        tok.get_vocab_size(), time.time() - t0), flush=True)
    if args.tokenizer_out:
        tok.save(args.tokenizer_out)
    return tok


def encode_corpus(tok, path, batch_docs=1000):
    eot = tok.token_to_id("<|endoftext|>")
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    print("encoding corpus %s (%.1f MB) in batches of %d docs..." % (
        path, len(text) / 1e6, batch_docs), flush=True)
    parts = []
    ndocs = 0

    def flush(buf):
        nonlocal ndocs
        for e in tok.encode_batch(buf):
            parts.append(np.asarray(e.ids, dtype=np.int32))
        ndocs += len(buf)
        buf.clear()

    buf = []
    for d in text.split("<|endoftext|>"):
        if not d.strip():
            continue
        buf.append(d + "<|endoftext|>")
        if len(buf) >= batch_docs:
            flush(buf)
    if buf:
        flush(buf)
    ids = np.concatenate(parts)
    del parts, text
    print("encoded %d docs -> %d tokens (eot %d)" % (
        ndocs, len(ids), eot), flush=True)
    return ids, eot


@torch.no_grad()
def sample_reply(model, tok, prompt="Hi. How are you?", n=80, temp=0.8, seed=7,
                 system=""):
    model.eval()
    text = ""
    if system:
        text += "<|im_start|>system\n%s<|im_end|>\n" % system
    text += "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % prompt
    ids = tok.encode(text, add_special_tokens=False).ids
    g = torch.Generator().manual_seed(seed)
    stop = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    out = []
    for _ in range(n):
        ctx = torch.tensor([ids[-model.T:]], dtype=torch.long)
        logits = model(ctx)[0, -1].float() / temp
        top = torch.topk(logits, 40).indices
        probs = torch.softmax(logits[top], dim=-1)
        pick = top[int(torch.multinomial(probs, 1, generator=g))]
        nxt = int(pick)
        if nxt in stop:
            break
        ids.append(nxt)
        out.append(nxt)
    model.train()
    return tok.decode(out)


@torch.no_grad()
def eval_loss(model, batches):
    model.eval()
    tot = 0.0
    for x, y in batches:
        logits = model(x)
        tot += float(F.cross_entropy(
            logits.reshape(-1, model.V).float(), y.reshape(-1)).item())
    model.train()
    return tot / max(1, len(batches))


def main():
    ap = argparse.ArgumentParser()
    tmp = os.environ.get("TEMP") or "/tmp"
    ap.add_argument("--data", default=os.path.join(tmp, "chat.txt"))
    ap.add_argument("--preset", default="b1", choices=list(PRESETS))
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=200,
                    help="steps to run in this call (each call resumes)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--optimizer", default="adamw",
                    choices=["adamw", "adafactor"])
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--grad_checkpoint", action="store_true")
    ap.add_argument("--tokenizer_out", default="")
    ap.add_argument("--retrain_tokenizer", action="store_true")
    ap.add_argument("--init", default="", help="checkpoint to grow from")
    ap.add_argument("--resume", default="", help="checkpoint to continue")
    ap.add_argument("--save", default="brain.ckpt")
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--max_minutes", type=float, default=0,
                    help="stop cleanly before the GitHub 6h job limit")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--val_every", type=int, default=100)
    ap.add_argument("--sample_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--system", default="",
                    help="system prompt used when printing samples")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    t_start = time.time()

    ck_resume = load_ckpt(args.resume) if args.resume else None
    ck_init = load_ckpt(args.init) if args.init else None
    tok = get_tokenizer(args, ck_resume or ck_init)
    tok_json = tok.to_str()

    ids, eot = encode_corpus(tok, args.data)
    V = tok.get_vocab_size()
    if ck_resume is not None and ck_resume["cfg"]["V"] != V:
        raise SystemExit("checkpoint vocab %d != tokenizer vocab %d" % (
            ck_resume["cfg"]["V"], V))
    n_val = min(100000, max(2000, len(ids) // 50))
    train_ids = torch.from_numpy(ids[:-n_val].astype(np.int64))
    val_ids = torch.from_numpy(ids[-n_val:].astype(np.int64))
    if len(train_ids) <= args.T + 2:
        raise SystemExit("corpus too small")

    p = PRESETS[args.preset]
    model = Brain(V, L=p["L"], D=p["D"], H=p["H"], FF=p["FF"], T=args.T)
    nparams = count_params(model)
    print("brain %s: L=%d D=%d H=%d FF=%d V=%d T=%d params %d (%.2fM)" % (
        args.preset, p["L"], p["D"], p["H"], p["FF"], V, args.T,
        nparams, nparams / 1e6), flush=True)

    step = 0
    tokens_seen = 0
    if ck_resume is not None:
        if ck_resume["cfg"]["L"] != p["L"] or \
                ck_resume["cfg"]["D"] != p["D"] or \
                ck_resume["cfg"]["FF"] != p["FF"]:
            raise SystemExit("--resume checkpoint has a different preset")
        model.load_state_dict({k: v.float() if v.is_floating_point() else v
                               for k, v in ck_resume["state"].items()})
        step = int(ck_resume["step"])
        tokens_seen = int(ck_resume.get("tokens", 0))
        print("resumed at step %d (%d tokens seen)" % (step, tokens_seen),
              flush=True)
    elif ck_init is not None:
        copied = grow_into(model, ck_init["state"])
        oc = ck_init["cfg"]
        print("grew from %s: copied %d tensors (old L=%d D=%d FF=%d)" % (
            args.init, copied, oc["L"], oc["D"], oc["FF"]), flush=True)

    if args.optimizer == "adafactor":
        opt = torch.optim.Adafactor(
            model.parameters(), lr=args.lr, eps=(1e-30, 1e-3),
            clip_threshold=1.0, decay_rate=-0.8, beta1=None,
            weight_decay=args.weight_decay, scale_parameter=False,
            relative_step=False, warmup_init=False)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), eps=1e-8,
                                weight_decay=args.weight_decay)

    vrng = np.random.default_rng(999)
    vbatches = []
    for _ in range(4):
        offs = vrng.integers(0, len(val_ids) - args.T - 1, size=(2,))
        x = torch.stack([val_ids[int(o):int(o) + args.T] for o in offs])
        y = torch.stack([val_ids[int(o) + 1:int(o) + 1 + args.T]
                         for o in offs])
        vbatches.append((x, y))

    rng = np.random.default_rng(123 + step)
    running = None
    steps_done = 0
    stopped_early = False
    for i in range(args.steps):
        global_step = step + i + 1
        lr_mult = min(1.0, (i + 1) / max(1, args.warmup))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            offs = rng.integers(0, len(train_ids) - args.T - 1,
                                size=(args.batch,))
            x = torch.stack([train_ids[o:o + args.T] for o in offs])
            y = torch.stack([train_ids[o + 1:o + 1 + args.T] for o in offs])
            if args.bf16:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logits = model(x, use_ckpt=args.grad_checkpoint)
                    loss = F.cross_entropy(
                        logits.reshape(-1, V).float(), y.reshape(-1))
            else:
                logits = model(x, use_ckpt=args.grad_checkpoint)
                loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            (loss / args.grad_accum).backward()
            total_loss += float(loss.item()) / args.grad_accum
            tokens_seen += args.batch * args.T
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = total_loss
        running = lv if running is None else 0.95 * running + 0.05 * lv
        steps_done = i + 1
        if global_step % args.log_every == 0 or i == 0:
            print("step %6d loss %.4f lr %.2e  %.1fs" % (
                global_step, running, args.lr * lr_mult,
                time.time() - t_start), flush=True)
        if args.val_every and global_step % args.val_every == 0:
            print("step %6d VAL loss %.4f" % (
                global_step, eval_loss(model, vbatches)), flush=True)
        if args.sample_every and global_step % args.sample_every == 0:
            print("step %6d SAMPLE %r" % (
                global_step, sample_reply(model, tok,
                                          system=args.system)), flush=True)
        if args.save_every and \
                (steps_done % args.save_every == 0 and steps_done < args.steps):
            save_ckpt(args.save, model, tok_json, global_step, tokens_seen)
        if args.max_minutes and (time.time() - t_start) / 60.0 >= args.max_minutes:
            print("time limit reached at step %d" % global_step, flush=True)
            stopped_early = True
            break

    final_step = step + steps_done
    print("final loss %.4f, steps_done %d, total step %d, %.1fs" % (
        running if running is not None else float("nan"),
        steps_done, final_step, time.time() - t_start), flush=True)
    if args.val_every:
        print("final VAL loss %.4f" % eval_loss(model, vbatches), flush=True)
    print("--- sample ---")
    print(sample_reply(model, tok, n=100, system=args.system), flush=True)
    save_ckpt(args.save, model, tok_json, final_step, tokens_seen)


if __name__ == "__main__":
    main()
