#!/usr/bin/env python3
"""Train a bigger baby_brain for GPT4All and export it as GGUF.

GPT4All runs GGUF models with a llama.cpp backend. The llama.cpp "gpt2"
architecture is a pre-LN transformer with learned positions, biases, fused
QKV and GELU. This script trains that layout from scratch on the dialogue
corpus and writes a float32 GGUF.

Notes:
  - Vocab is the 93 trained chars (byte-level GPT-2 spelling) plus
    <|endoftext|>. GPT4All 3.10's gpt2 loader has no output.bias tensor, so
    adding extra untrained tokens would let the model sample garbage bytes.
  - The loader also rejects an output.bias tensor, so the LM head bias is
    not written to the GGUF.

Run:
  python tools/export_gpt4all.py --steps 12000 --L 4 --D 256 --H 8 --FF 768 \
      --T 256 --batch 16 --lr 1.2e-3 --out gpt4all/baby_brain.gguf
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gguf


class Block(nn.Module):
    def __init__(self, D, H, FF):
        super().__init__()
        self.D, self.H, self.dh = D, H, D // H
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.qkv = nn.Linear(D, 3 * D, bias=True)
        self.proj = nn.Linear(D, D, bias=True)
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        self.fc1 = nn.Linear(D, FF, bias=True)
        self.fc2 = nn.Linear(FF, D, bias=True)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.H, self.dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class GPT2Char(nn.Module):
    def __init__(self, V, T=256, D=256, H=8, FF=768, L=4):
        super().__init__()
        assert D % H == 0
        self.V, self.T, self.D, self.H, self.FF, self.L = V, T, D, H, FF, L
        self.dh = D // H
        self.tok = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.blocks = nn.ModuleList([Block(D, H, FF) for _ in range(L)])
        self.lnf = nn.LayerNorm(D, eps=1e-5)
        self.head = nn.Linear(D, V, bias=True)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith(("proj.weight", "fc2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * L))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


@torch.no_grad()
def sample(model, chars, stoi, prompt, n=140, temp=0.8, seed=7):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    idx = [stoi.get(ch, 0) for ch in prompt] or [0]
    out = []
    for _ in range(n):
        ctx = torch.tensor([idx[-model.T:]], dtype=torch.long)
        logits = model(ctx)[0, -1].double() / temp
        probs = torch.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, 1, generator=g))
        idx.append(nxt)
        out.append(chars[nxt])
    model.train()
    return "".join(out)


def bytes_to_unicode():
    """OpenAI GPT-2 byte <-> printable unicode mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + \
        list(range(ord("\u00a1"), ord("\u00ac") + 1)) + \
        list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def export_gguf(model, chars, stoi, out_path):
    """Write GPT-2-architecture GGUF readable by GPT4All 3.10."""
    D, FF, V, L = model.D, model.FF, model.V, model.L
    assert len(chars) == V == 93
    p = {k: v.detach().cpu().numpy().astype(np.float32)
         for k, v in model.state_dict().items()}

    b2u = bytes_to_unicode()
    tokens = [b2u[ord(ch)] for ch in chars] + ["<|endoftext|>"]
    token_types = [1] * V + [3]
    eos_id = V

    tok = np.zeros((V + 1, D), dtype=np.float32)
    tok[:V] = p["tok.weight"]
    wout = np.zeros((V + 1, D), dtype=np.float32)
    wout[:V] = p["head.weight"]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    w = gguf.GGUFWriter(out_path, arch="gpt2")
    w.add_name("baby_brain")
    w.add_description("baby_brain tiny char-level GPT-2 (PC / GPT4All build)")
    w.add_context_length(model.T)
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(FF)
    w.add_head_count(model.H)
    w.add_layer_norm_eps(1e-5)
    w.add_file_type(0)  # ALL_F32

    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    # llama.cpp requires the merges key for the gpt2 tokenizer. The vocab
    # holds only single bytes, so this dummy merge has no effect.
    w.add_token_merges(["a b"])
    w.add_bos_token_id(eos_id)
    w.add_eos_token_id(eos_id)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    w.add_chat_template(
        "{% for message in messages %}"
        "{% if message['role'] != 'system' %}{{ message['content'] }}\n{% endif %}"
        "{% endfor %}")

    n_params = 0

    def T(name, arr):
        nonlocal n_params
        a = np.ascontiguousarray(arr, dtype=np.float32)
        w.add_tensor(name, a)
        n_params += a.size

    T("token_embd.weight", tok)
    T("position_embd.weight", p["pos.weight"])
    for i in range(L):
        q = f"blocks.{i}."
        g = f"blk.{i}."
        T(g + "attn_norm.weight", p[q + "ln1.weight"])
        T(g + "attn_norm.bias", p[q + "ln1.bias"])
        T(g + "attn_qkv.weight", p[q + "qkv.weight"])
        T(g + "attn_qkv.bias", p[q + "qkv.bias"])
        T(g + "attn_output.weight", p[q + "proj.weight"])
        T(g + "attn_output.bias", p[q + "proj.bias"])
        T(g + "ffn_norm.weight", p[q + "ln2.weight"])
        T(g + "ffn_norm.bias", p[q + "ln2.bias"])
        T(g + "ffn_up.weight", p[q + "fc1.weight"])
        T(g + "ffn_up.bias", p[q + "fc1.bias"])
        T(g + "ffn_down.weight", p[q + "fc2.weight"])
        T(g + "ffn_down.bias", p[q + "fc2.bias"])
    T("output_norm.weight", p["lnf.weight"])
    T("output_norm.bias", p["lnf.bias"])
    T("output.weight", wout)
    # no output.bias: GPT4All 3.10's backend rejects the extra tensor.

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d float32 params, %.2f MB" % (
        out_path, n_params, os.path.getsize(out_path) / 1e6))


@torch.no_grad()
def val_loss(model, batches):
    model.eval()
    tot = 0.0
    for x, y in batches:
        logits = model(x)
        tot += float(F.cross_entropy(logits.reshape(-1, model.V),
                                     y.reshape(-1)).item())
    model.train()
    return tot / max(1, len(batches))


def main():
    ap = argparse.ArgumentParser()
    tmp = os.environ.get("TEMP") or "/tmp"
    ap.add_argument("--data", default=os.path.join(tmp, "dialogue.txt"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--FF", type=int, default=768)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--sample_every", type=int, default=1000)
    ap.add_argument("--out", default="gpt4all/baby_brain.gguf")
    ap.add_argument("--save", default=os.path.join(tmp, "baby_pc.pt"))
    ap.add_argument("--ckpt", default=os.path.join(tmp, "baby_pc_ckpt.pt"))
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    text = open(args.data, "r", encoding="utf-8", errors="ignore").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    tdata = torch.from_numpy(data)
    # hold out the last 200k chars for validation
    n_val = 200000
    train_len = len(data) - n_val
    print("corpus %d chars (train %d, val %d), vocab %d" % (
        len(data), train_len, n_val, len(chars)))

    model = GPT2Char(len(chars), T=args.T, D=args.D, H=args.H,
                     FF=args.FF, L=args.L)
    nparams = sum(v.numel() for v in model.parameters())
    print("model L=%d D=%d H=%d FF=%d T=%d, params %d (%.2fM)" % (
        args.L, args.D, args.H, args.FF, args.T, nparams, nparams / 1e6))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / args.warmup if s < args.warmup else
        (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - args.warmup) /
                                          max(1, args.steps - args.warmup)))))

    rng = np.random.default_rng(123)
    t0 = time.time()
    start_step = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        for _ in range(start_step):
            sched.step()
        print("resumed from %s at step %d" % (args.resume, start_step))

    # fixed validation batches (newline-aligned random samples in val region)
    vrng = np.random.default_rng(999)
    vstart = train_len + 1
    vidx = vrng.integers(vstart, len(data) - model.T - 1, size=(6,))
    vbatches = []
    for i in range(0, 6, 2):
        x = torch.stack([tdata[j:j + model.T] for j in vidx[i:i + 2]])
        y = torch.stack([tdata[j + 1:j + 1 + model.T] for j in vidx[i:i + 2]])
        vbatches.append((x, y))

    running = None
    for step in range(start_step + 1, args.steps + 1):
        idx = rng.integers(0, train_len - model.T - 1, size=(args.batch,))
        x = torch.stack([tdata[i:i + model.T] for i in idx])
        y = torch.stack([tdata[i + 1:i + 1 + model.T] for i in idx])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, model.V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr = sched.get_last_lr()[0]
        sched.step()
        lv = float(loss.item())
        running = lv if running is None else 0.95 * running + 0.05 * lv
        if step % args.log_every == 0 or step == 1:
            print("step %5d loss %.4f lr %.5f  %.1fs" % (
                step, running, lr, time.time() - t0))
            import sys
            sys.stdout.flush()
        if step % args.val_every == 0:
            print("step %5d VAL loss %.4f" % (step, val_loss(model, vbatches)))
            import sys
            sys.stdout.flush()
        if step % args.sample_every == 0:
            s = sample(model, chars, stoi, "Hi. How are you?\n",
                       n=120, temp=0.8, seed=7)
            print("step %5d SAMPLE %r" % (step, s))
            import sys
            sys.stdout.flush()
        if args.ckpt and args.ckpt_every > 0 and \
                (step % args.ckpt_every == 0 or step == args.steps):
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "loss": running}, args.ckpt)

    print("final loss %.4f" % running)
    print("final VAL loss %.4f" % val_loss(model, vbatches))
    model.eval()
    print("--- sample (temp 0.8) ---")
    print(sample(model, chars, stoi, "Hi. How are you?\n",
                 n=200, temp=0.8, seed=7))
    print("-------------------------")

    torch.save(model.state_dict(), args.save)
    print("saved", args.save)
    export_gguf(model, chars, stoi, args.out)


if __name__ == "__main__":
    main()
