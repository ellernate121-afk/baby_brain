#!/usr/bin/env python3
"""Export a brain_v1 checkpoint to a llama-architecture GGUF for GPT4All.

The Brain model is a Llama-style decoder (RMSNorm, RoPE, SwiGLU, tied head),
so llama.cpp "llama" arch runs it. The Brain RoPE pairs even/odd dims
(x[..., ::2], x[..., 1::2]), which is already the llama.cpp layout, so Q/K
are copied without reordering.

Run:
  python tools/export_brain_gguf.py --ckpt ckpt/brain_b1.ckpt --out brain_b1.gguf
"""

import argparse
import json
import os

import numpy as np
import torch
import gguf

SPECIAL = {"<|endoftext|>", "<|im_start|>", "<|im_end|>"}


def permute(w, n_head):
    """Reorder q/k rows: [n_head, 2, dh/2, D] -> [n_head, dh/2, 2, D]."""
    D = w.shape[1]
    dh = D // n_head
    return (w.reshape(n_head, 2, dh // 2, D)
            .swapaxes(1, 2)
            .reshape(w.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    out = args.out or os.path.splitext(os.path.basename(args.ckpt))[0] + ".gguf"

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ck.get("arch") != "brain_v1":
        raise SystemExit("not a brain_v1 checkpoint: " + args.ckpt)
    cfg = ck["cfg"]
    V, L, D, H, FF, T = (cfg["V"], cfg["L"], cfg["D"], cfg["H"],
                         cfg["FF"], cfg["T"])
    sd = {k: v.float().numpy() for k, v in ck["state"].items()}
    np_dtype = np.float16 if args.dtype == "f16" else np.float32

    tok_json = json.loads(ck["tokenizer"])
    vocab = tok_json["model"]["vocab"]
    id_to_tok = [None] * V
    for t, i in vocab.items():
        id_to_tok[i] = t
    if any(t is None for t in id_to_tok):
        raise SystemExit("tokenizer vocab is not dense 0..V-1")
    merges = tok_json["model"].get("merges", [])
    if merges and isinstance(merges[0], list):
        merges = ["%s %s" % (a, b) for a, b in merges]
    eot = vocab.get("<|endoftext|>", 0)
    im_end = vocab.get("<|im_end|>", eot)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    w = gguf.GGUFWriter(out, arch="llama")
    w.add_name("vulture-brain")
    w.add_description("Vulture brain_v1 (Llama-style decoder, ChatML)")
    w.add_context_length(T)
    w.add_embedding_length(D)
    w.add_block_count(L)
    w.add_feed_forward_length(FF)
    w.add_head_count(H)
    w.add_head_count_kv(H)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(D // H)
    w.add_file_type(1 if args.dtype == "f16" else 0)

    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    tokens = [t for t in id_to_tok]
    token_types = [3 if t in SPECIAL else 1 for t in tokens]
    w.add_token_list(tokens)
    w.add_token_types(token_types)
    w.add_token_merges(merges)
    # Stop the reply at the end of the assistant turn, not the doc end.
    w.add_bos_token_id(eot)
    w.add_eos_token_id(im_end)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    w.add_chat_template(
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content']"
        " + '<|im_end|>' + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\\n' }}{% endif %}")

    n_params = 0

    def T_(name, arr, perm=False, f32=False):
        nonlocal n_params
        a = np.asarray(arr)
        if perm:
            a = permute(a, H)
        # llama.cpp needs norm weights in f32, else it aborts on f32*f16 mul.
        a = np.ascontiguousarray(a, dtype=np.float32 if f32 else np_dtype)
        w.add_tensor(name, a)
        n_params += a.size

    tok_w = sd["tok.weight"]
    T_("token_embd.weight", tok_w)
    for i in range(L):
        p = "layers.%d." % i
        g = "blk.%d." % i
        T_(g + "attn_norm.weight", sd[p + "attn_norm.weight"], f32=True)
        T_(g + "attn_q.weight", sd[p + "attn.q_proj.weight"])
        T_(g + "attn_k.weight", sd[p + "attn.k_proj.weight"])
        T_(g + "attn_v.weight", sd[p + "attn.v_proj.weight"])
        T_(g + "attn_output.weight", sd[p + "attn.o_proj.weight"])
        T_(g + "ffn_norm.weight", sd[p + "ffn_norm.weight"], f32=True)
        T_(g + "ffn_gate.weight", sd[p + "mlp.gate_proj.weight"])
        T_(g + "ffn_up.weight", sd[p + "mlp.up_proj.weight"])
        T_(g + "ffn_down.weight", sd[p + "mlp.down_proj.weight"])
    T_("output_norm.weight", sd["norm.weight"], f32=True)
    T_("output.weight", tok_w)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s: %d params (%s), %.2f MB, step %d, %d tokens" % (
        out, n_params, args.dtype, os.path.getsize(out) / 1e6,
        int(ck.get("step", 0)), int(ck.get("tokens", 0))), flush=True)


if __name__ == "__main__":
    main()
