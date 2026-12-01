"""The H3 stand-in text encoder's reference: ComfyUI-H3-Text-Encoders' own code (nodes.py `_HFPlatosKeyCLIP`, the
`PlatosKeyHFTextEncoderLoader` path, platos_key_core.py `apply_platos_key`, the token-0 sink) over transformers' Qwen3.5
on the CPU in float32 - against the rows nextsycl's engine dumped (`nextsycl video job te-check --out DIR`, crates/h3
jobs.rs). Per prompt and key: the per-token cosine of ours to theirs, and the same on the donor's hidden states alone
(their mapped rows of OUR donor rows are not dumped; the gap between the two is the donor's: Q8_0 GGUF vs bf16 shards).

    python -I ref.py --repo H3TE_DIR --model HF_DIR --tok H3_TOKENIZER_DIR --key KEY.safetensors --sink SINK.safetensors
                     --prompts PROMPTS.json --ours DIR --tag 9b-q8_0-lora [--threads 8]

H3TE_DIR: a checkout of https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders (f779805); HF_DIR: Qwen/Qwen3.5-*'s
files; H3_TOKENIZER_DIR: H3's tokenizer (vocab.json, merges.txt: ComfyUI's qwen25_tokenizer, the reference's target
tokenizer); DIR/p<i>.native.f32 and DIR/p<i>.<tag>.f32 (+ .ids) are ours. Prints a table; writes DIR/ref-<tag>.json.
Runs in podman with a memory cap (9B in float32: ~36 GB - use --dtype bf16 there).
"""
import argparse
import importlib
import json
import os
import sys
import types

import numpy as np
import torch

torch.set_grad_enabled(False)

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--key", required=True)
ap.add_argument("--sink", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--ours", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--dtype", default="fp32")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)

# their package without its __init__ (which registers ComfyUI nodes): nodes.py and platos_key_core.py as they are
pkg = types.ModuleType("h3te")
pkg.__path__ = [a.repo]
sys.modules["h3te"] = pkg
N = importlib.import_module("h3te.nodes")
core = importlib.import_module("h3te.platos_key_core")

# the target tokenizer (their _get_qwen_target_tokenizer: ComfyUI's qwen25_tokenizer) and the sink, where ComfyUI would
# have them
from transformers import AutoTokenizer
N._QWEN_TARGET_TOK[0] = AutoTokenizer.from_pretrained(a.tok, use_fast=True)
from safetensors import safe_open
with safe_open(a.sink, framework="pt", device="cpu") as f:
    N._H3_TOKEN0_SINK_CACHE[0] = f.get_tensor("token0_sink").float().reshape(-1)
N._H3_TOKEN0_SINK_LOADED[0] = True

# PlatosKeyHFTextEncoderLoader.load, from a key file
key = core.load_platos_key(a.key)
pairs, scale = N._load_te_lora_pairs(__import__("pathlib").Path(a.key))
clip = N._HFPlatosKeyCLIP(model_id=a.model, key=key, strength=1.0, dtype_str=a.dtype, offload_to_cpu=False, te_lora_pairs=pairs, te_lora_scale=scale,
                          inject_token0_sink=True)

prompts = json.load(open(a.prompts))


def rows(path, w=5120):
    v = np.fromfile(path, dtype=np.float32)
    return v.reshape(-1, w)


def cos_rows(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) + 1e-300)


out = []
for i, p in enumerate(prompts):
    mine = os.path.join(a.ours, f"p{i}.{a.tag}.f32")
    if not os.path.exists(mine):
        continue
    theirs = clip.encode_from_tokens_scheduled(clip.tokenize(p))[0][0][0].float().numpy()
    ours = rows(mine)
    r = {"prompt": i, "tag": a.tag, "rows_theirs": int(theirs.shape[0]), "rows_ours": int(ours.shape[0])}
    if theirs.shape == ours.shape:
        c = cos_rows(ours, theirs)
        rel = float(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
        r.update({"cos_token0": float(c[0]), "cos_mean": float(c[1:].mean()), "cos_min": float(c[1:].min()), "rel_err": rel})
    native = os.path.join(a.ours, f"p{i}.native.f32")
    if os.path.exists(native):
        n = rows(native)
        if n.shape == theirs.shape:
            # theirs against our 32B: the key's own quality on the reference side, beside ours
            c = cos_rows(theirs, n)
            r["theirs_vs_our_32b_cos_mean"] = float(c[1:].mean())
    print(json.dumps(r), flush=True)
    out.append(r)
json.dump(out, open(os.path.join(a.ours, f"ref-{a.tag}.json"), "w"), indent=1)
