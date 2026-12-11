"""Ideogram-4.6-dev on the CPU (float32) - the reference for nextsycl's engine (image/ideogram): the stages' tensors
dumped for `nextsycl image check`. The DiT is ComfyUI's own (comfy/ldm/ideogram4/model.py, beside this file as
comfy_ideogram4_model.py: this script runs the same classes' math with plain torch ops in place of comfy.ops and the
comfy-kitchen rms+rope kernel) with the GGUF's weights dequantized into it (kept as float16 - the values the engine's
GEMMs read - and computed in float32), so both sides run the same numbers.

    python -I ref.py --dit DIT.gguf --out DIR [--gh 16 --gw 16] [--text 40] [--refs 8x8,6x10] [--steps 3] [--seed 7]
                     [--layers 34] [--vae VAE_DIR]

Dumps (DIR, .npy float32): ctx [L, 53248] (seeded stand-in for the encoder's taps: the real encoder file is gated),
sigmas [steps+1] (ComfyUI's Ideogram4Scheduler), lat_0 [128, gh, gw] (comfy layout: channel = c * 4 + pi * 2 + pj),
ref_k [128, h, w] (reference latents), per step i: lat_i, vel_i (the model's output negated, comfy's v), at step 0:
emb / blk_B / vel for the checked blocks; lat_final; with --vae: rgb [3, H, W] of the final latents.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__))

EMB, HEADS, HEAD, FFN, ADALN, IN_CH, LLM_DIM, THETA, MROPE, EPS = 4608, 18, 256, 12288, 512, 128, 53248, 5000000, (24, 20, 20), 1e-5
OFFSET = 65536
ASSISTANT_TOKENS = 3


def save(out, name, t):
    a = t.detach().float().contiguous().numpy() if torch.is_tensor(t) else np.asarray(t, dtype=np.float32)
    np.save(os.path.join(out, name + ".npy"), a)
    print(f"  {name} {list(a.shape)} mean {a.mean():.5f} std {a.std():.5f}", flush=True)


# ---- verbatim from comfy/text_encoders/llama.py and comfy/ldm/ideogram4/model.py
def precompute_freqs_cis(head_dim, position_ids, theta, rope_scale=None, rope_dims=None, device=None, interleaved_mrope=False):
    theta = [theta]
    out = []
    for index, t in enumerate(theta):
        theta_numerator = torch.arange(0, head_dim, 2, device=device).float()
        inv_freq = 1.0 / (t ** (theta_numerator / head_dim))
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        if rope_dims is not None and position_ids.shape[0] > 1 and interleaved_mrope:
            freqs_inter = freqs[0].clone()
            for axis_idx, offset in ((1, 1), (2, 2)):
                length = rope_dims[axis_idx] * 3
                idx = slice(offset, length, 3)
                freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
            emb = torch.cat((freqs_inter, freqs_inter), dim=-1)
            cos = emb.cos().unsqueeze(0)
            sin = emb.sin().unsqueeze(0)
        sin_split = sin.shape[-1] // 2
        out.append((cos, sin[..., : sin_split], -sin[..., sin_split:]))
    return out[0]


def _split_half_rope_matrix(freqs_cis):
    cos, sin, neg_sin = freqs_cis
    half_dim = sin.shape[-1]
    matrix = torch.stack((cos[..., :half_dim], neg_sin, sin, cos[..., half_dim:]), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2).unsqueeze(2)


def _apply_rope_split_half1(x, freqs_cis):
    x_dtype = x.dtype
    x = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2).to(freqs_cis.dtype)
    output = freqs_cis[..., 0] * x[..., 0] + freqs_cis[..., 1] * x[..., 1]
    return output.movedim(-1, -2).reshape(*x.shape[:-3], -1).to(x_dtype)


def _sinusoidal_embedding(t, dim, scale=1e4):
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32) * -freq)
    emb = t.unsqueeze(-1) * freq
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class Weights:
    """The GGUF's tensors, dequantized on first use: matrices as float16 (the engine's GEMM inputs), the rest float32."""

    def __init__(self, path, layers):
        import gguf
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self.g = gguf
        self.cache = {}
        self.layers = layers

    def get(self, name, keep=True):
        if name in self.cache:
            return self.cache[name]
        t = self.t[name]
        a = torch.from_numpy(self.g.quants.dequantize(t.data, t.tensor_type).copy())
        if a.dim() == 2 and a.shape[0] > 8 and a.numel() > 1_000_000:
            a = a.to(torch.float16)
        if keep:
            self.cache[name] = a
        return a

    def lin(self, x, name, bias=None):
        w = self.get(name + ".weight")
        b = self.get(name + ".bias") if bias else None
        return F.linear(x, w.float(), b)


def block(W, i, x, freqs, adaln):
    p = f"layers.{i}."
    mod = W.lin(adaln, p + "adaln_modulation", True)
    scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
    gate_msa, gate_mlp = torch.tanh(gate_msa), torch.tanh(gate_mlp)
    scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
    h = rms(x, W.get(p + "attention_norm1.weight"), EPS) * scale_msa
    B, L, _ = h.shape
    qkv = W.lin(h, p + "attention.qkv").view(B, L, 3, HEADS, HEAD)
    q, k, v = qkv.unbind(dim=2)
    q = _apply_rope_split_half1(rms(q, W.get(p + "attention.norm_q.weight"), EPS), freqs)
    k = _apply_rope_split_half1(rms(k, W.get(p + "attention.norm_k.weight"), EPS), freqs)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    o = o.transpose(1, 2).reshape(B, L, EMB)
    a = W.lin(o, p + "attention.o")
    x = x + gate_msa * rms(a, W.get(p + "attention_norm2.weight"), EPS)
    h = rms(x, W.get(p + "ffn_norm1.weight"), EPS) * scale_mlp
    f = W.lin(F.silu(W.lin(h, p + "feed_forward.w1")) * W.lin(h, p + "feed_forward.w3"), p + "feed_forward.w2")
    return x + gate_mlp * rms(f, W.get(p + "ffn_norm2.weight"), EPS)


def img_to_tokens(x):
    B, C, gh, gw = x.shape
    x = x.view(B, 32, 2, 2, gh, gw).permute(0, 4, 5, 2, 3, 1)
    return x.reshape(B, gh * gw, C)


def tokens_to_img(tokens, gh, gw):
    B, C = tokens.shape[0], tokens.shape[-1]
    x = tokens.reshape(B, gh, gw, 2, 2, 32).permute(0, 5, 3, 4, 1, 2)
    return x.reshape(B, C, gh, gw)


def ref_to_tokens(ref):
    B, C, h, w = ref.shape
    if h % 2 or w % 2:
        ref = F.pad(ref, (0, w % 2, 0, h % 2), mode="circular")
        B, C, h, w = ref.shape
    ref = ref.view(B, 32, 2, 2, h // 2, 2, w // 2, 2).permute(0, 4, 6, 5, 2, 7, 3, 1)
    return ref.reshape(B, (h // 2) * (w // 2), C * 4), h // 2, w // 2


def grid_ids(gh, gw, offset):
    h_idx = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
    w_idx = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
    return torch.stack([torch.zeros_like(h_idx), h_idx, w_idx], dim=1) + offset


def forward(W, x, sigma, ctx, refs, grabs=None, layers=34):
    """ComfyUI's Ideogram4Transformer2DModel._forward for one batch element; x [1, 128, gh, gw]; returns -out [1, 128, gh, gw]"""
    gh, gw = x.shape[-2:]
    t = torch.tensor([1.0 - sigma])
    positions, L_text = [], 0
    if ctx is not None:
        if refs:
            ctx = ctx[:, :-ASSISTANT_TOKENS]
        L_text = ctx.shape[1]
        positions.append(torch.arange(L_text).view(-1, 1).expand(L_text, 3))
    ref_tokens = None
    if refs:
        ref_tokens, start = [], L_text
        for r in refs:
            tk, rh, rw = ref_to_tokens(r)
            ref_tokens.append(tk)
            positions.append(grid_ids(rh, rw, start))
            start += max(rh, rw) + 1
        ref_tokens = torch.cat(ref_tokens, dim=1)
    positions.append(grid_ids(gh, gw, OFFSET))
    pos = torch.cat(positions)
    img = img_to_tokens(x)
    # backbone
    scaled = 1e4 * (t.float() - 0.0) / 1.0
    emb = _sinusoidal_embedding(scaled, EMB)
    emb = F.silu(W.lin(emb, "t_embedding.mlp_in", True))
    t_cond = W.lin(emb, "t_embedding.mlp_out", True).unsqueeze(1)
    adaln = F.silu(W.lin(t_cond, "adaln_proj", True))
    parts = []
    if ctx is not None:
        parts.append(W.lin(rms(ctx, W.get("llm_cond_norm.weight"), 1e-6), "llm_cond_proj", True))
    if ref_tokens is not None:
        parts.append(W.lin(ref_tokens, "ref_latent_proj", True))
    parts.append(W.lin(img, "input_proj", True))
    h = torch.cat(parts, dim=1)
    L_cond = h.shape[1] - img.shape[1]
    is_image = torch.zeros(h.shape[1], dtype=torch.long)
    is_image[L_cond:] = 1
    h = h + W.get("embed_image_indicator.weight").float()[is_image]
    is_ref = torch.zeros(h.shape[1], dtype=torch.long)
    is_ref[L_text:L_cond] = 1
    h = h + W.get("reference_latent_indicator.weight").float()[is_ref]
    if grabs is not None:
        grabs["emb"] = h.clone()
        grabs["adaln"] = adaln.clone()
    freqs = precompute_freqs_cis(HEAD, pos.transpose(0, 1), THETA, rope_dims=MROPE, interleaved_mrope=True)
    freqs = _split_half_rope_matrix(freqs)
    for i in range(layers):
        h = block(W, i, h, freqs, adaln)
        if grabs is not None and i in grabs.get("want", ()):
            grabs[f"blk_{i}"] = h.clone()
    hi = h[:, L_cond:]
    scale = 1.0 + W.lin(F.silu(adaln), "final_layer.adaln_modulation", True)
    hi = F.layer_norm(hi, (EMB,), eps=1e-6) * scale
    out = W.lin(hi, "final_layer.linear", True)
    return -tokens_to_img(out, gh, gw)


# ---- the scheduler (comfy_extras/nodes_ideogram4.py, verbatim math)
def ideogram4_sigmas(num_steps, width, height, mu, std, alpha):
    _LOGSNR_MIN, _LOGSNR_MAX = -15.0, 18.0

    def sched(u):
        u = torch.as_tensor(u, dtype=torch.float64)
        t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
        t_min = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MAX))
        t_max = 1.0 / (1.0 + math.exp(0.5 * _LOGSNR_MIN))
        return t.clamp(t_min, t_max)
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    sigmas = (1.0 - sched(u)).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gh", type=int, default=16)
    ap.add_argument("--gw", type=int, default=16)
    ap.add_argument("--text", type=int, default=40)
    ap.add_argument("--refs", default="")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layers", type=int, default=34)
    ap.add_argument("--vae", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W = Weights(a.dit, a.layers)
    g = torch.Generator().manual_seed(a.seed)
    ctx = (torch.randn(1, a.text, LLM_DIM, generator=g) * 2.0)
    refs = []
    for k, spec in enumerate(s for s in a.refs.split(",") if s):
        h, w = map(int, spec.split("x"))
        refs.append(torch.randn(1, 128, h, w, generator=g))
        save(a.out, f"ref_{k}", refs[-1][0])
    lat = torch.randn(1, 128, a.gh, a.gw, generator=g)
    save(a.out, "ctx", ctx[0])
    sig = ideogram4_sigmas(a.steps, a.gw * 16, a.gh * 16, 1.25, 2.25, 0.25)
    save(a.out, "sigmas", sig)
    save(a.out, "lat_0", lat[0])
    want = {0, 1, 16, 32, a.layers - 1}
    for i in range(a.steps):
        grabs = {"want": want} if i == 0 else None
        v = forward(W, lat, float(sig[i]), ctx, refs, grabs, a.layers)
        save(a.out, f"vel_{i}", v[0])
        if grabs:
            for k, t in grabs.items():
                if k != "want":
                    save(a.out, k, t[0])
        lat = lat + (sig[i + 1] - sig[i]) * v
        save(a.out, f"lat_{i + 1}", lat[0])
    save(a.out, "lat_final", lat[0])


if __name__ == "__main__":
    main()
