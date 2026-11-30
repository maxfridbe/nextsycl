"""The Looped Qwen3.8-27B reference on the CPU (docs/ports/looped-qwen38.md): layers 24..63 of Qwen3.8-27B + the
sliderforthewin adapter, from a dumped residual stream entering layer 24, with the weights dequantized from the GGUF one
layer at a time (no 27B in memory). The adapter is the plugin's own code (github.com/jasontitus/loopedqwen at 7c8cecc:
vllm_looped_qwen38/layers.py and loop_guards.py, imported - pure torch); the base layers are written here after
transformers' Qwen3.5 (gated DeltaNet with its recurrent rule, gated attention with partial NeoX rotary, SwiGLU), in
Hugging Face's head order: the GGUF's tiled DeltaNet value heads are put back (llama.cpp conversion/qwen.py
`_reorder_v_heads`), so the adapter is applied as trained and the engine's own reorder is checked, not shared.

    ref.py GGUF ANCHOR_DIR OUT_DIR --adapter CKPT --loop-src REPO [--passes T] [--omega W] [--cd-ref prev|first]

ANCHOR_DIR holds tokens.txt and l_out-23.f32 ([tokens, 5120] float32: `nextsycl llm check` with NS_CHECK_SAVE). OUT_DIR
gets an llm-check dump: index.tsv, tokens.txt, next.txt and per name a .f32 - l_out-24..39 (pass 0), loopP-entry and
loopP-l_out-L (extra pass P), loop-cd, l_out-40..63, result_norm. Then `nextsycl llm check GGUF OUT_DIR` with the same
NS_Q35_LOOP* settings compares the engine at every one of them.

Runs in a podman container with a memory cap (reference/looped-qwen38/run-ref.sh). Comparison only: nothing here runs in
nextsycl.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("anchor_dir")
ap.add_argument("out_dir")
ap.add_argument("--adapter", required=True)
ap.add_argument("--loop-src", required=True, help="a checkout of github.com/jasontitus/loopedqwen (7c8cecc)")
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--omega", type=float, default=None)
ap.add_argument("--cd-ref", default="prev")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)

sys.path.insert(0, os.path.join(a.loop_src, "vllm_looped_qwen38"))
from vllm_looped_qwen38.layers import PreFoldedCrossPassMixer, PreFoldedWorkspaceEntry, fold_lora_pair  # noqa: E402
from vllm_looped_qwen38.loop_guards import outlier_guarded_loopcd_hidden  # noqa: E402

import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

rd = gguf.GGUFReader(a.gguf)
T_ = {t.name: t for t in rd.tensors}
arch = "qwen35"


def meta(k):
    f = rd.fields[f"{arch}.{k}"]
    return f.parts[f.data[0]].tolist()[0] if len(f.data) == 1 else [f.parts[i].tolist()[0] for i in f.data]


H = meta("embedding_length")
NL = meta("block_count") - (meta("nextn_predict_layers") if f"{arch}.nextn_predict_layers" in rd.fields else 0)
EPS = meta("attention.layer_norm_rms_epsilon")
N_HEAD, N_KV, HD = meta("attention.head_count"), meta("attention.head_count_kv"), meta("attention.key_length")
N_ROT, THETA = meta("rope.dimension_count"), meta("rope.freq_base")
KH, VH, DS = meta("ssm.group_count"), meta("ssm.time_step_rank"), meta("ssm.state_size")
INTERVAL = meta("full_attention_interval")
PER_K = VH // KH


def full(l):
    return (l + 1) % INTERVAL == 0


def W(name):
    """a tensor as float32 [outermost first] (the GGUF reader gives numpy's order)"""
    t = T_[name]
    x = dequantize(t.data, t.tensor_type).astype(np.float32)
    shape = list(reversed([int(v) for v in t.shape]))
    return torch.from_numpy(x.reshape(shape).copy())


# GGUF value head j * KH + k is HF head k * PER_K + j: v_perm[gguf] = hf, so hf_order[perm] = gguf_order
def v_perm(hd):
    return torch.tensor([(k * PER_K + j) * hd + d for j in range(PER_K) for k in range(KH) for d in range(hd)])


def to_hf_rows(w, hd):
    out = torch.empty_like(w)
    out[v_perm(hd)] = w
    return out


def to_hf_cols(w, hd):
    out = torch.empty_like(w)
    out[:, v_perm(hd)] = w
    return out


def rms(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


# the adapter: its tensors, and per (layer, pass) the folded LoRA pairs - the plugin's fold_lora_pair, float32
import safetensors.torch as st_torch  # noqa: E402
import json  # noqa: E402

ad = st_torch.load_file(a.adapter, device="cpu")
jp = os.path.splitext(a.adapter)[0] + ".json"
mj = json.load(open(jp)) if os.path.exists(jp) else {}
lc = mj.get("loop_config", mj)
CS, CE = int(lc.get("core_start", 24)), int(lc.get("core_end", 40))
ALPHA = float(lc.get("lora_alpha", 32.0))
CODA = min(int(lc.get("coda_lora_layers", 12)), NL - CE)
TMAX = mj.get("T_max", lc.get("T_max"))
MAX_SLOT = max(0, int(TMAX) - 2) if TMAX is not None and int(TMAX) >= 2 else None
T = a.passes
OMEGA = a.omega if a.omega is not None else float(mj.get("loop_cd_omega", lc.get("loop_cd_omega", 0.15 if T >= 3 else 0.0)))
print(f"layers {NL}, core {CS}..{CE}, T {T}, omega {OMEGA}, ref {a.cd_ref}, alpha {ALPHA}, max_slot {MAX_SLOT}, coda {CODA}", flush=True)

TARGETS_LIN = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn.out_proj"]
TARGETS_ATT = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
TARGETS_MLP = ["mlp.up_proj", "mlp.down_proj"]


def loras(prefix, l, p):
    """{target: (a_t [in, r], b_eff_t [r, out])} for layer l in pass p (None: the coda's, no pass gate)"""
    out = {}
    for key in (TARGETS_ATT if full(l) else TARGETS_LIN) + TARGETS_MLP:
        pair = fold_lora_pair(ad, f"{prefix}.{key}", lora_alpha=ALPHA, p_idx=(p - 1) if p else None, rem_idx=(T - 1 - p) if p else None,
                              per_pass=p is not None and p > 0, dtype=torch.float32, max_slot=MAX_SLOT)
        if pair is not None:
            if os.environ.get("LQ_SCRAMBLE_HEADS") == "1" and key.startswith("linear_attn."):
                # a sensitivity check only: the DeltaNet LoRAs with their value heads in the GGUF's order instead of HF's
                # (what a missing reorder would do) - the check must tell this apart from the right order
                at, bt = pair
                qk = 2 * KH * DS
                if key.endswith("in_proj_qkv"):
                    bt = torch.cat([bt[:, :qk], bt[:, qk:][:, v_perm(DS)]], 1)
                elif key.endswith("out_proj"):
                    at = at[v_perm(DS)]
                else:
                    bt = bt[:, v_perm(1)]
                pair = (at, bt)
            out[key] = pair
    return out


def lo(lr, key, x, y):
    if lr and key in lr:
        at, bt = lr[key]
        return y + (x @ at) @ bt
    return y


class Layer:
    """layer l's weights in HF's order (float32), dequantized when made, dropped after"""

    def __init__(self, l):
        n = lambda s: f"blk.{l}.{s}"  # noqa: E731
        self.l = l
        self.attn_norm, self.post_norm = W(n("attn_norm.weight")), W(n("post_attention_norm.weight"))
        self.gate, self.up, self.down = W(n("ffn_gate.weight")), W(n("ffn_up.weight")), W(n("ffn_down.weight"))
        if full(l):
            self.q, self.k, self.v, self.o = W(n("attn_q.weight")), W(n("attn_k.weight")), W(n("attn_v.weight")), W(n("attn_output.weight"))
            self.qn, self.kn = W(n("attn_q_norm.weight")), W(n("attn_k_norm.weight"))
        else:
            qkv = W(n("attn_qkv.weight"))
            qk = 2 * KH * DS
            self.qkv = torch.cat([qkv[:qk], to_hf_rows(qkv[qk:], DS)])
            self.z = to_hf_rows(W(n("attn_gate.weight")), DS)
            self.b = to_hf_rows(W(n("ssm_beta.weight")), 1)
            self.al = to_hf_rows(W(n("ssm_alpha.weight")), 1)
            self.A = to_hf_rows(W(n("ssm_a")).reshape(-1, 1), 1).reshape(-1)          # -exp(A_log)
            self.dt = to_hf_rows(W(n("ssm_dt.bias")).reshape(-1, 1), 1).reshape(-1)
            conv = W(n("ssm_conv1d.weight"))                                              # [channels, 4]
            self.conv = torch.cat([conv[:qk], to_hf_rows(conv[qk:], DS)])
            self.gn = W(n("ssm_norm.weight"))
            self.out = to_hf_cols(W(n("ssm_out.weight")), DS)


def rope(x, pos):
    # partial NeoX rotary on the first N_ROT of each head (text: Qwen3-VL's interleaved sections all at the same position)
    inv = 1.0 / (THETA ** (torch.arange(0, N_ROT, 2, dtype=torch.float64) / N_ROT))
    fr = pos[:, None].double() * inv[None]
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos().float()[:, None, :], emb.sin().float()[:, None, :]
    xr, xp = x[..., :N_ROT], x[..., N_ROT:]
    h = N_ROT // 2
    rot = torch.cat([-xr[..., h:], xr[..., :h]], -1)
    return torch.cat([xr * cos + rot * sin, xp], -1)


def attention(L, h, lr):
    t = h.shape[0]
    qf = lo(lr, "self_attn.q_proj", h, h @ L.q.T).view(t, N_HEAD, 2 * HD)
    q, gate = qf[..., :HD], qf[..., HD:]
    k = lo(lr, "self_attn.k_proj", h, h @ L.k.T).view(t, N_KV, HD)
    v = lo(lr, "self_attn.v_proj", h, h @ L.v.T).view(t, N_KV, HD)
    q, k = rms(q, L.qn), rms(k, L.kn)
    pos = torch.arange(t)
    q, k = rope(q, pos), rope(k, pos)
    rep = N_HEAD // N_KV
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(HD)
    s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1)[None], float("-inf"))
    o = torch.einsum("hts,shd->thd", s.softmax(-1), v)
    o = (o * torch.sigmoid(gate)).reshape(t, N_HEAD * HD)
    return lo(lr, "self_attn.o_proj", o, o @ L.o.T)


def deltanet(L, h, lr):
    t = h.shape[0]
    mixed = lo(lr, "linear_attn.in_proj_qkv", h, h @ L.qkv.T)                     # [t, conv_dim]
    z = h @ L.z.T
    b = lo(lr, "linear_attn.in_proj_b", h, h @ L.b.T)
    al = lo(lr, "linear_attn.in_proj_a", h, h @ L.al.T)
    # causal depthwise conv over the last 4 inputs (the state starts at zero), SiLU
    xp = torch.cat([torch.zeros(3, mixed.shape[1]), mixed])
    co = sum(xp[i:i + t] * L.conv[:, i] for i in range(4))
    co = F.silu(co)
    qk = KH * DS
    q, k, v = co[:, :qk].view(t, KH, DS), co[:, qk:2 * qk].view(t, KH, DS), co[:, 2 * qk:].view(t, VH, DS)
    beta = torch.sigmoid(b)
    g = L.A * F.softplus(al + L.dt)
    q, k = q.repeat_interleave(PER_K, 1), k.repeat_interleave(PER_K, 1)
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(DS)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    S = torch.zeros(VH, DS, DS)
    o = torch.empty(t, VH, DS)
    for i in range(t):
        S = S * torch.exp(g[i])[:, None, None]
        mem = (S * k[i][:, :, None]).sum(1)
        d = (v[i] - mem) * beta[i][:, None]
        S = S + k[i][:, :, None] * d[:, None, :]
        o[i] = (S * q[i][:, :, None]).sum(1)
    o = rms(o, L.gn) * F.silu(z.view(t, VH, DS))
    o = o.reshape(t, VH * DS)
    return lo(lr, "linear_attn.out_proj", o, o @ L.out.T)


def layer(L, x, lr=None):
    h = rms(x, L.attn_norm)
    x = x + (attention(L, h, lr) if full(L.l) else deltanet(L, h, lr))
    h = rms(x, L.post_norm)
    u = lo(lr, "mlp.up_proj", h, h @ L.up.T)
    f = F.silu(h @ L.gate.T) * u
    return x + lo(lr, "mlp.down_proj", f, f @ L.down.T)


os.makedirs(a.out_dir, exist_ok=True)
tokens = open(os.path.join(a.anchor_dir, "tokens.txt")).read().split()
NT = len(tokens)
anchor = torch.from_numpy(np.fromfile(os.path.join(a.anchor_dir, "l_out-23.f32"), dtype=np.float32).reshape(NT, H).copy())
index = []


def put(name, x):
    x.float().numpy().astype(np.float32).tofile(os.path.join(a.out_dir, f"{name}.f32"))
    index.append(f"{name}\tf32\t{x.shape[-1]}\t{x.shape[0] if x.ndim > 1 else 1}\t1\t1")


cache = {}


def get(l):
    if l not in cache:
        cache.clear()
        cache[l] = Layer(l)
    return cache[l]


# pass 0 (the stock core), then the extra passes over the same layers (layers loaded once a pass)
x = anchor.clone()
for l in range(CS, CE):
    x = layer(get(l), x)
    put(f"l_out-{l}", x)
    print(f"pass 0 layer {l}", flush=True)
ms = [x.clone()]
if T > 1:
    for p in range(1, T):
        we = PreFoldedWorkspaceEntry(H, int(ad["workspace_entry.entry_a"].shape[0]))
        we.load_from_ckpt(ad, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=MAX_SLOT)
        m_prev = ms[-1]
        x = we(anchor, m_prev)
        put(f"loop{p}-entry", x)
        for i, l in enumerate(range(CS, CE)):
            mx = PreFoldedCrossPassMixer(H, int(ad[f"core_steps.{i}.mixer.mix_a"].shape[0]))
            mx.load_from_ckpt(ad, step_idx=i, p_idx=p - 1, rem_idx=T - 1 - p, per_pass=True, max_slot=MAX_SLOT)
            x = mx(x, m_prev)
            x = layer(get(l), x, loras(f"core_steps.{i}.layer", l, p))
            put(f"loop{p}-l_out-{l}", x)
            print(f"pass {p} layer {l}", flush=True)
        ms.append(x.clone())
    # LoopCD-Hidden (the plugin's: outlier guard off, every token)
    if OMEGA != 0.0:
        m_ref = ms[0] if a.cd_ref == "first" else ms[-2]
        x, _ = outlier_guarded_loopcd_hidden(ms[-1], m_ref, omega=OMEGA, rms_match_enabled=True, outlier_rms_thresh=0.0, thinking=True,
                                             return_stats=False)
        put("loop-cd", x)
for l in range(CE, NL):
    lr = loras(f"coda.{l - CE}", l, None) if (T > 1 and l - CE < CODA) else None
    x = layer(get(l), x, lr)
    put(f"l_out-{l}", x)
    print(f"coda layer {l}", flush=True)
cache.clear()
normed = rms(x, W("output_norm.weight"))
put("result_norm", normed)
# the last row's logits, the head dequantized a slice of rows at a time
out = T_["output.weight"] if "output.weight" in T_ else T_["token_embd.weight"]
vocab = int(out.shape[1])
raw = out.data.reshape(vocab, -1)
best, bv = -1, -float("inf")
for r0 in range(0, vocab, 16384):
    w = torch.from_numpy(dequantize(raw[r0:r0 + 16384], out.tensor_type).astype(np.float32).reshape(-1, H))
    lg = w @ normed[-1]
    i = int(lg.argmax())
    if float(lg[i]) > bv:
        best, bv = r0 + i, float(lg[i])
open(os.path.join(a.out_dir, "index.tsv"), "w").write("\n".join(index) + "\n")
open(os.path.join(a.out_dir, "tokens.txt"), "w").write(" ".join(tokens) + "\n")
open(os.path.join(a.out_dir, "next.txt"), "w").write(f"{best}\n")
print(f"next {best} ({bv:.3f}); {len(index)} tensors in {a.out_dir}", flush=True)
