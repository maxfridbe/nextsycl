"""The Agnes shared + 8 routed experts conversion of MiniMax H3 (blocks 15-34) on the CPU: the reference for nextsycl's MoE
(crates/h3/src/moe.rs). Written from the code that defines it - read, not imported, no downloaded code runs here:

- the MoE MLP: Winnougan/ComfyUI-H3-MoE h3_moe_apply.py H3MoEMLP.forward (`out = shared(x) + experts[argmax(normalize(x)
  @ router.T)](x)`, top-1, no weight on the expert; Agnes-AI/Agnes-Video-H3-MoE deploy/code/shared_moe.py
  SharedE8T1MLP.forward at inference is the same), its experts built by h3_moe_convert.py build_experts (the dense
  neurons gathered by init.json, the step-60 LoRA merged, int8 ConvRot again);
- the block around it: ComfyUI's comfy/ldm/minimax/model.py as reference/h3-image/ref.py reads it (norm + table
  scale/shift, qkv, per-head RMS norm and the split-half rotation, attention, the gated adds, SwiGLU MLP);
- the int8 ConvRot linear: comfy-kitchen's eager int8_linear (x . H per 256 features, a scale per row = max|x_rot| /
  127, round half to even, the int8 product exact - here in float64 - times both scales), which ComfyUI runs these
  files with (the node pack reuses the model's own quantized Linear for the experts).

Inputs: a trace of the engine's first denoiser call (`nextsycl video job denoise --dump DUMP --trace TRACE
--trace_blocks 15,25,34 --here`: each token's table row, its positions, the timestep embeddings, the stream before every
block and after the last, the stages of the traced blocks, each MoE block's expert per token), the denoiser file and
the experts file. Teacher-forced: the reference runs from the engine's own inputs.

    python -I ref.py --trace T.safetensors --base minimax_h3_fl2va_pruned_int8_convrot.safetensors \
        --experts h3_moe_minimax_h3_fl2va_pruned_int8.safetensors [--blocks 15,25,34] [--free] [--dense-free] [--threads N]
    python -I ref.py --verify-build 15 --base BASE --experts EXPERTS --init init.json --lora step-60.safetensors
    python -I ref.py --velocity A.safetensors B.safetensors      (two traces' velocities and streams against each other)
    python -I ref.py --latents A.latents.safetensors B.latents.safetensors   (two clips' finished latents)

Reports (rel err = |a - b| / |b|, cosine):
  per traced block (its MLP from the engine's own norm2 output h2): the router's scores, the experts chosen (agreement),
  the shared expert, the MoE MLP, the dense MLP on the same h2 (what the MoE changes);
  per block (teacher-forced: the engine's stream before it in, the block's output against the engine's after it);
  --free: the 50 blocks from the engine's stream before block 0 (one full call), against the engine's after block 49;
  --dense-free: the same with every block dense (the base model) - the reference's own MoE-against-dense difference.
"""
import argparse
import json
import math
import struct
import time

import torch

torch.set_grad_enabled(False)
HIDDEN, HEADS, HEAD_DIM, EPS, GROUP = 5376, 56, 128, 1e-5, 256


class SafeTensors:
    """A .safetensors file's header, tensors read on demand"""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.meta = self.header.pop("__metadata__", {})

    def __contains__(self, k):
        return k in self.header

    def keys(self):
        return self.header.keys()

    def raw(self, k):
        e = self.header[k]
        a, b = e["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            return bytearray(f.read(b - a)), e

    def get(self, k):
        raw, e = self.raw(k)
        dt = e["dtype"]
        if dt == "BF16":
            t = torch.frombuffer(raw, dtype=torch.int16).to(torch.int32).bitwise_left_shift(16).view(torch.float32)
        elif dt == "F16":
            t = torch.frombuffer(raw, dtype=torch.float16).float()
        elif dt == "F32":
            t = torch.frombuffer(raw, dtype=torch.float32).clone()
        elif dt == "I8":
            t = torch.frombuffer(raw, dtype=torch.int8).clone()
        elif dt == "U8":
            t = torch.frombuffer(raw, dtype=torch.uint8).clone()
        else:
            raise ValueError(f"{k}: {dt}")
        return t.reshape(e["shape"])


def hadamard(n):
    """The int8 ConvRot files' matrix (h3_moe_convert.py hadamard): kron of h4, / sqrt(n); symmetric, its own inverse"""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float64)
    h, s = h4, 4
    while s < n:
        h, s = torch.kron(h, h4), s * 4
    return h / math.sqrt(n)


H = hadamard(GROUP)


class Int8Linear:
    """comfy-kitchen's int8_linear with a ConvRot weight: q int8 [N, K] (rotated), w_scale [N]"""

    def __init__(self, q, scale):
        self.q = q.to(torch.float64)
        self.s = scale.reshape(-1).to(torch.float64)

    def __call__(self, x):
        m, k = x.shape
        xr = (x.to(torch.float64).reshape(m, k // GROUP, GROUP) @ H.T).reshape(m, k).to(torch.float32)
        sr = (xr.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
        xq = torch.round(xr / sr).clamp(-128, 127).to(torch.float64)
        return ((xq @ self.q.T) * sr.to(torch.float64) * self.s).to(torch.float32)


def lin(st, name):
    return Int8Linear(st.get(f"{name}.weight"), st.get(f"{name}.weight_scale"))


def rms(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_split_half(x, ang):
    # x [S, H, D]; ang [S, rot/2]: features i and i + rot/2 rotate together by ang[:, i] (comfy_kitchen's split half)
    r2 = ang.shape[1]
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., :r2], x[..., r2:2 * r2]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * r2:]], dim=-1)


def rope_angles(pos, inv_freq):
    # ComfyUI's rope_freqs: [S, 3] -> per axis x the frequencies, (t, h, w) one after the other
    per = pos.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
    return torch.cat(per.unbind(dim=1), dim=-1)


def attention(q, k, v):
    o = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
    return o.transpose(0, 1).reshape(q.shape[0], -1)


def swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def mlp(fc1, fc2, x):
    return fc2(swiglu(fc1(x)))


class Moe:
    """One block's experts (h3_moe_apply.py H3MoEMLP)"""

    def __init__(self, st, layer):
        p = f"blocks.{layer}.mlp"
        self.st, self.p = st, p
        self.router = st.get(f"{p}.router.weight").float()
        self.n = self.router.shape[0]

    def part(self, name):
        return lin(self.st, f"{self.p}.{name}.fc1"), lin(self.st, f"{self.p}.{name}.fc2")

    def logits(self, x):
        return torch.nn.functional.linear(torch.nn.functional.normalize(x.float(), dim=-1), self.router)

    def __call__(self, x, keep=None):
        chosen = self.logits(x).argmax(dim=-1)
        out = mlp(*self.part("shared"), x)
        if keep is not None:
            keep["shared"] = out.clone()
        for e in range(self.n):
            idx = torch.nonzero(chosen == e, as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            out.index_add_(0, idx, mlp(*self.part(f"experts.{e}"), x.index_select(0, idx)))
        if keep is not None:
            keep["chosen"] = chosen
        return out


class Block:
    def __init__(self, base, i, te, moe=None):
        g = base.get
        p = f"blocks.{i}"
        self.norm1, self.norm2 = g(f"{p}.norm1.weight").float(), g(f"{p}.norm2.weight").float()
        self.qn, self.kn = g(f"{p}.attn.q_norm.weight").float(), g(f"{p}.attn.k_norm.weight").float()
        self.qkv, self.out = lin(base, f"{p}.attn.qkv_proj"), lin(base, f"{p}.attn.out_proj")
        self.moe = moe
        self.base, self.p = base, p
        w, b = g(f"{p}.adaln_proj.linear.weight").float(), g(f"{p}.adaln_proj.linear.bias").float()
        self.tables = (te @ w.T + b).view(te.shape[0] * 3, 6 * HIDDEN).chunk(6, dim=-1)

    def dense(self):
        return lin(self.base, f"{self.p}.mlp.fc1"), lin(self.base, f"{self.p}.mlp.fc2")

    def __call__(self, x, rows, ang, use_moe=True):
        s = x.shape[0]
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = (t[rows] for t in self.tables)
        h = rms(x, self.norm1) * (1.0 + sc_a) + sh_a
        q, k, v = self.qkv(h).split(HEADS * HEAD_DIM, dim=-1)
        q = rope_split_half(rms(q.view(s, HEADS, HEAD_DIM), self.qn), ang)
        k = rope_split_half(rms(k.view(s, HEADS, HEAD_DIM), self.kn), ang)
        x = x + self.out(attention(q, k, v.view(s, HEADS, HEAD_DIM))) * g_a
        h2 = rms(x, self.norm2) * (1.0 + sc_m) + sh_m
        f = self.moe(h2) if (use_moe and self.moe is not None) else mlp(*self.dense(), h2)
        return x + f * g_m


def compare(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    rel = ((a - b).norm() / b.norm().clamp(min=1e-300)).item()
    cos = (a @ b / (a.norm() * b.norm()).clamp(min=1e-300)).item()
    return rel, cos


def line(what, a, b):
    rel, cos = compare(a, b)
    print(f"  {what:58} rel err {rel:.2e}  cosine {cos:.6f}", flush=True)
    return rel, cos


def run(a):
    tr, base = SafeTensors(a.trace), SafeTensors(a.base)
    ex = SafeTensors(a.experts) if a.experts else None
    layers = sorted(int(k.split(".")[1]) for k in ex.keys() if k.endswith(".mlp.router.weight")) if ex else []
    nb = 1 + max(int(k.split(".")[1]) for k in base.keys() if k.startswith("blocks."))
    rows = tr.get("rows").long()
    pos = tr.get("positions")
    te = tr.get("t_emb")
    ang = rope_angles(pos, base.get("rope.inv_freq").float())
    s = rows.shape[0]
    print(f"trace  : {s} tokens, {te.shape[0]} timestep rows, {nb} blocks; experts {a.experts or 'none'} (blocks {layers[0] if layers else '-'}"
          f"-{layers[-1] if layers else '-'}); engine: {tr.meta.get('moe', '?')}", flush=True)
    xs = [tr.get(f"x.{i:02}") for i in range(nb + 1)]
    traced = sorted({int(k.split(".")[0][1:]) for k in tr.keys() if k.startswith("b") and k.endswith(".h2")})
    moes = {l: Moe(ex, l) for l in layers}

    print("the MLP of each traced block, from the engine's own h2 (its norm2 + scale/shift):", flush=True)
    for b in traced:
        h2, want = tr.get(f"b{b}.h2"), tr.get(f"b{b}.mlp")
        blk = Block(base, b, te, moes.get(b))
        dense = mlp(*blk.dense(), h2)
        if b in moes:
            m = moes[b]
            keep = {}
            got = m(h2, keep)
            raw = h2 @ m.router.T
            if f"b{b}.route" in tr:
                line(f"block {b}: the router's scores (h . router)", tr.get(f"b{b}.route"), raw)
            ch = tr.get(f"chosen.{b:02}").long() if f"chosen.{b:02}" in tr else None
            if ch is not None:
                same = (ch == keep["chosen"]).float().mean().item()
                top2 = raw.topk(2, dim=-1).values
                margin = (top2[:, 0] - top2[:, 1])[ch != keep["chosen"]]
                counts = torch.bincount(keep["chosen"], minlength=m.n).tolist()
                print(f"  block {b}: experts chosen: the same for {same * 100:.3f}% of {s} tokens"
                      f"{f' (the others within {margin.max().item():.2e} of a tie)' if margin.numel() else ''}; tokens per expert {counts}", flush=True)
            if f"b{b}.shared" in tr:
                line(f"block {b}: the shared expert", tr.get(f"b{b}.shared"), keep["shared"])
            line(f"block {b}: the MoE MLP (engine against the reference)", want, got)
            line(f"block {b}: the dense MLP on the same h2 (reference) against the MoE", got, dense)
            g_m = blk.tables[5][rows]
            line(f"block {b}: gated MLP contributions, MoE against dense", got * g_m, dense * g_m)
        else:
            line(f"block {b}: the dense MLP (engine against the reference)", want, dense)

    if a.teacher:
        print("each block teacher-forced (the engine's stream before it in; its output against the engine's after it):", flush=True)
        for i in range(nb):
            t0 = time.time()
            blk = Block(base, i, te, moes.get(i))
            y = blk(xs[i], rows, ang)
            rel, cos = compare(xs[i + 1], y)
            dx = compare(xs[i + 1] - xs[i], y - xs[i])
            print(f"  block {i:2}{' MoE' if i in moes else '    '}: stream rel err {rel:.2e} cosine {cos:.6f}; the block's update rel err {dx[0]:.2e} cosine {dx[1]:.6f}"
                  f"  ({time.time() - t0:.1f} s)", flush=True)
    for name, use in (("free", True), ("dense-free", False)):
        if not getattr(a, name.replace("-", "_")):
            continue
        print(f"{'the MoE model' if use else 'the dense model'}: the 50 blocks from the engine's stream before block 0:", flush=True)
        x = xs[0]
        for i in range(nb):
            x = Block(base, i, te, moes.get(i))(x, rows, ang, use_moe=use)
            if i in (14, 24, 34, 49) or i == nb - 1:
                line(f"after block {i} against the engine's", xs[i + 1], x)
        torch.save(x, a.trace + f".{name}.pt") if a.keep else None


def verify_build(a):
    """h3_moe_convert.py build_experts for one block, from our base: the experts file's int8 weights and scales against it"""
    base, ex, lora = SafeTensors(a.base), SafeTensors(a.experts), SafeTensors(a.lora)
    init = json.load(open(a.init))
    Hf = H.float()
    rot = lambda w: (w.reshape(w.shape[0], -1, GROUP) @ Hf.T).reshape(w.shape)
    for L in [int(v) for v in a.verify_build.split(",")]:
        spec = init[str(L)]
        p = f"blocks.{L}.mlp"
        deq = lambda name: rot(base.get(f"{name}.weight").float() * base.get(f"{name}.weight_scale").float().reshape(-1, 1))
        W1, W2 = deq(f"{p}.fc1"), deq(f"{p}.fc2")
        ffn = W1.shape[0] // 2
        parts = [("shared", spec["shared_indices"])] + [(f"experts.{e}", spec["private_indices"][e]) for e in range(len(spec["private_indices"]))]
        worst_q, worst_s, total, equal = 0, 0.0, 0, 0
        for part, ids in parts:
            ids = torch.as_tensor(ids, dtype=torch.long)
            ws = {"fc1": torch.cat((W1[ids], W1[ffn + ids])), "fc2": W2[:, ids]}
            for tag in ("fc1", "fc2"):
                A = lora.get(f"{p}.{part}.{tag}.lora_A.default.weight").float()
                B = lora.get(f"{p}.{part}.{tag}.lora_B.default.weight").float()
                w = ws[tag] + 1.0 * (B @ A)
                wr = rot(w)
                sc = (wr.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
                q = torch.round(wr / sc).clamp(-127, 127).to(torch.int8)
                fq, fs = ex.get(f"{p}.{part}.{tag}.weight"), ex.get(f"{p}.{part}.{tag}.weight_scale").float()
                d = (q.to(torch.int16) - fq.to(torch.int16)).abs()
                worst_q = max(worst_q, int(d.max()))
                equal += int((d == 0).sum())
                total += d.numel()
                worst_s = max(worst_s, ((sc - fs).abs() / fs.abs()).max().item())
        r = ex.get(f"{p}.router.weight").float()
        rl = lora.get(f"{p}.router.weight").float()
        print(f"block {L}: rebuilt from {a.base.split('/')[-1]} + init.json + step-60: int8 values equal {equal / total * 100:.4f}% of {total}, "
              f"worst difference {worst_q} step(s); scales worst rel diff {worst_s:.2e}; router against step-60's {compare(r, rl)}", flush=True)


def velocity(a):
    x, y = SafeTensors(a.velocity[0]), SafeTensors(a.velocity[1])
    print(f"{a.velocity[0]} ({x.meta.get('moe')}) against {a.velocity[1]} ({y.meta.get('moe')}):")
    for k in ("velocity.video", "velocity.audio"):
        line(k, x.get(k), y.get(k))
    nb = max(int(k.split(".")[1]) for k in x.keys() if k.startswith("x."))
    for i in (15, 25, 35, nb):
        line(f"the stream before block {i}" if i < nb else "the stream after the last block", x.get(f"x.{i:02}"), y.get(f"x.{i:02}"))


def latents(a):
    x, y = SafeTensors(a.latents[0]), SafeTensors(a.latents[1])
    print(f"{a.latents[0]} against {a.latents[1]}:")
    for k in sorted(set(x.keys()) & set(y.keys())):
        line(k, x.get(k), y.get(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace")
    ap.add_argument("--base")
    ap.add_argument("--experts")
    ap.add_argument("--teacher", action="store_true", help="every block teacher-forced")
    ap.add_argument("--free", action="store_true", help="the 50 blocks of the MoE model from the engine's first stream")
    ap.add_argument("--dense-free", action="store_true", help="the 50 blocks of the dense model from the same stream")
    ap.add_argument("--keep", action="store_true", help="save the free runs' last streams beside the trace")
    ap.add_argument("--verify-build", help="blocks (comma-separated) to rebuild from --base, --init, --lora")
    ap.add_argument("--init")
    ap.add_argument("--lora")
    ap.add_argument("--velocity", nargs=2)
    ap.add_argument("--latents", nargs=2)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.velocity:
        velocity(a)
    elif a.latents:
        latents(a)
    elif a.verify_build:
        verify_build(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
