"""Janus-Pro-7B's generation parts on the CPU in float32 - the reference for nextsycl's image/janus engine. The parts
outside the language model, from the release's first checkpoint shard (deepseek-ai/Janus-Pro-7B
pytorch_model-00001-of-00002.bin, bfloat16 values expanded to float32): the generation head (gen_head), the aligner
(gen_aligner over gen_embed) and LlamaGen's VQ-16 decoder (gen_vision_model, as deepseek-ai/Janus's janus/models/vq_model.py
and LlamaGen's tokenizer define it; written out here so the file stands alone). The language model's reference is
llama.cpp (reference/llama-dump: llama-ns-dump over the same GGUF), see README.md.

Setup (CPU only, ~12 GB of memory; podman --memory 16g on hardac1):

    python -m venv venv && venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch && venv/bin/pip install numpy pillow
    venv/bin/python -I ref.py --shard pytorch_model-00001-of-00002.bin --out DIR [--codes FILE.txt] [--lm-dir DIR/lm]

Dumps in DIR (.npy float32 unless said): head_in [2, 4096] (llama.cpp's result_norm row of the prompt and half of it),
head_logits [2, 16384]; align_ids [64] (int32), align_rows [64, 4096]; codes [576] (int32; from --codes, else seeded
random), vq_<stage> (channels last, [H, W, C]: post_quant_conv, conv_in, mid.0, mid.1, mid.2, block_N, block_N_up),
rgb [384, 384, 3] in [-1, 1] and ref.png.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--shard", required=True)
p.add_argument("--out", required=True)
p.add_argument("--codes")
p.add_argument("--lm-dir")
p.add_argument("--threads", type=int, default=12)
a = p.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
sd = torch.load(a.shard, map_location="cpu", mmap=True, weights_only=True)
W = lambda k: sd[k].float()
save = lambda n, t: np.save(os.path.join(a.out, n + ".npy"), t.detach().float().numpy() if torch.is_tensor(t) else t)

# --- the head and the aligner
lin = lambda x, k: F.linear(x, W(k + ".weight"), W(k + ".bias"))
if a.lm_dir and os.path.exists(os.path.join(a.lm_dir, "result_norm.f32")):
    h = torch.from_numpy(np.fromfile(os.path.join(a.lm_dir, "result_norm.f32"), dtype=np.float32)[-4096:].copy())[None]
else:
    h = torch.randn(1, 4096, generator=torch.Generator().manual_seed(1))
h = torch.cat([h, 0.5 * h])
save("head_in", h)
save("head_logits", lin(F.gelu(lin(h, "gen_head.output_mlp_projector")), "gen_head.vision_head"))
ids = torch.randint(0, 16384, (64,), generator=torch.Generator().manual_seed(2))
save("align_ids", ids.int().numpy())
e = W("gen_embed.weight")[ids]
save("align_rows", lin(F.gelu(lin(e, "gen_aligner.layers.0")), "gen_aligner.layers.2"))

# --- the VQ-16 decoder (taming style), channels first inside, dumps channels last
if a.codes:
    codes = torch.tensor([int(t) for t in open(a.codes).read().split()])
else:
    codes = torch.randint(0, 16384, (576,), generator=torch.Generator().manual_seed(3))
save("codes", codes.int().numpy())
P = "gen_vision_model."
D = P + "decoder."


def gn(x, k):
    return F.group_norm(x, 32, W(k + ".weight"), W(k + ".bias"), eps=1e-6)


def conv(x, k):
    w = W(k + ".weight")
    return F.conv2d(x, w, W(k + ".bias"), padding=w.shape[-1] // 2)


def resnet(x, k):
    h = conv(F.silu(gn(x, k + ".norm1")), k + ".conv1")
    h = conv(F.silu(gn(h, k + ".norm2")), k + ".conv2")
    if (k + ".nin_shortcut.weight") in sd:
        x = conv(x, k + ".nin_shortcut")
    return x + h


def attn(x, k):
    h = gn(x, k + ".norm")
    q, kk, v = conv(h, k + ".q"), conv(h, k + ".k"), conv(h, k + ".v")
    b, c, hh, ww = q.shape
    q = q.reshape(b, c, hh * ww).permute(0, 2, 1)
    kk = kk.reshape(b, c, hh * ww)
    w = torch.softmax(torch.bmm(q, kk) * (c ** -0.5), dim=2)
    o = torch.bmm(v.reshape(b, c, hh * ww), w.permute(0, 2, 1)).reshape(b, c, hh, ww)
    return x + conv(o, k + ".proj_out")


def cl(x):
    return x[0].permute(1, 2, 0).contiguous()


cb = W(P + "quantize.embedding.weight")
cb = cb / cb.norm(dim=1, keepdim=True)
z = cb[codes].reshape(24, 24, 8).permute(2, 0, 1)[None]
x = conv(z, P + "post_quant_conv"); save("vq_post_quant_conv", cl(x))
x = conv(x, D + "conv_in"); save("vq_conv_in", cl(x))
x = resnet(x, D + "mid.0"); save("vq_mid.0", cl(x))
x = attn(x, D + "mid.1"); save("vq_mid.1", cl(x))
x = resnet(x, D + "mid.2"); save("vq_mid.2", cl(x))
i = 0
while (D + f"conv_blocks.{i}.res.0.conv1.weight") in sd:
    k = D + f"conv_blocks.{i}"
    j = 0
    while (k + f".res.{j}.conv1.weight") in sd:
        x = resnet(x, k + f".res.{j}")
        if (k + f".attn.{j}.q.weight") in sd:
            x = attn(x, k + f".attn.{j}")
        j += 1
    save(f"vq_block_{i}", cl(x))
    if (k + ".upsample.conv.weight") in sd:
        x = conv(F.interpolate(x, scale_factor=2.0, mode="nearest"), k + ".upsample.conv")
        save(f"vq_block_{i}_up", cl(x))
    i += 1
x = conv(F.silu(gn(x, D + "norm_out")), D + "conv_out")
rgb = cl(x)
save("rgb", rgb)
from PIL import Image
Image.fromarray(((rgb.numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(a.out, "ref.png"))
print("done", rgb.shape, float(rgb.min()), float(rgb.max()))
