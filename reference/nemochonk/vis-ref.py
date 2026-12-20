#!/usr/bin/env python3
"""vis-ref.py: NemoChonk's vision path as Mistral's own code runs it, the nemochonk engine's vision reference (CPU).

The picture prepared and its tokens laid out by mistral_common (1.13.1, `ImageEncoder`: max side 1540, a grid of 28-pixel
units, OpenCV bicubic, CLIP mean / std; [IMG] x width then [IMG_BREAK] a row, the last one [IMG_END]), then the tower,
the pre-projector RMS norm, the patch merger and the adapter by mistral_inference's (1.6.0) VisionTransformer,
PatchMerger and VisionLanguageAdapter, on the original weights (vis-fetch.py: mistralai/NemoChonk-Nano-95B-A7B-Preview,
consolidated-00003) in float32. The adapter's GELU is the tanh form (params.json: projector_gelu_tanh_approximate;
mistral_inference 1.6 predates the flag and has the erf form: --gelu erf for that). xformers is not needed: a picture
attends to itself whole, so its attention is torch's SDPA (a stand-in module). Both packages are Apache-2.0.

    vis-ref.py ORIG_DIR OUT_PREFIX PICTURE [PICTURE ...] [--gelu tanh|erf] [--bf16]

--bf16 runs the tower, merger and adapter in bfloat16 (the weights as stored; the model's own precision) instead of
float32: how far the model's own rounding moves the rows (a yardstick for the engine's half products).

Writes per picture K: OUT_PREFIX.K.tokens.json (the ids mistral_common lays out, its grid), .pixels.f32 ([3][H][W]),
.embed.f32 (after ln_pre, [n][2048], patches in reading order), .blk0.f32, .blk14.f32, .tower.f32 (after the 30 blocks),
.merged.f32 (after the norm and the merger, [n/4][2048]), .rows.f32 (the adapter's: the language model's input rows,
[lh * lw][3072], reading order)."""
import json
import sys
import types

import numpy as np
import torch

# xformers stand-in: memory_efficient_attention over one picture (no mask needed), BlockDiagonalMask as a no-op
xf = types.ModuleType("xformers")
ops = types.ModuleType("xformers.ops")
fmha = types.ModuleType("xformers.ops.fmha")
bias = types.ModuleType("xformers.ops.fmha.attn_bias")


class BlockDiagonalMask:
    @staticmethod
    def from_seqlens(lens):
        assert len(lens) == 1, "one picture at a time"
        return None


def memory_efficient_attention(q, k, v, mask=None):
    # [1, S, H, D] -> SDPA's [1, H, S, D]; scale 1/sqrt(D) (xformers' default)
    o = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return o.transpose(1, 2)


bias.BlockDiagonalMask = BlockDiagonalMask
# names mistral_inference's cache module imports (unused on this path)
for n in ("AttentionBias", "BlockDiagonalCausalMask", "BlockDiagonalCausalWithOffsetPaddedKeysMask"):
    setattr(bias, n, type(n, (), {}))
fmha.memory_efficient_attention = memory_efficient_attention
fmha.attn_bias = bias
ops.fmha = fmha
xf.ops = ops
for name, m in [("xformers", xf), ("xformers.ops", ops), ("xformers.ops.fmha", fmha), ("xformers.ops.fmha.attn_bias", bias)]:
    sys.modules[name] = m

from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs  # noqa: E402
from mistral_common.protocol.instruct.chunk import ImageChunk  # noqa: E402
from mistral_inference.args import VisionEncoderArgs  # noqa: E402
from mistral_inference.vision_encoder import PatchMerger, VisionLanguageAdapter, VisionTransformer  # noqa: E402
from mistral_inference.transformer_layers import RMSNorm  # noqa: E402


def main():
    bf16 = "--bf16" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    gelu = "erf" if "--gelu" in sys.argv and sys.argv[sys.argv.index("--gelu") + 1] == "erf" else "tanh"
    if "--gelu" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--gelu") + 1])
    orig, out, pics = args[0], args[1], args[2:]
    torch.set_grad_enabled(False)
    p = json.load(open(orig + "/params.json"))
    ve = p["vision_encoder"]
    va = VisionEncoderArgs(**{k: ve[k] for k in ("hidden_size", "num_channels", "image_size", "patch_size", "intermediate_size", "num_hidden_layers",
                                                  "num_attention_heads", "rope_theta", "image_token_id", "adapter_bias", "spatial_merge_size", "add_pre_mm_projector_layer_norm", "mm_projector_id")})
    dt = torch.bfloat16 if bf16 else torch.float32
    w = {k: v.to(dt) for k, v in load_file(orig + "/vision.safetensors").items()}
    tower = VisionTransformer(va)
    tower.load_state_dict({k[len("vision_encoder."):]: v for k, v in w.items() if k.startswith("vision_encoder.")})
    norm = RMSNorm(va.hidden_size, eps=1e-5)
    norm.load_state_dict({"weight": w["pre_mm_projector_norm.weight"]})
    merger = PatchMerger(va.hidden_size, va.spatial_merge_size)
    merger.load_state_dict({"merging_layer.weight": w["patch_merger.merging_layer.weight"]})
    adapter = VisionLanguageAdapter(va.hidden_size, p["dim"], bias=va.adapter_bias)
    adapter.load_state_dict({k[len("vision_language_adapter."):]: v for k, v in w.items() if k.startswith("vision_language_adapter.")})
    if gelu == "tanh":
        adapter.gelu = torch.nn.GELU(approximate="tanh")
    for m in (tower, norm, merger, adapter):
        m.to(dt)
    enc = ImageEncoder(ImageConfig(image_patch_size=va.patch_size, max_image_size=ve["max_image_size"], spatial_merge_size=va.spatial_merge_size),
                       SpecialImageIDs(img=ve["image_token_id"], img_break=ve["image_break_token_id"], img_end=ve["image_end_token_id"]))
    taps = {}
    for i in (0, 14):
        tower.transformer.layers[i].register_forward_hook(lambda m, a, o, i=i: taps.__setitem__("blk%d" % i, o))
    for k, path in enumerate(pics):
        e = enc(ImageChunk(image=Image.open(path)))
        img = torch.from_numpy(np.ascontiguousarray(e.image)).to(dt)
        gh, gw = img.shape[1] // va.patch_size, img.shape[2] // va.patch_size
        pe = tower.patch_conv(img[None])[0].flatten(1).t()
        taps["embed"] = tower.ln_pre(pe)
        x = tower([img])
        m = merger(norm(x), image_sizes=[(gh, gw)])
        rows = adapter(m)
        pre = "%s.%d" % (out, k)
        json.dump({"tokens": e.tokens, "pixels": [img.shape[2], img.shape[1]], "grid": [gh, gw], "span": [gh // 2, gw // 2], "gelu": gelu},
                  open(pre + ".tokens.json", "w"))
        for name, t in [("pixels", img), ("embed", taps["embed"]), ("blk0", taps["blk0"]), ("blk14", taps["blk14"]), ("tower", x), ("merged", m), ("rows", rows)]:
            t.contiguous().float().numpy().astype(np.float32).tofile("%s.%s.f32" % (pre, name))
        print("%s: %d x %d pixels, patches %d x %d, %d positions (%d tokens with breaks); rows %s" % (path, img.shape[2], img.shape[1], gh, gw,
              rows.shape[0], len(e.tokens), tuple(rows.shape)), flush=True)


if __name__ == "__main__":
    main()
