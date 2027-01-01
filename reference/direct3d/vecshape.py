"""Offline CPU reference for the native VecShape smoke test.

Use VecShape d92b1cb522ff1b5979ffd671cdbc343807f21bc4 and the RGBA input written
by the Rust example's --fixture. Run with an isolated Python and preverified
DINOv2-Large and VecShape safetensors. No model downloads or remote loaders.
The reference uses PyTorch CPU float32 SDPA. Each native check consumes the
reference input to that stage, so differences do not accumulate across stages.

    vecshape --fixture toy.png
    python -IB reference/direct3d/vecshape.py SOURCE toy.png DINO2 DIT DECODER OUT_DIR

Only on an exclusively held card, with the model3d library and FlashAttention:

    vecshape --compare DINO2 DIT DECODER OUT_DIR
    vecshape DINO2 DIT DECODER new.glb 50 4096 42 5

The synthetic test seed is 42. One-step comparison uses 64 tokens and no CFG,
then evaluates 512 points with full cross-attention. The synthetic smoke run
reports connectivity and sampled card use. It does not measure peak VRAM.
"""

import gc
import hashlib
import os
from pathlib import Path
import sys
from types import ModuleType

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


def reviewed(root):
    flash = sys.modules["flash_attn"] = ModuleType("flash_attn")
    flash.flash_attn_func = sdpa
    sys.modules["verified"] = ModuleType("verified")
    for key, digest in [
        ("vecset_dit", "cfd470b682da6350d1cb3061509c57ab9ab6a19d80dc85aa7dae384258d7b8f4"),
        ("decoder", "fb25157c103b5efda92112a97a56f539cb8a37752340a9aff6d592bdaacd9228"),
    ]:
        path = root / "vecshape" / "models" / f"{key}.py"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"expected reviewed VecShape d92b1cb5 source at {path}")
        module = sys.modules[f"verified.{key}"] = ModuleType(f"verified.{key}")
        module.__package__ = "verified"
        exec(compile(data, str(path), "exec"), vars(module))
    # Compare the same dense field as the native port, with no region selection.
    module.attend_region = lambda q, k, v, *_: sdpa(q, k, v)
    return sys.modules["verified.vecset_dit"].VecSetDiT, module.ShapeVAEDecoder


def foreground(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != "3bc29d71feb285a0ca347db1cb91f678962ed222efd5f39e4b84d42c84a099d5":
        raise ValueError("use the synthetic PNG from the vecshape example's --fixture")
    with Image.open(path) as image:
        image = image.crop(image.getchannel("A").getbbox())
        side = max(image.size)
        rgb = Image.new("RGB", (side, side), "white")
        rgb.paste(image, ((side-image.width)//2, (side-image.height)//2), image)
        pixels = np.array(rgb.resize((1024, 1024), Image.Resampling.BILINEAR))
    x = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 255
    x = F.interpolate(x, (518, 518), mode="bilinear", align_corners=False, antialias=True)
    return (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]


@torch.inference_mode()
def main(root, png, vision, dit, decoder, out):
    torch.set_num_threads(3)
    out.mkdir(exist_ok=True, parents=True)

    def dump(key, tensor):
        assert tensor.isfinite().all()
        tensor.contiguous().float().numpy().tofile(out / f"{key}.f32")
        print(key, tuple(tensor.shape), tensor.mean().item(), tensor.std().item(), flush=True)

    config = Dinov2Config(
        hidden_size=1024, image_size=518, patch_size=14, num_hidden_layers=24,
        num_attention_heads=16, layerscale_value=1.0, layer_norm_eps=1e-6,
    )
    with torch.device("meta"):
        model = Dinov2Model(config)
    model.load_state_dict(load_file(vision), strict=True, assign=True)
    context = model.eval()(foreground(png)).last_hidden_state
    dump("image", context)
    del model
    gc.collect()

    transformer, vae = reviewed(root)
    with torch.device("meta"):
        model = transformer(latent_dim=64, width=3072, context_width=1024, heads=24, depth=25, mlp_ratio=4)
    model.load_state_dict(load_file(dit), strict=True, assign=True)
    torch.manual_seed(42)
    noise = torch.randn((1, 64, 64))
    # One conditional Euler update, dt=1, then latent unscaling.
    velocity = model.eval()(noise, torch.zeros(1), context.half().float())
    latents = (noise + velocity.half().float()).half().float().div(0.76).half().float()
    dump("latents", latents)
    del model, context
    gc.collect()

    with torch.device("meta"):
        model = vae(latent_dim=64, width=1536, heads=24, depth=20)
    model.load_state_dict(load_file(decoder), strict=True, assign=True)
    features = model.eval()(latents)
    xyz = torch.rand((1, 512, 3))*2-1
    dump("points", xyz)
    dump("field", model.field(xyz, features, region_sizes=[512]).tanh())


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit("expected SOURCE TOY.png DINO2 DIT DECODER OUT_DIR")
    main(*(Path(arg) for arg in sys.argv[1:]))
