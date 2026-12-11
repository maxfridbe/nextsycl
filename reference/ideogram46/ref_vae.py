"""The FLUX.2 VAE stages of Ideogram-4.6-dev on the CPU for nextsycl's check (vae, vaeenc): ComfyUI's own VAE class
(imported from the pinned clone, see ref.py: commit c21722a1c0b596629d055ac5f55490f42859ecdb) on ComfyUI's flux2-vae.safetensors.

    python3 ref_vae.py --vae flux2-vae.safetensors --out DIR [--comfy /ComfyUI] [--gh 16 --gw 16] [--seed 7]

Dumps (DIR, .npy float32): vae_z [128, gh, gw] (random latents in the DiT's normalization), vae_rgb [3, 16gh, 16gw] (the decode, [-1, 1],
before the clamp), vae_img [3, H, W] (a deterministic test picture quantized to 8 bits, in [-1, 1]), vae_enc [128, H/16, W/16] (its encode,
in the DiT's normalization: Ideogram46.process_in of the batch-normalized latent).
"""
import argparse
import os
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)


def save(out, name, t):
    a = t.detach().float().contiguous().numpy()
    np.save(os.path.join(out, name + ".npy"), a)
    print(f"  {name} {list(a.shape)} mean {a.mean():.5f} std {a.std():.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--comfy", default="/ComfyUI")
    ap.add_argument("--gh", type=int, default=16)
    ap.add_argument("--gw", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, a.comfy)
    sys.argv = sys.argv[:1]
    from comfy.cli_args import args
    args.cpu = True
    # comfy.sd imports torchvision for unrelated models (Stable Cascade); the VAE needs none of it
    from unittest import mock
    import importlib.machinery
    import types
    for m in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional", "torchvision.ops"):
        mod = types.ModuleType(m)
        mod.__spec__ = importlib.machinery.ModuleSpec(m, None)
        mod.__getattr__ = lambda name, _m=mock.MagicMock(): _m
        sys.modules.setdefault(m, mod)
    import comfy.sd
    import comfy.utils
    import comfy.latent_formats as lf
    os.makedirs(a.out, exist_ok=True)
    sd = comfy.utils.load_torch_file(a.vae)
    vae = comfy.sd.VAE(sd=sd)
    fm = vae.first_stage_model.float().eval()
    fmt = lf.Ideogram46()
    g = torch.Generator().manual_seed(a.seed)
    z = torch.randn(1, 128, a.gh, a.gw, generator=g)
    save(a.out, "vae_z", z[0])
    rgb = fm.decode(fmt.process_out(z))
    save(a.out, "vae_rgb", rgb[0])
    H, W = a.gh * 16, a.gw * 16
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    img = torch.stack([0.5 + 0.5 * torch.sin(6.0 * xx + 2 * yy), 0.5 + 0.5 * torch.cos(5.0 * yy - xx), xx * yy])
    img = img + 0.08 * torch.randn(3, H, W, generator=g)
    img = (img.clamp(0, 1) * 255).round() / 255.0 * 2 - 1
    img = ((img + 1) * 127.5).round() / 127.5 - 1  # exactly the bytes the engine reads
    save(a.out, "vae_img", img)
    enc = fmt.process_in(fm.encode(img.unsqueeze(0)))
    save(a.out, "vae_enc", enc[0])


if __name__ == "__main__":
    main()
