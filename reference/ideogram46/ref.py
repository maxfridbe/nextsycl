"""Ideogram-4.6-dev on the CPU (float32) - the reference for nextsycl's engine (image/ideogram): the stages' tensors
dumped for `nextsycl image check`. This script carries none of ComfyUI's code: it imports ComfyUI (GPL-3.0) from a
pinned clone at run time and drives its own classes (comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel and
comfy_extras.nodes_ideogram4.ideogram4_sigmas) with the GGUF's weights dequantized into them (matrices kept as
float16 - the values the engine's GEMMs read - and computed in float32), so both sides run the same numbers.

Pinned ComfyUI: https://github.com/comfyanonymous/ComfyUI at commit c21722a1c0b596629d055ac5f55490f42859ecdb
(`git clone` it, `git checkout` that commit, give its path as --comfy, or mount it at /ComfyUI). Its Python
dependencies (psutil einops pyyaml tqdm filelock requests simpleeval blake3 sqlalchemy alembic aiohttp yarl scipy
pydantic pydantic-settings kornia spandrel av comfy-aimdo==0.6.2 comfy-kitchen==0.2.43 torchsde) go on PYTHONPATH;
torch is the container's CPU one.

    python3 ref.py --dit DIT.gguf --out DIR [--comfy /ComfyUI] [--gh 16 --gw 16] [--text 40] [--refs 8x8,6x10]
                   [--steps 3] [--seed 7] [--layers 34]

Dumps (DIR, .npy float32): ctx [L, 53248] (seeded stand-in for the encoder's taps: the real encoder file is gated),
sigmas [steps+1], lat_0 [128, gh, gw] (comfy layout: channel = c * 4 + pi * 2 + pj), seed.txt, ref_k [128, h, w],
rope_cos / rope_sin [tokens, 128] (the rotation the first block gets), per step i: lat_i, vel_i (comfy's v), at
step 0: emb [rows, 4608] (before the blocks), blk_B for the checked blocks; lat_final.
"""
import argparse
import os
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)


def save(out, name, t):
    a = t.detach().float().contiguous().numpy() if torch.is_tensor(t) else np.asarray(t, dtype=np.float32)
    np.save(os.path.join(out, name + ".npy"), a)
    print(f"  {name} {list(a.shape)} mean {a.mean():.5f} std {a.std():.5f}", flush=True)


def load_model(path, layers):
    import gguf
    import comfy.ops
    from comfy.ldm.ideogram4.model import Ideogram4Transformer2DModel
    r = gguf.GGUFReader(path)
    sd = {}
    for t in r.tensors:
        a = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy())
        if a.dim() == 2 and a.shape[0] > 8 and a.numel() > 1_000_000:
            a = a.to(torch.float16)
        sd[t.name] = a.float()
    ref = "ref_latent_proj.weight" in sd
    with torch.device("meta"):
        m = Ideogram4Transformer2DModel(num_layers=layers, ref_in_channels=512 if ref else None, dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    missing, unexpected = m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("layers.") or int(k.split(".")[1]) < layers}, strict=False, assign=True)
    print("missing", missing[:5], len(missing), "unexpected", unexpected[:5], len(unexpected), flush=True)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--comfy", default="/ComfyUI")
    ap.add_argument("--gh", type=int, default=16)
    ap.add_argument("--gw", type=int, default=16)
    ap.add_argument("--text", type=int, default=40)
    ap.add_argument("--refs", default="")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layers", type=int, default=34)
    a = ap.parse_args()
    sys.path.insert(0, a.comfy)
    sys.argv = sys.argv[:1]
    from comfy.cli_args import args
    args.cpu = True
    import comfy.model_management as mm
    mm.in_training = True  # ComfyUI's plain-torch rope path (the CUDA kernel is not needed)
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas
    os.makedirs(a.out, exist_ok=True)
    model = load_model(a.dit, a.layers)
    g = torch.Generator().manual_seed(a.seed)
    ctx = torch.randn(1, a.text, 53248, generator=g) * 2.0
    refs = []
    for k, spec in enumerate(s for s in a.refs.split(",") if s):
        h, w = map(int, spec.split("x"))
        refs.append(torch.randn(1, 128, h, w, generator=g))
        save(a.out, f"ref_{k}", refs[-1][0])
    # the starting noise: torch.randn from a generator seeded with the seed alone (what a sampler's noise is)
    lat = torch.randn(1, 128, a.gh, a.gw, generator=torch.Generator().manual_seed(a.seed))
    save(a.out, "ctx", ctx[0])
    sig = ideogram4_sigmas(a.steps, a.gw * 16, a.gh * 16, 1.25, 2.25, 0.25)
    save(a.out, "sigmas", sig)
    save(a.out, "lat_0", lat[0])
    open(os.path.join(a.out, "seed.txt"), "w").write(str(a.seed))
    want = {0, 1, 16, 17, 31, 32, a.layers - 1}
    grabs = {}
    hooks = []
    if True:
        def pre0(mod, args_, kwargs=None):
            grabs["emb"] = args_[0].clone()
            fc = args_[2]
            print("  freqs_cis", list(fc.shape))
            fc = fc.reshape(-1, 128, 2, 2)  # [L, 128, 2, 2]: [[cos, -sin], [sin, cos]]
            grabs["rope_cos"] = fc[:, :, 0, 0].clone()
            grabs["rope_sin"] = fc[:, :, 1, 0].clone()
        hooks.append(model.layers[0].register_forward_pre_hook(pre0))
        for i in want:
            if i < a.layers:
                hooks.append(model.layers[i].register_forward_hook(lambda mod, inp, out, i=i: grabs.__setitem__(f"blk_{i}", out.clone())))
    for i in range(a.steps):
        grabs.clear()
        t = torch.tensor([float(sig[i])])
        v = model._forward(lat, t, context=ctx, ref_latents=refs if refs else None)
        # ComfyUI hands the sampler its output as is: x0-space handling is the sampler's (Euler on a flow model: d = out)
        save(a.out, f"vel_{i}", v[0])
        if i == 0:
            for k, x in grabs.items():
                save(a.out, k, x if k.startswith("rope") else x[0])
        lat = lat + (sig[i + 1] - sig[i]) * v
        save(a.out, f"lat_{i + 1}", lat[0])
    save(a.out, "lat_final", lat[0])


if __name__ == "__main__":
    main()
