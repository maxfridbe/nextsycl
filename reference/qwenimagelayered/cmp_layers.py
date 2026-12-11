# cmp_layers.py A B [PIC]: two layer runs (directories of layer-<i>.png, qilcheck gen) layer by layer - RGBA PSNR, mean |diff| (0..255), alpha coverage - and, with PIC, each run's alpha-over composite against the picture (docs/ports/qwen-image-layered.md, Speed)
import os, sys
import numpy as np
from PIL import Image
a, b = sys.argv[1], sys.argv[2]
def load(d, i):
    return np.asarray(Image.open(f"{d}/layer-{i}.png").convert("RGBA")).astype(np.float64)
def psnr(x, y):
    m = ((x - y) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)
def comp(d, n):
    out = None
    for i in range(n):
        l = load(d, i) / 255.0
        if out is None:
            out = np.zeros(l.shape[:2] + (3,))
        al = l[..., 3:4]
        out = l[..., :3] * al + out * (1 - al)
    return out * 255.0
n = len([f for f in os.listdir(a) if f.startswith("layer-")])
for i in range(n):
    x, y = load(a, i), load(b, i)
    print(f"layer {i}: PSNR {psnr(x, y):.1f} dB, mean |diff| {np.abs(x - y).mean():.2f}, alpha coverage {(x[..., 3] > 127).mean():.3f} / {(y[..., 3] > 127).mean():.3f}")
if len(sys.argv) > 3:
    ca, cb = comp(a, n), comp(b, n)
    p = Image.open(sys.argv[3]).convert("RGB").resize((ca.shape[1], ca.shape[0]), Image.LANCZOS)
    p = np.asarray(p).astype(np.float64)
    print(f"composite vs picture: {a} PSNR {psnr(ca, p):.1f} dB, {b} PSNR {psnr(cb, p):.1f} dB; the two composites {psnr(ca, cb):.1f} dB")
