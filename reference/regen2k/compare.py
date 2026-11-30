"""Two regenerations of the same draft compared frame by frame (the quality table of a speed change): luma SSIM (Gaussian
11x11, sigma 1.5, on [0, 1]) and PSNR of RGB, and the cosine and relative error of their latents.

    ffmpeg -i A.mp4 -vf "select=not(mod(n\\,4))" -vsync 0 A/f_%03d.png     (in the build image: the host lacks H.264)
    python -I compare.py A_dir B_dir [--latents A.latents.safetensors B.latents.safetensors]

H3 is not bit-reproducible (two runs of the same code differ: cosine ~0.996 of the latents), so a change is judged
against that floor: two baseline runs compared the same way.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def gauss(n=11, s=1.5):
    g = np.exp(-((np.arange(n) - n // 2) ** 2) / (2 * s * s))
    return g / g.sum()


def blur(x, g):
    # separable valid convolution
    x = np.apply_along_axis(lambda r: np.convolve(r, g, mode='valid'), 1, x)
    return np.apply_along_axis(lambda c: np.convolve(c, g, mode='valid'), 0, x)


def ssim(x, y, g):
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = blur(x, g), blur(y, g)
    sxx, syy, sxy = blur(x * x, g) - mx ** 2, blur(y * y, g) - my ** 2, blur(x * y, g) - mx * my
    return float((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean())


def latents(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n))
        data = f.read()
    a, b = h['samples.video']['data_offsets']
    return np.frombuffer(data[a:b], np.float32).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--latents', nargs=2)
    ap.add_argument('--scale', type=int, default=2, help='frames reduced by this factor before SSIM (speed)')
    args = ap.parse_args()
    g = gauss()
    ss, ps = [], []
    for fa in sorted(Path(args.a).glob('*.png')):
        fb = Path(args.b) / fa.name
        if not fb.exists():
            continue
        x = np.asarray(Image.open(fa).convert('RGB'), np.float64) / 255
        y = np.asarray(Image.open(fb).convert('RGB'), np.float64) / 255
        p = float(10 * np.log10(1 / max(((x - y) ** 2).mean(), 1e-12)))
        if args.scale > 1:
            w, h = x.shape[1] // args.scale, x.shape[0] // args.scale
            x = np.asarray(Image.open(fa).convert('RGB').resize((w, h), Image.BOX), np.float64) / 255
            y = np.asarray(Image.open(fb).convert('RGB').resize((w, h), Image.BOX), np.float64) / 255
        lx, ly = x @ [0.299, 0.587, 0.114], y @ [0.299, 0.587, 0.114]
        s = ssim(lx, ly, g)
        ss.append(s)
        ps.append(p)
        print(f'{fa.name}: SSIM {s:.4f}  PSNR {p:.2f} dB')
    print(f'frames {len(ss)}: SSIM mean {np.mean(ss):.4f} (min {np.min(ss):.4f}), PSNR mean {np.mean(ps):.2f} dB (min {np.min(ps):.2f})')
    if args.latents:
        u, v = latents(args.latents[0]), latents(args.latents[1])
        cos = float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
        print(f'latents: cosine {cos:.6f}, rel {np.linalg.norm(u - v) / np.linalg.norm(v):.4f}')


if __name__ == '__main__':
    main()
