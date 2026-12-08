#!/usr/bin/env python3
"""vit-ref.py: an independent numpy (float64) forward of the Qwen3-VL vision tower in an mmproj GGUF (qwen3vl_merger), the
reference for the qwen4 engine's per-stage errors. Written from the model's published architecture (HF Qwen3-VL
vision model: conv patch embedding with two temporal kernels, bilinear-interpolated learned positions, 2-D rotary
attention, GELU-tanh MLP, patch merger with GELU-erf); it shares no code with the engine.

  vit-ref.py MMPROJ PATCHES.f32 GH GW OUTPREFIX [COMPARE_PREFIX]

PATCHES.f32: the engine's patch tensor ([GH*GW][768], merge order; NS_Q4_VISION_DUMP=P writes P.patches.f32), so the
preprocessing is compared apart (against llama.cpp's rows) and the tower's stages here from the same input. Writes
OUTPREFIX.{embed,blk0,blk13,blk26,rows}.f32; with COMPARE_PREFIX (the engine's dump) prints each stage's error."""
import struct, sys
import numpy as np

SIZES = {0: 4, 1: 2, 30: 2}


def read_gguf(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = struct.unpack('<IQQ', f.read(20))

    def s():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n).decode()

    def val(t):
        fm = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        if t == 8:
            return s()
        if t == 9:
            et, n = struct.unpack('<IQ', f.read(12))
            return [val(et) for _ in range(n)]
        c = fm[t]
        return struct.unpack('<' + c, f.read(struct.calcsize(c)))[0]

    meta = {}
    for _ in range(nkv):
        k = s()
        t, = struct.unpack('<I', f.read(4))
        meta[k] = val(t)
    infos = {}
    for _ in range(nt):
        n = s()
        nd, = struct.unpack('<I', f.read(4))
        ne = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        ty, off = struct.unpack('<IQ', f.read(12))
        infos[n] = (ne, ty, off)
    align = meta.get('general.alignment', 32)
    base = (f.tell() + align - 1) // align * align
    data = np.memmap(path, dtype=np.uint8, mode='r')

    def tensor(n):
        ne, ty, off = infos[n]
        cnt = int(np.prod(ne))
        dt = {0: np.float32, 1: np.float16}[ty]
        a = np.frombuffer(data[base + off: base + off + cnt * np.dtype(dt).itemsize], dtype=dt)
        return a.astype(np.float64).reshape(tuple(reversed(ne)))

    return meta, tensor, infos


def ln(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def erf(x):
    # Abramowitz-Stegun is too coarse for a reference: numpy has no erf, so a series / continued fraction in float64
    from math import erf as merf
    return np.vectorize(merf, otypes=[np.float64])(x)


def main():
    path, pf, gh, gw, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    cmp = sys.argv[6] if len(sys.argv) > 6 else None
    meta, T, _ = read_gguf(path)
    dim = meta['clip.vision.embedding_length']
    heads = meta['clip.vision.attention.head_count']
    layers = meta['clip.vision.block_count']
    eps = meta.get('clip.vision.attention.layer_norm_epsilon', 1e-6)
    hd = dim // heads
    n = gh * gw
    lw = gw // 2
    px = np.fromfile(pf, dtype=np.float32).astype(np.float64).reshape(n, -1)
    kp = px.shape[1]
    w = T('v.patch_embd.weight').reshape(dim, -1)
    if 'v.patch_embd.weight.1' in _:
        w = w + T('v.patch_embd.weight.1').reshape(dim, -1)
    x = px @ w.T + T('v.patch_embd.bias')
    # positions: bilinear (corners aligned) of the learned grid, patch order = merge order
    tab = T('v.position_embd.weight').reshape(-1, dim)
    g = int(round(np.sqrt(tab.shape[0])))
    ys = np.zeros(n)
    xs = np.zeros(n)
    for k in range(n):
        u, i = divmod(k, 4)
        uy, ux = divmod(u, lw)
        ys[k], xs[k] = uy * 2 + i // 2, ux * 2 + i % 2
    idx = lambda nn, i: np.zeros_like(i) if nn <= 1 else i * (g - 1) / (nn - 1)
    fy, fx = idx(gh, ys), idx(gw, xs)
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    y1, x1 = np.minimum(y0 + 1, g - 1), np.minimum(x0 + 1, g - 1)
    dy, dx = (fy - y0)[:, None], (fx - x0)[:, None]
    pos = ((1 - dy) * (1 - dx) * tab[y0 * g + x0] + (1 - dy) * dx * tab[y0 * g + x1]
           + dy * (1 - dx) * tab[y1 * g + x0] + dy * dx * tab[y1 * g + x1])
    x = x + pos
    x.astype(np.float32).tofile(out + '.embed.f32')
    # rotary: the first quarter of a head's frequencies turn by the row, the second by the column (base 10000)
    half = hd // 2
    q = half // 2
    ang = np.zeros((n, half))
    for i in range(half):
        p, j = (ys, i) if i < q else (xs, i - q)
        ang[:, i] = p / 10000.0 ** (2.0 * j / half)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rope(t):  # t [n][heads][hd]: rotate-half
        a, b = t[..., :half], t[..., half:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    for l in range(layers):
        p = lambda s: f'v.blk.{l}.{s}'
        h = ln(x, T(p('ln1.weight')), T(p('ln1.bias')), eps)
        qkv = h @ T(p('attn_qkv.weight')).T + T(p('attn_qkv.bias'))
        qkv = qkv.reshape(n, 3, heads, hd)
        qh, kh, vh = rope(qkv[:, 0]), rope(qkv[:, 1]), qkv[:, 2]
        att = np.empty((n, heads, hd))
        for hh in range(heads):
            sc = qh[:, hh] @ kh[:, hh].T / np.sqrt(hd)
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            att[:, hh] = (sc / sc.sum(-1, keepdims=True)) @ vh[:, hh]
        x = x + att.reshape(n, dim) @ T(p('attn_out.weight')).T + T(p('attn_out.bias'))
        h = ln(x, T(p('ln2.weight')), T(p('ln2.bias')), eps)
        h = gelu_tanh(h @ T(p('ffn_up.weight')).T + T(p('ffn_up.bias')))
        x = x + h @ T(p('ffn_down.weight')).T + T(p('ffn_down.bias'))
        if l in (0, layers // 2, layers - 1):
            x.astype(np.float32).tofile(f'{out}.blk{l}.f32')
        print('block', l, file=sys.stderr, flush=True)
    h = ln(x, T('v.post_ln.weight'), T('v.post_ln.bias'), eps).reshape(n // 4, 4 * dim)
    h = h @ T('mm.0.weight').T + T('mm.0.bias')
    h = 0.5 * h * (1 + erf(h / np.sqrt(2)))
    rows = h @ T('mm.2.weight').T + T('mm.2.bias')
    rows.astype(np.float32).tofile(out + '.rows.f32')
    if cmp:
        print('stage      relL2        cos       maxabs')
        for nm in ['embed', f'blk0', f'blk{layers // 2}', f'blk{layers - 1}', 'rows']:
            a = np.fromfile(f'{cmp}.{nm}.f32', dtype=np.float32).astype(np.float64)
            b = np.fromfile(f'{out}.{nm}.f32', dtype=np.float32).astype(np.float64)
            print(f'{nm:8s} {np.linalg.norm(a - b) / np.linalg.norm(b):10.2e} {a @ b / np.sqrt((a @ a) * (b @ b)):10.7f} {np.abs(a - b).max():10.3e}')


if __name__ == '__main__':
    main()
