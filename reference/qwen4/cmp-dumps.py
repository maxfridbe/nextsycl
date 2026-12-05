#!/usr/bin/env python3
"""cmp-dumps.py A B [REGEX]: two reference dumps (q4-dump.sh / ink-dump: index.tsv + NAME.f32) tensor by tensor - cosine,
relative L2 error, max |a - b| - for the names both hold with the same element count (REGEX: only matching names).
Plain Python (no numpy on the box): how far llama.cpp's quantized-activation path (the UD-Q4_K_XL file) is from its
float32 path (the same weights expanded to F32 by llama-quantize), the yardstick for the engine's own cosines."""
import array
import math
import re
import sys


def index(d):
    out = {}
    for line in open(f"{d}/index.tsv"):
        c = line.rstrip("\n").split("\t")
        if len(c) >= 6:
            n = 1
            for v in c[2:6]:
                n *= int(v)
            out[c[0]] = n
    return out


def load(d, name):
    a = array.array("f")
    with open(f"{d}/{name}.f32", "rb") as f:
        a.frombytes(f.read())
    return a


def main():
    a, b = sys.argv[1], sys.argv[2]
    pat = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
    ia, ib = index(a), index(b)
    print(f"{'tensor':<26} {'cosine':>10} {'rel err':>10} {'max diff':>10}")
    for name, n in ia.items():
        if ib.get(name) != n or (pat and not pat.search(name)):
            continue
        x, y = load(a, name), load(b, name)
        ab = aa = bb = dd = mx = 0.0
        for p, q in zip(x, y):
            ab += p * q
            aa += p * p
            bb += q * q
            d = p - q
            dd += d * d
            if abs(d) > mx:
                mx = abs(d)
        cos = ab / max(math.sqrt(aa) * math.sqrt(bb), 1e-30)
        print(f"{name:<26} {cos:>10.6f} {math.sqrt(dd / max(bb, 1e-30)):>10.2e} {mx:>10.3e}")


if __name__ == "__main__":
    main()
