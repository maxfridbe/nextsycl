"""decode.py PACK.basalt [HASHES]: an independent decode of a Basalt NVFP4 pack of Muse Glimmer 1.5 30B (numpy, from the formats'
definitions: OCP E2M1 and UE4M3, the section table and meta.json of the pack, its NVFP4_PLANES layout), hashed a matrix a line as
`nextsycl llm kernels PACK.basalt` with NS_MGN_HASH=1 hashes the values it reads back from the card: the sum of the float32 bits
x (2 i + 1), mod 2^64. The rows of q | k | v | gate are put in the engine's order here too, from llama.cpp's convention for its
rotation (a head's rows reshaped [2][d / 2], the two axes swapped). With HASHES (that program's output) every line of it is
compared; without, the hashes are printed. Run it with `python3 -I`: the pack is a download, read here as data only.
"""
import json
import struct
import sys

import numpy as np

path = sys.argv[1]
f = open(path, "rb")
head = f.read(65536)
assert head[:8] == b"BASALTMF"
S = {}
for i in range(struct.unpack_from("<I", head, 12)[0]):
    e = head[64 + 128 * i: 192 + 128 * i]
    S[e[:64].rstrip(b"\0").decode()] = struct.unpack_from("<QQ", e, 64)
f.seek(S["meta"][0])
meta = json.loads(f.read(S["meta"][1]))
T, BASE = meta["tensors"], S["gguf"][0]

x = np.arange(256)
ex, m = (x >> 3) & 15, x & 7
UE4M3 = np.where(ex == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (ex.astype(np.int64) - 7))
UE4M3[127] = 0.0
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])


class Planes:
    def __init__(self, name):
        t = T[name + ".weight"]
        assert t["type_id"] == 45
        self.cols, self.rows = t["shape"]
        assert t["bytes"] == self.rows * self.cols // 64 * 36
        self.at = BASE + t["offset"]
        # the scales: tiles of 128 rows x 4 groups, within one [32 rows][4 bands of 32 rows][4 groups]
        f.seek(self.at + self.rows * self.cols // 2)
        s = np.frombuffer(f.read(self.rows * self.cols // 16), np.uint8)
        s = s.reshape(self.rows // 128, self.cols // 64, 32, 4, 4).transpose(0, 3, 2, 1, 4)
        self.scales = s.reshape(self.rows, self.cols // 16)

    def values(self, r):
        """rows r (ascending or not) as float32 [len(r)][cols], without the matrix scale"""
        r = np.asarray(r)
        lo, hi = int(r.min()), int(r.max()) + 1
        f.seek(self.at + lo * self.cols // 2)
        c = np.frombuffer(f.read((hi - lo) * self.cols // 2), np.uint8).reshape(hi - lo, self.cols // 2)[r - lo]
        v = np.empty((len(r), self.cols))
        v[:, 0::2] = E2M1[c & 15]
        v[:, 1::2] = E2M1[c >> 4]
        return (v * np.repeat(UE4M3[self.scales[r]], 16, axis=1)).astype(np.float32)


class Hash:
    def __init__(self):
        self.h, self.i = 0, 0

    def add(self, v):
        b = (v.ravel() + np.float32(0)).view(np.uint32).astype(np.uint64)
        with np.errstate(over="ignore"):
            k = 2 * np.arange(self.i, self.i + b.size, dtype=np.uint64) + np.uint64(1)
            self.h = (self.h + int((b * k).sum(dtype=np.uint64))) % (1 << 64)
        self.i += b.size


def qkvg_rows():
    kv = meta["gguf_kv"]
    H, HK, D = (kv["museglimmer.attention." + k] for k in ("head_count", "head_count_kv", "key_length"))
    turned = lambda first, h: first + np.arange(h * D).reshape(h, 2, D // 2).swapaxes(1, 2).reshape(-1)
    q, k = turned(0, H), turned(2 * H * D, HK)
    return np.concatenate([q, k, 2 * H * D + HK * D + np.arange(HK * D), H * D + np.arange(H * D)])


def compute(name, ranges):
    stems = {"blk.0.qkvg": ["blk.0.attn_qgkv"], "blk.0.ffn_gate_up": ["blk.0.ffn_gate", "blk.0.ffn_up"]}.get(name, [name])
    parts = [Planes(s) for s in stems]
    order = qkvg_rows() if name.endswith("qkvg") else None
    h = Hash()
    for a, n in ranges:
        for r0 in range(a, a + n, 1024):
            for r in range(r0, min(r0 + 1024, a + n), 256):
                rows = np.arange(r, min(r + 256, a + n))
                if order is not None:
                    h.add(parts[0].values(order[rows]))
                else:
                    i = r // parts[0].rows if len(parts) > 1 else 0
                    h.add(parts[i].values(rows - i * parts[0].rows))
    return h.h, h.i


if len(sys.argv) > 2:
    bad = n = 0
    for l in open(sys.argv[2]):
        w = l.split()
        if not w or w[0] != "hash":
            continue
        h, c = compute(w[1], [tuple(map(int, x.split("+"))) for x in w[3].split(",")])
        ok = h == int(w[2], 16)
        n += 1
        bad += not ok
        print(f"{'same' if ok else 'DIFFERENT'} {w[1]} {h:016x} {c} values", flush=True)
    print("all the same" if n and not bad else f"{bad} of {n} differ")
    sys.exit(1 if bad or not n else 0)
for name in ("blk.0.qkvg", "blk.0.attn_output"):
    rows = 8704 if name.endswith("qkvg") else 6656
    print("hash", name, "%016x" % compute(name, [(0, rows)])[0], f"0+{rows}")
