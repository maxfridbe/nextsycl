"""decode.py PACK.basalt [HASHES]: an independent decode of a Basalt NVFP4 pack of Qwen4-35B-A3B (numpy, from the formats'
definitions: OCP E2M1, UE4M3 and E4M3, the section table and meta.json of the pack), hashed a matrix a line as
`nextsycl llm kernels PACK.basalt` with NS_Q4N_HASH=1 hashes the values it reads back from the card: the sum of the float32
bits x (2 i + 1), mod 2^64. With HASHES (that program's output) every line of it is compared. Run it with `python3 -I`: the
pack is a download, read here as data only.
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


def at(sec, off, n):
    o, b = S[sec]
    assert off + n <= b
    f.seek(o + off)
    return np.frombuffer(f.read(n), np.uint8)


meta = json.loads(at("meta", 0, S["meta"][1]).tobytes())
dense = {w[0]: w for w in (l.split() for l in at("dense.index", 0, S["dense.index"][1]).tobytes().decode().splitlines()) if w[0] != "#"}


def ufp8(x):
    """4 exponent bits (bias 7), 3 of mantissa"""
    e, m = (x >> 3) & 15, x & 7
    return np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.int64) - 7))


UE4M3 = ufp8(np.arange(128))
UE4M3[127] = 0.0
E4M3 = np.concatenate([ufp8(np.arange(128)), -ufp8(np.arange(128))])
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def h(v):
    b = v.astype(np.float32).ravel().view(np.uint32).astype(np.uint64)
    with np.errstate(over="ignore"):
        return int((b * (2 * np.arange(b.size, dtype=np.uint64) + 1)).sum(dtype=np.uint64))


def nvfp4(raw):
    b = raw.reshape(-1, 36)
    s = UE4M3[b[:, :4] & 127]                                  # [blocks][4]
    c = b[:, 4:].reshape(-1, 4, 8)
    v = np.concatenate([E2M1[c & 15], E2M1[c >> 4]], axis=2)   # value j low nibble of byte j, j + 8 its high one
    return v * s[:, :, None]


def q2_0(c, d):
    """codes [blocks][16], four a byte, q + 1; scales [blocks] f16"""
    d = d.astype(np.float64)[:, None]
    q = np.stack([(c >> (2 * i)) & 3 for i in range(4)], axis=2).reshape(-1, 64)
    return (q.astype(np.float64) - 1) * d


def half_rows(name, ro, co):
    """a small BF16 matrix as the engine keeps it: half with a power of two a row (docs/ports/qwen4-nvfp4.md)"""
    w = dense[name]
    v = (at("dense", int(w[3]), int(w[4])).view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(ro, co).astype(np.float64)
    ex = np.floor(np.log2(np.abs(v).max(axis=1, keepdims=True)))
    return (v * 2.0 ** (14 - ex)).astype(np.float16)


def value(name):
    if name.startswith(("blk.0.ffn_exps.blob[", "mtp.experts.blob[")):
        ex, part = int(name.split("[")[1].split("]")[0]), ["gate", "up", "down"].index(name.rsplit(".", 1)[1])
        if name.startswith("mtp"):
            # planes: the codes of gate row r and up row r in turn, then down's; the scales in the same order
            x = at("mtp/experts", ex * 3 * 512 * 2048 // 64 * 18, 3 * 512 * 2048 // 64 * 18)
            nb = 512 * 2048 // 64
            c, s = x[:3 * nb * 16].reshape(-1, 16), x[3 * nb * 16:].view("<f2")
            if part == 2:
                return q2_0(c[2 * nb:], s[2 * nb:]), None
            return q2_0(c[:2 * nb].reshape(512, 2, 32, 16)[:, part].reshape(-1, 16), s[:2 * nb].reshape(512, 2, 32)[:, part].ravel()), None
        m = 512 * 2048 // 64 * 36
        blob = 3 * m + 16
        return nvfp4(at("experts", ex * blob + part * m, m)), at("experts", ex * blob + 3 * m + 4 * part, 4).view("<u4")[0]
    if name in meta["dense_i8"]["tensors"]:
        t = meta["dense_i8"]["tensors"][name]
        return at("dense_i8", t["offset"], t["in"] * t["out"]).view(np.int8), None
    if name in meta["hc_fp8"]["tensors"]:
        t = meta["hc_fp8"]["tensors"][name]
        return E4M3[at("hc_fp8", t["codes"], t["rows"] * t["cols"])], None
    w = dense[name]
    return half_rows(name, int(w[8]), int(w[7])), None


lines = [l.split() for l in open(sys.argv[2])] if len(sys.argv) > 2 else []
want = [l for l in lines if l and l[0] == "hash"]
bad = 0
for l in want:
    v, s = value(l[1])
    ok = h(v) == int(l[2], 16) and (s is None or len(l) < 5 or int(l[4], 16) == int(s))
    bad += not ok
    print(f"{'same' if ok else 'DIFFERENT'} {l[1]} {h(v):016x} {v.size} values")
if not want:
    for n in ["blk.0.ffn_exps.blob[0].gate", "blk.0.attn_qkv.weight", "blk.0.hc_attn_up.weight"]:
        print(n, f"{h(value(n)[0]):016x}")
    # what the products count on: no NaN codes, how small a weight times its scale gets (half's normals end at 2^-14)
    x = at("experts", 0, 256 * (3 * 589824 + 16)).reshape(256, -1)[:, :3 * 589824].reshape(-1, 36)
    sc = x[:, :4] & 127
    print("layer 0: scales of 127:", int((sc == 127).sum()), "subnormal:", int((sc < 8).sum()), "of", sc.size, "smallest", float(UE4M3[sc[sc > 0].min()]))
print("all the same" if want and not bad else f"{bad} differ" if want else "")
sys.exit(1 if bad else 0)
