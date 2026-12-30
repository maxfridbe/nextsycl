"""idxcmp.py REFDIR MINEDIR: Ling-3.3's indexer, the engine (NS_CHECK_SAVE=MINEDIR of `llm check`) against llama.cpp-xylo's dump
(REFDIR): per MLA layer the pool scores' cosine over the pools each row sees, and the cells each row attends to - the
reference's kq_mask_dsa (0 kept, -inf dropped) against the engine's selection (indexer_sel [t][512] pools + the row's
incomplete pool) - as the share of rows with the same set and the mean overlap (|both| / |kept|). Pure Python (no numpy
on hardac1)."""
import math
import os
import sys
from array import array

ref, mine = sys.argv[1], sys.argv[2]
KP, POOL = 512, 4


def load(path, code="f"):
    a = array(code)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


idx = {}
for line in open(os.path.join(ref, "index.tsv")):
    c = line.rstrip("\n").split("\t")
    idx[c[0]] = [int(x) for x in c[2:6]]
T = len(open(os.path.join(ref, "tokens.txt")).read().split())
layers = sorted(int(n.split("-")[1]) for n in idx if n.startswith("kq_mask_dsa-"))
print(f"{T} tokens, MLA layers {layers}")
for l in layers:
    out = [f"layer {l:2d}"]
    sn = f"indexer_score-{l}"
    mp = os.path.join(mine, sn + ".f32")
    if sn in idx and os.path.exists(mp):
        npad = idx[sn][0]
        r = load(os.path.join(ref, sn + ".f32"))
        m = load(mp)
        n = len(m) // T
        dot = na = nb = 0.0
        mx, cnt, disagree = 0.0, 0, 0
        for t in range(T):
            for j in range(n):
                a, b = r[t * npad + j], m[t * n + j]
                fa, fb = math.isfinite(a), math.isfinite(b)
                if fa != fb:
                    disagree += 1
                if fa and fb:
                    dot += a * b
                    na += a * a
                    nb += b * b
                    mx = max(mx, abs(a - b))
                    cnt += 1
        out.append(f"scores cos {dot / math.sqrt(na * nb + 1e-30):.6f} over {cnt} (max |diff| {mx:.3e}; visibility differs at {disagree})")
    mn = f"kq_mask_dsa-{l}"
    sp = os.path.join(mine, f"indexer_sel-{l}.f32")
    if os.path.exists(sp):
        nkv = idx[mn][0]
        mask = load(os.path.join(ref, mn + ".f32"))
        sel = load(sp, "i")
        same, over, rows = 0, [], 0
        for t in range(T):
            if (t + 1) // POOL <= KP:
                continue
            rows += 1
            row = mask[t * nkv:(t + 1) * nkv]
            kept_ref = {i for i in range(nkv) if row[i] == 0.0}
            kept = set(range(POOL * ((t + 1) // POOL), t + 1))
            for j in sel[t * KP:(t + 1) * KP]:
                kept.update(range(POOL * j, POOL * j + POOL))
            same += kept == kept_ref
            over.append(len(kept & kept_ref) / max(1, len(kept_ref)))
        if rows:
            out.append(f"selection: {same}/{rows} rows the same cells, mean overlap {sum(over) / len(over):.4f}, min {min(over):.4f}")
    print("; ".join(out), flush=True)
