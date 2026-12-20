#!/usr/bin/env python3
"""Fetch only NemoChonk's vision tower from mistralai/NemoChonk-Nano-95B-A7B-Preview by HTTP range (the tower, the
pre-projector norm, the patch merger and the adapter: 276 tensors, 3.34 GB of BF16, all in consolidated-00003), so the
20 GB shard is not downloaded whole; also params.json. Writes OUT/vision.safetensors (the tensors as stored, BF16) and
OUT/params.json. The bytes are data, read back by vis-ref.py; nothing downloaded is executed.

    python3 -I vis-fetch.py --out DIR [--revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07]
"""
import argparse
import json
import os
import struct
import urllib.request

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
PREFIXES = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")


def get(url, rng=None):
    req = urllib.request.Request(url)
    if rng:
        req.add_header("Range", "bytes=%d-%d" % rng)
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default="8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = "https://huggingface.co/%s/resolve/%s/" % (REPO, a.revision)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "params.json"), "wb") as f:
        f.write(get(base + "params.json"))
    index = json.loads(get(base + "consolidated.safetensors.index.json"))["weight_map"]
    want = sorted(k for k in index if k.startswith(PREFIXES))
    shards = sorted({index[k] for k in want})
    out_meta, chunks, at = {}, [], 0
    for shard in shards:
        url = base + shard
        n, = struct.unpack("<Q", get(url, (0, 7)))
        hdr = json.loads(get(url, (8, 8 + n - 1)))
        data0 = 8 + n
        for k in want:
            if index[k] != shard:
                continue
            m = hdr[k]
            b0, b1 = m["data_offsets"]
            chunks.append((url, data0 + b0, data0 + b1 - 1))
            out_meta[k] = {"dtype": m["dtype"], "shape": m["shape"], "data_offsets": [at, at + b1 - b0]}
            at += b1 - b0
    hj = json.dumps(out_meta, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    path = os.path.join(a.out, "vision.safetensors")
    with open(path + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj)
        for i, (url, b0, b1) in enumerate(chunks):
            f.write(get(url, (b0, b1)))
            if i % 20 == 0:
                print("%d / %d tensors" % (i + 1, len(chunks)), flush=True)
    os.replace(path + ".part", path)
    print("%d tensors, %.2f GB -> %s" % (len(want), at / 1e9, path))


if __name__ == "__main__":
    main()
