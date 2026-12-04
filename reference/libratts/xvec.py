"""Cloning method 1 for Libra-TTS (no training): do Qwen3-TTS Base's speaker x-vectors live in the space of Libra's
voice rows? Each of Libra's own sample clips (samples/<lang>_<voice>.mp3 in its repository) through the Base
checkpoint's speaker encoder (qwen-tts' extract_speaker_embedding, float32 on the CPU), against the eight voice rows
of codec_emb.W (ids 3062-3071): cosines, norms, the nearest row, and a ridge-regularised linear map fitted
leave-one-voice-out (does a held-out voice's x-vector land near its row?).

    python xvec.py LIBRA_DIR BASE_DIR --out DIR [--clips a.wav b.mp3 ...]

Writes DIR/xvec.json (the table) and DIR/xvec_<clip>.npy for each clip (its x-vector, 2048 float32), and with
--clips the x-vectors of those recordings too (a reference to clone).
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libra")
    ap.add_argument("base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", nargs="*", default=[])
    a = ap.parse_args()
    import librosa
    import torch
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import load_file

    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(a.libra, "config.json")))
    W = load_file(os.path.join(a.libra, "model.safetensors"))["codec_emb.W"].float().numpy()
    voices = {v["name"]: v["id"] for v in cfg["voices"]}
    rows = {n: W[i] for n, i in voices.items()}
    m = Qwen3TTSModel.from_pretrained(a.base, device_map="cpu", dtype=torch.float32).model

    def emb(p):
        w, _ = librosa.load(p, sr=24000, mono=True)
        return m.extract_speaker_embedding(w.astype(np.float32), 24000).float().numpy()

    cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))  # noqa: E731
    out = {"row_norms": {n: float(np.linalg.norm(r)) for n, r in rows.items()},
           "row_cos": {n: {k: cos(r, s) for k, s in rows.items()} for n, r in rows.items()},
           "other_rows_mean_norm": float(np.linalg.norm(W[:2048], axis=1).mean()), "clips": {}}
    xs = {}
    for p in sorted(glob.glob(os.path.join(a.libra, "samples", "*.mp3"))) + a.clips:
        name = os.path.splitext(os.path.basename(p))[0]
        x = emb(p)
        xs[name] = x
        np.save(os.path.join(a.out, f"xvec_{name}.npy"), x.astype(np.float32))
        c = {n: cos(x, r) for n, r in rows.items()}
        out["clips"][name] = {"norm": float(np.linalg.norm(x)), "cos": c, "nearest": max(c, key=c.get)}
        print(name, f"|x| {np.linalg.norm(x):.2f}", "nearest", out["clips"][name]["nearest"],
              " ".join(f"{n} {v:.3f}" for n, v in c.items()))
    # the samples of one voice: how alike are their x-vectors (same speaker, other language)
    by_voice = {}
    for name, x in xs.items():
        if "_" in name and name.split("_", 1)[1] in rows:
            by_voice.setdefault(name.split("_", 1)[1], []).append(x)
    out["xvec_cos_same_voice"] = {v: [cos(xa, xb) for i, xa in enumerate(l) for xb in l[i + 1:]] for v, l in by_voice.items()}
    # a linear map x-vector -> voice row, ridge, fitted on the other voices' clips; tested on the held-out voice
    ridge = {}
    for lam in (1e-1, 1.0, 10.0):
        res = {}
        for held in by_voice:
            X = np.stack([x for v, l in by_voice.items() if v != held for x in l])
            Y = np.stack([rows[v] for v, l in by_voice.items() if v != held for _ in l])
            mx, my = X.mean(0), Y.mean(0)
            Xc, Yc = X - mx, Y - my
            # dual form (few samples): A = Xc^T (Xc Xc^T + lam I)^-1 Yc
            A = Xc.T @ np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(X)), Yc)
            pred = (np.mean(by_voice[held], 0) - mx) @ A + my
            c = {n: cos(pred, r) for n, r in rows.items()}
            res[held] = {"cos_own": c[held], "nearest": max(c, key=c.get)}
        ridge[str(lam)] = res
        print("ridge", lam, {k: (round(v["cos_own"], 3), v["nearest"]) for k, v in res.items()})
    out["ridge_leave_one_voice_out"] = ridge
    json.dump(out, open(os.path.join(a.out, "xvec.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
