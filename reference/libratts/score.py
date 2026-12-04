"""The Libra clone evaluation's scores (docs/ports/libra-tts.md): speaker likeness and word errors of each system's
speech against the speaker's real voice, on the CPU.

    python score.py PLAN.json GEN_DIR OUT.json [--base QWEN3_TTS_BASE_DIR]

PLAN.json: reference/libratts's prep (per speaker: `ref` - the clip cloned from -, `score` - a held-out clip of the
same speaker -, `enrol`). GEN_DIR: `<speaker>-<system>-<n>.wav` (n: the sentence, 1 or 2; system: builtin-<voice>,
m1, m1s085, m2, q3txv, q3ticl ...). Likeness is microsoft/wavlm-base-plus-sv's x-vector cosine against the held-out
clip (reference/voxtraltts/gate.py's, its same-speaker threshold ~0.86) and, with --base, Qwen3-TTS Base's own
speaker encoder's (the ECAPA x-vector method 1 clones with: biased toward it); words are Whisper small's WER.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "voxtraltts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate  # noqa: E402

SENT = {"1": "The old bridge was finally repaired after the storm, and the village came out to watch the first cart cross it.",
        "2": "Please remember to bring your notebook tomorrow, because we will review every chapter before the exam."}


def main():
    plan, gen, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else None
    ecapa = None
    if base:
        import librosa
        import torch
        from qwen_tts import Qwen3TTSModel
        m = Qwen3TTSModel.from_pretrained(base, device_map="cpu", dtype=torch.float32).model
        cache = {}

        def ecapa(p):
            if p not in cache:
                w, _ = librosa.load(p, sr=24000, mono=True)
                cache[p] = m.extract_speaker_embedding(w.astype(np.float32), 24000).float().numpy()
            return cache[p]
    fix = lambda p: p if os.path.exists(p) else os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), os.path.basename(p))  # noqa: E731
    rows = []
    for s, sp in plan.items():
        held = fix(sp["score"]["wav"])
        for f in sorted(glob.glob(os.path.join(gen, f"{s}-*.wav"))):
            name = os.path.basename(f)[len(s) + 1:-4]
            system, n = name.rsplit("-", 1)
            t = gate.transcribe(f, "english")
            r = {"speaker": s, "system": system, "n": n, "likeness": gate.likeness(held, f), "wer": gate.wer(SENT[n], t), "transcript": t}
            if ecapa:
                a, b = ecapa(held), ecapa(f)
                r["ecapa"] = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
            rows.append(r)
            print(json.dumps(r), flush=True)
        # the real voice against itself (the clip cloned from vs the held-out one): the ceiling
        r = {"speaker": s, "system": "real", "n": "ref", "likeness": gate.likeness(held, fix(sp["ref"]["wav"])), "wer": 0.0}
        if ecapa:
            a, b = ecapa(held), ecapa(fix(sp["ref"]["wav"]))
            r["ecapa"] = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        rows.append(r)
    json.dump(rows, open(out, "w"), indent=1)
    # the table: per system, the mean over speakers and sentences; builtin-best = each speaker's likeliest voice
    by = {}
    for r in rows:
        by.setdefault((r["speaker"], r["system"]), []).append(r)
    systems = sorted({k[1] for k in by})
    best = {}
    for s in plan:
        b = [k[1] for k in by if k[0] == s and k[1].startswith("builtin-")]
        if b:
            best[s] = max(b, key=lambda x: np.mean([r["likeness"] for r in by[(s, x)]]))
    table = {}
    for sysname in [x for x in systems if not x.startswith("builtin-")] + ["builtin-best"]:
        rr = [r for s in plan for r in by.get((s, best.get(s) if sysname == "builtin-best" else sysname), [])]
        if rr:
            table[sysname] = {k: float(np.mean([r[k] for r in rr])) for k in ("likeness", "wer", "ecapa") if k in rr[0]}
            table[sysname]["per_speaker"] = {s: float(np.mean([r["likeness"] for r in by.get((s, best.get(s) if sysname == "builtin-best" else sysname), [])] or [0]))
                                             for s in plan}
    # a run with no built-in voices (a cloning-only engine such as AuK) has no builtin-best row
    if "builtin-best" in table:
        table["builtin-best"]["voices"] = best
    print(json.dumps(table, indent=1))
    json.dump(table, open(out.replace(".json", "-table.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
