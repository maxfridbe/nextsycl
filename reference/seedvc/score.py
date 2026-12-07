"""Singing conversion scores (docs/ports/seedvc.md): for each run of a plan, how well the converted singing keeps the source's melody and how
much it sounds like the target voice.

    python score.py PLAN.json OUT.json [--rmvpe /path/rmvpe.pt] [--seedvc /path/to/seed-vc]

PLAN.json: {"source": "song.wav", "runs": [{"name": "...", "wav": "out.wav", "target": "prompt.wav", "held": "another clip of the target.wav",
"pitch_shift": 0, "auto_f0_adjust": true}]}. Per run:

- melody: RMVPE's F0 (thred 0.03, 100 frames a second; the reference's own pitch network, run on the CPU) of the source and of the output,
  over the frames voiced in both. `f0_corr`: the correlation of their log F0 (the contour, any register); `contour_st`: the mean absolute
  semitone difference after the median offset between them is removed; `offset_st`: that offset (output minus source, in semitones: with
  auto_f0_adjust it is the move to the target's register, plus pitch_shift); `abs_st`: the mean absolute semitone error against the source
  shifted by pitch_shift alone (what a run without the register match should give); `voiced`: the share of the source's voiced frames that
  are voiced in the output.
- voice: `to_target`, WavLM-base-plus-sv's x-vector cosine of the output against the target's held-out clip (or its prompt when none is
  given); `to_source` against the source; `prompt_to_held` the target's own prompt against its held-out clip (the ceiling) and
  `source_to_target` the unconverted source against the target (the floor). See reference/voxtraltts/gate.py.
"""
import json
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "voxtraltts"))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def f0_of(path, rm):
    import librosa

    w = librosa.load(path, sr=16000)[0]
    return rm.infer_from_audio(w, thred=0.03)


def melody(src, out, shift):
    n = min(len(src), len(out))
    s, o = src[:n], out[:n]
    both = (s > 1) & (o > 1)
    if both.sum() < 10:
        return {"voiced": float((o[s > 1] > 1).mean()) if (s > 1).any() else 0.0, "f0_corr": None, "contour_st": None, "offset_st": None, "abs_st": None}
    ls, lo = np.log2(s[both]), np.log2(o[both])
    diff = 12 * (lo - ls)
    offset = float(np.median(diff))
    return {
        "voiced": float((o[s > 1] > 1).mean()),
        "f0_corr": float(np.corrcoef(ls, lo)[0, 1]),
        "contour_st": float(np.abs(diff - offset).mean()),
        "offset_st": offset,
        "abs_st": float(np.abs(diff - shift).mean()),
    }


def main():
    plan, out = json.load(open(sys.argv[1])), sys.argv[2]
    sys.path.insert(0, arg("--seedvc", "/var/mnt/4TBSSD/seedvc-work/seed-vc"))
    from modules.rmvpe import RMVPE

    import gate

    rm = RMVPE(arg("--rmvpe", "/var/mnt/4TBSSD/nextsycl-models/seed-vc/rmvpe.pt"), is_half=False, device="cpu")
    src = f0_of(plan["source"], rm)
    rows = []
    for r in plan["runs"]:
        held = r.get("held") or r["target"]
        row = {"name": r["name"], **melody(src, f0_of(r["wav"], rm), float(r.get("pitch_shift", 0)))}
        row["to_target"] = gate.likeness(held, r["wav"])
        row["to_source"] = gate.likeness(plan["source"], r["wav"])
        row["source_to_target"] = gate.likeness(held, plan["source"])
        row["prompt_to_held"] = gate.likeness(held, r["target"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    json.dump({"rows": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
