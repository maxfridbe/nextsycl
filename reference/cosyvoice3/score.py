"""Voice conversion scores (docs/ports/cosyvoice3-vc.md): for each pair of pairs.py, the converted speech's speaker likeness to the
target speaker (WavLM-base-plus-sv x-vector cosine against the target's held-out clip) and to the source speaker (against the source
clip itself), and its word error rate against the source's transcript (Whisper small), on the CPU.

    python score.py PLAN.json GEN_DIR OUT.json [--system NAME]

GEN_DIR holds `<pair>.wav` (pairs.py's names). The rows also carry the two baselines: the unconverted source against the target's held-out
clip, and the target's own prompt clip against its held-out clip (the ceiling).
"""
import glob
import json
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "voxtraltts"))
sys.path.insert(0, here)
import gate  # noqa: E402


def main():
    plan, gen, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    d = os.path.dirname(os.path.abspath(sys.argv[1]))
    fix = lambda p: p if os.path.exists(p) else os.path.join(d, os.path.basename(p))  # noqa: E731
    spk = list(plan)
    rows = []
    for i, s in enumerate(spk):
        t = spk[(i + 1) % len(spk)]
        name = f"{s}to{t}"
        f = os.path.join(gen, name + ".wav")
        if not os.path.exists(f):
            continue
        src, prm, held = fix(plan[s]["score"]["wav"]), fix(plan[t]["ref"]["wav"]), fix(plan[t]["score"]["wav"])
        text = plan[s]["score"]["text"]
        said = gate.transcribe(f, "english")
        r = {"pair": name, "to_target": gate.likeness(held, f), "to_source": gate.likeness(src, f), "wer": gate.wer(text, said),
             "source_to_target": gate.likeness(held, src), "prompt_to_target": gate.likeness(held, prm), "transcript": said}
        rows.append(r)
        print(json.dumps(r), flush=True)
    keys = ("to_target", "to_source", "wer", "source_to_target", "prompt_to_target")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys} if rows else {}
    json.dump({"rows": rows, "mean": mean}, open(out, "w"), indent=1)
    print(json.dumps(mean))


if __name__ == "__main__":
    main()
