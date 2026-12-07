"""The conversion pairs of the quality check (reference/libratts's plan.json: four LibriSpeech speakers): each speaker's
held-out clip (`score`) is converted into the next speaker's voice, the target speaker's `ref` clip being the prompt.

    python pairs.py PLAN.json            -> prints `name source.wav prompt.wav held-out.wav`, one pair a line
"""
import json
import os
import sys

plan = json.load(open(sys.argv[1]))
spk = list(plan)
d = os.path.dirname(os.path.abspath(sys.argv[1]))
fix = lambda p: p if os.path.exists(p) else os.path.join(d, os.path.basename(p))  # noqa: E731
for i, s in enumerate(spk):
    t = spk[(i + 1) % len(spk)]
    print(f"{s}to{t}", fix(plan[s]["score"]["wav"]), fix(plan[t]["ref"]["wav"]), fix(plan[t]["score"]["wav"]))
