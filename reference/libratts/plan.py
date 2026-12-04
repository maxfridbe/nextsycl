"""enroll.py's draws written out: each step's clips (in their random order) and the frames of each its residual term
reads, made with numpy exactly as enroll.py makes them - for `nextsycl audio libra-fit --plan PLAN.json`, so the GPU
fit takes the same steps as the CPU one (a parity check).

    python plan.py --codes ROW.codes --clips N --steps 150 [--frames-per-step 1500] [--seed 0] --out PLAN.json

ROW.codes: enroll.py's cache of the clips' codes (0.npy ..), for their frame counts.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--clips", type=int, required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--frames-per-step", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = [len(np.load(os.path.join(a.codes, f"{i}.npy"))) for i in range(a.clips)]
    train = list(range(max(1, len(frames) - 1)))
    rng = np.random.default_rng(a.seed)
    plan = []
    for _ in range(a.steps):
        budget, step = a.frames_per_step, []
        for i in rng.permutation(train):
            if budget <= 0:
                break
            tf = frames[i]
            step.append([int(i), [int(x) for x in rng.choice(tf, size=min(tf, 64), replace=False)]])
            budget -= tf
        plan.append(step)
    json.dump(plan, open(a.out, "w"))


if __name__ == "__main__":
    main()
