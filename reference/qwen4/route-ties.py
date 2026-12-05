#!/usr/bin/env python3
"""route-ties.py MINE REF [LAYERS]: the router's choices of two runs compared row by row - the engine's ffn_moe_logits-N.f32
(`NS_CHECK_SAVE=MINE nextsycl llm check ...`) against a reference dump's (q4-dump.sh) - for each layer: the rows whose 8
experts differ, and for those the reference's own margin between its 8th and 9th logit (a tie the smallest rounding
flips). Plain Python. LAYERS: comma list (default every layer both hold)."""
import array
import os
import sys

E, K = 256, 8


def load(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def main():
    mine, ref = sys.argv[1], sys.argv[2]
    layers = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(64)
    print(f"{'layer':>5} {'rows':>6} {'differ':>7}  reference margin (8th - 9th logit) of the rows that differ")
    for l in layers:
        pa, pb = f"{mine}/ffn_moe_logits-{l}.f32", f"{ref}/ffn_moe_logits-{l}.f32"
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a, b = load(pa), load(pb)
        rows = min(len(a), len(b)) // E
        # the last `rows` rows of each (the engine's tap holds its last pass, the dump its last ubatch)
        a, b = a[len(a) - rows * E:], b[len(b) - rows * E:]
        margins = []
        for r in range(rows):
            ra, rb = a[r * E:(r + 1) * E], b[r * E:(r + 1) * E]
            ta = set(sorted(range(E), key=lambda i: -ra[i])[:K])
            ob = sorted(range(E), key=lambda i: -rb[i])
            if ta != set(ob[:K]):
                margins.append(rb[ob[K - 1]] - rb[ob[K]])
        margins.sort()
        shown = " ".join(f"{m:.2e}" for m in margins[:8]) + (" ..." if len(margins) > 8 else "")
        print(f"{l:>5} {rows:>6} {len(margins):>7}  {shown}{'  max ' + format(margins[-1], '.2e') if margins else ''}")


if __name__ == "__main__":
    main()
