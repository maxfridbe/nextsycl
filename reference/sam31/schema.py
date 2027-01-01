"""Print the FP32 tensor schema for the pinned SAM 3.1 checkpoint."""

import sys
import re
from collections import defaultdict

import torch

weights = torch.load(sys.argv[1], weights_only=True, mmap=True, map_location="cpu")
groups = defaultdict(list)
for key, tensor in sorted(weights.items()):
    if key.endswith(".attn.freqs_cis"):
        continue  # ViT rotary phases are computed in the SYCL kernel.
    assert tensor.dtype == torch.float32
    match = re.search(r"\.(\d+)\.", key)
    shape = " ".join(map(str, tensor.shape))
    if match:
        pattern = key[: match.start(1)] + "*" + key[match.end(1) :]
        groups[pattern, shape].append(int(match[1]))
    else:
        groups[key, shape] = []
for (pattern, shape), indices in sorted(groups.items()):
    if indices and sorted(indices) != list(range(len(indices))):
        for index in sorted(indices):
            print(1, pattern.replace("*", str(index)), shape)
    else:
        print(
            len(indices) or 1,
            pattern.replace("*", "0") if len(indices) == 1 else pattern,
            shape,
        )
