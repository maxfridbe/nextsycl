"""The text encoder stage of Ideogram-4.6-dev on the CPU (float32 from the bf16 file) for nextsycl's check (te): ComfyUI's own
Ideogram4TEModel (imported from the pinned clone, see ref.py: commit c21722a1c0b596629d055ac5f55490f42859ecdb) on
qwen3vl_8b_bf16.safetensors, the tokens from transformers' Qwen2Tokenizer on the tokenizer files ComfyUI ships.

    python3 ref_te.py --te qwen3vl_8b_bf16.safetensors --out DIR --prompt "a poster that says HELLO" [--comfy /ComfyUI]

Dumps (DIR): prompt.txt, te_ids.npy (int32 [L]), te_taps.npy float32 [L, 53248] (feature = h * 13 + tap).
"""
import argparse
import os
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--te", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--comfy", default="/ComfyUI")
    a = ap.parse_args()
    sys.path.insert(0, a.comfy)
    sys.argv = sys.argv[:1]
    from comfy.cli_args import args
    args.cpu = True
    import importlib.machinery
    import types
    from unittest import mock
    for m in ("torchvision", "torchvision.transforms", "torchvision.transforms.functional", "torchvision.ops"):
        mod = types.ModuleType(m)
        mod.__spec__ = importlib.machinery.ModuleSpec(m, None)
        mod.__getattr__ = lambda name, _m=mock.MagicMock(): _m
        sys.modules.setdefault(m, mod)
    import comfy.utils
    import comfy.text_encoders.ideogram4 as ig
    from transformers import Qwen2Tokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = Qwen2Tokenizer.from_pretrained(os.path.join(a.comfy, "comfy/text_encoders/qwen25_tokenizer"))
    text = a.prompt if a.prompt.startswith("<|im_start|>") else "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n".format(a.prompt)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    print("tokens", len(ids), ids[:8], flush=True)
    sd = comfy.utils.load_torch_file(a.te)
    model = ig.Ideogram4TEModel(device="cpu", dtype=torch.float32)
    missing, unexpected = model.load_sd({k: v for k, v in sd.items() if not k.startswith(("model.visual", "lm_head"))}) or (None, None)
    print("loaded", flush=True)
    out, _, _ = model.encode_token_weights({"qwen3vl_8b": [[(i, 1.0) for i in ids]]})
    out = out[0].float().numpy()  # [L, 53248]
    print("taps", out.shape, "mean", out.mean(), "std", out.std(), flush=True)
    open(os.path.join(a.out, "prompt.txt"), "w").write(a.prompt)
    np.save(os.path.join(a.out, "te_ids.npy"), np.array(ids, dtype=np.int32))
    np.save(os.path.join(a.out, "te_taps.npy"), out.astype(np.float32))


if __name__ == "__main__":
    main()
