"""The magic prompt's writer on the CPU (bfloat16, the dtype Ideogram runs it in) for nextsycl's check (magic): transformers'
Qwen3-VL-8B on qwen3vl_8b_bf16.safetensors with the LoRA of ideogram-ai/Ideogram-4.6-dev's magic_prompt_lora/ applied the way
Ideogram's own `HookedLora` does (a forward hook adding B(A(x)) * alpha / r to each adapted linear) and that folder's lm_head,
the prompt rendered by that folder's chat_template.jinja and tokenizer. Greedy, N tokens, the logits of every step kept.
No ComfyUI code runs here (the pinned clone c21722a1c0b596629d055ac5f55490f42859ecdb is for ref.py, ref_vae.py and ref_te.py).

    python3 ref_magic.py --te qwen3vl_8b_bf16.safetensors --lora magic_prompt_lora --config config.json --out DIR \\
        --call brief|caption --text "a poster that says HELLO" [--aspect 1:1] [--tokens 48]

Dumps (DIR): mp_call.txt, mp_aspect.txt, mp_text.txt, mp_rendered.txt, mp_ids.npy (int32 [L]), mp_gen.npy (int32 [N]),
mp_logits.npy (float32 [N, vocab]: the head's raw logits at each token), mp_answer.txt (the text written).
"""
import argparse
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

torch.set_grad_enabled(False)


class Hooks:
    """Ideogram's HookedLora: out + B(A(x)) * alpha / r on every adapted linear"""

    def __init__(self, model, lora_dir):
        cfg = json.load(open(os.path.join(lora_dir, "adapter_config.json")))
        self.scale = cfg["lora_alpha"] / cfg["r"]
        pairs = {}
        for k, t in load_file(os.path.join(lora_dir, "adapter_model.safetensors")).items():
            path, part, _ = k[len("base_model.model.model."):].rsplit(".", 2)
            pairs.setdefault(path, {})[part] = t
        n = 0
        for path, p in pairs.items():
            if path.startswith("visual"):
                continue  # text only: the vision tower reads no picture here
            m = model.model.get_submodule(path)
            m.register_forward_hook(self.hook(p["lora_A"], p["lora_B"]))
            n += 1
        print("lora hooks", n, "scale", self.scale, flush=True)

    def hook(self, a, b):
        def f(module, args, output):
            d = F.linear(F.linear(args[0].to(a.dtype), a), b) * self.scale
            return (output.to(a.dtype) + d).to(output.dtype)
        return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--te", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--call", default="brief", choices=["brief", "caption"])
    ap.add_argument("--text", required=True)
    ap.add_argument("--aspect", default="1:1")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoConfig, PreTrainedTokenizerFast, Qwen3VLForConditionalGeneration
    os.makedirs(a.out, exist_ok=True)
    system = json.load(open(os.path.join(a.lora, "system_prompts.json")))["text_to_image_" + a.call]["text"]
    tok = PreTrainedTokenizerFast.from_pretrained(a.lora)
    user = f"Aspect ratio: {a.aspect}\nPrompt: {a.text}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": [{"type": "text", "text": user}]}]
    rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(rendered, add_special_tokens=False, return_tensors="pt")["input_ids"]
    print("prompt tokens", ids.shape[1], flush=True)
    config = AutoConfig.from_pretrained(a.config)
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration(config)
    sd = load_file(a.te)
    mapped = {}
    for k, v in sd.items():
        if k == "lm_head.weight":
            continue
        if k.startswith("model.visual."):
            mapped["model.visual." + k[len("model.visual."):]] = v
        elif k.startswith("model."):
            mapped["model.language_model." + k[len("model."):]] = v
    head = load_file(os.path.join(a.lora, "lm_head.safetensors"))["lm_head.weight"]
    mapped["lm_head.weight"] = head
    missing, unexpected = model.load_state_dict(mapped, strict=False, assign=True)
    print("missing", [m for m in missing if "rotary" not in m and "inv_freq" not in m][:5], "unexpected", unexpected[:5], flush=True)
    lm = model.model.language_model
    lm.rotary_emb = type(lm.rotary_emb)(config=config.text_config)
    model.eval()
    Hooks(model, a.lora)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=a.tokens,
                         return_dict_in_generate=True, output_logits=True, eos_token_id=[151645, 151643], pad_token_id=151643,
                         temperature=None, top_p=None, top_k=None)
    gen = out.sequences[0, ids.shape[1]:]
    logits = torch.stack([l[0].float() for l in out.logits]).numpy()
    answer = tok.decode(gen, skip_special_tokens=True)
    print("written", len(gen), repr(answer[:300]), flush=True)
    w = lambda n, s: open(os.path.join(a.out, n), "w").write(s)
    w("mp_call.txt", a.call)
    w("mp_aspect.txt", a.aspect)
    w("mp_text.txt", a.text)
    w("mp_rendered.txt", rendered)
    w("mp_answer.txt", answer)
    np.save(os.path.join(a.out, "mp_ids.npy"), ids[0].numpy().astype(np.int32))
    np.save(os.path.join(a.out, "mp_gen.npy"), gen.numpy().astype(np.int32))
    np.save(os.path.join(a.out, "mp_logits.npy"), logits.astype(np.float32))


if __name__ == "__main__":
    main()
