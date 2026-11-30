"""Jeveration on the CPU - the reference for nextsycl's engine (image/jeveration): the authors' own pipeline
(github.com/Carol-lyh/Jeveration at cf74be36efe522bdf49adc3326fe233190731812, its `jeveration/` package, run as it is) on
the files the engine loads, given ONE random state, with every stage's tensors dumped for `nextsycl image check`.

The engine's own random state and draws are its own (not torch's), so the check feeds each stage the reference's input
instead: the dump holds the random state (`state`, `t`), the decision rows, the backbone's output, the head's logits,
the codes the reference sampled from them (torch.multinomial), CLIP's text states and the decoder's picture.

The backbone runs in bfloat16 on the CPU (the reference loads float32 off a GPU, 17 GB; bfloat16 is the weights' own
type and what the GPU run computes in). The heads and the decoder run in float32.

Setup (any machine, CPU only; ~15 GB of memory, a few minutes):

    pip install --index-url https://download.pytorch.org/whl/cpu torch
    pip install transformers==5.12.1 safetensors open_clip_torch==3.3.0 omegaconf einops numpy pillow huggingface_hub
    SRC:       a clone of github.com/Carol-lyh/Jeveration at the commit above
    BACKBONE:  Qwen/Qwen3.5-4B at 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a (config, tokenizer, the two safetensors shards;
               `model.safetensors-0000N-of-00002.safetensors` named as the index names them)
    TATITOK:   turkeyju/tokenizer_tatitok_bl128_vq at 7650d466a955c754265d20e57513518a4e049f00 (config.json, model.safetensors)
    CLIP:      timm/vit_large_patch14_clip_336.openai at 81e38efc4637de5023b10e75a7f9bd1c6fa6b010 (open_clip_model.safetensors)

    python -I ref.py --src SRC --backbone BACKBONE --weights jeveration.pt --decoder decoder512.pt --tatitok TATITOK
                     --clip CLIP --out DIR [--prompt TEXT] [--seed 7] [--threads 16] [--taps 1,4,16,32]

Dumps (DIR, .npy float32 unless said): prompt.txt; seed.txt; t.txt (the masked share); ids.npy (int32: the template's
tokens); clip_ids.npy (int32 [77]); state [128, 64] (the random state); rows [128, 2560] (the decision rows after the
prompt, as bfloat16 values); tap_L<n> [128, 2560] (the residual stream's decision rows after n layers); hq [128, 2560]
(the backbone's final normed rows); proj [128, 64] and u [128, 2048] (the head's); logits [128, 8192]; codes [128] (int32);
clip [77, 768] (CLIP's per-position text states); img_raw [512, 512, 3] (the decoder's picture before the clamp, in [0, 1]);
img [512, 512, 3] (the bytes, as floats); ref.png.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--decoder", required=True)
    ap.add_argument("--tatitok", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A lone pine tree on a small island in a calm lake at dawn, soft mist, oil painting.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--taps", default="1,4,16,32")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)

    import jeveration.pipeline as P
    from jeveration.backbone import backbone_forward, load_backbone as _lb
    from jeveration.random_state import sample_random_state
    from jeveration.images import to_uint8

    # the backbone in bfloat16 on the CPU too (the pipeline picks float32 off a GPU: 17 GB)
    P.load_backbone = lambda source, dtype=None: _lb(source, torch.bfloat16)
    t0 = time.time()
    pipe = P.JeverationPipeline(a.weights, decoder=a.decoder, backbone=a.backbone, tatitok=a.tatitok, clip=a.clip, device="cpu", fix_kernels=False)
    model = pipe.model
    model.visual = torch.nn.Identity()   # the vision tower is not used: give its memory back
    gc.collect()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    def save(name, x):
        np.save(os.path.join(a.out, name + ".npy"), x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=np.float32))

    open(os.path.join(a.out, "prompt.txt"), "w").write(a.prompt + "\n")
    open(os.path.join(a.out, "seed.txt"), "w").write(f"{a.seed}\n")
    with torch.no_grad():
        ids, mask = pipe.ptok([a.prompt])
        np.save(os.path.join(a.out, "ids.npy"), ids[0].numpy().astype(np.int32))
        np.save(os.path.join(a.out, "clip_ids.npy"), pipe.codec.clip_tokenizer([a.prompt])[0].numpy().astype(np.int32))
        gen = pipe.generator(a.seed)
        state, t = sample_random_state(model.mask_emb, model.codebook_std, 1, gen)
        save("state", state[0])
        open(os.path.join(a.out, "t.txt"), "w").write(f"{float(t[0])!r}\n")
        emb = model.lm.embed_tokens(ids)
        tc = (model.t_mlp(t) + model.h_mlp(torch.zeros_like(t)))[:, None]
        c = model.cond(t)
        tail = (model.z_in(state.float()) + model.z_pos + tc).to(emb.dtype)
        save("rows", tail[0])
        taps = {}
        hooks = []
        for n in [int(x) for x in a.taps.split(",") if x]:
            def hook(_m, _i, out, n=n):
                h = out[0] if isinstance(out, tuple) else out
                taps[n] = h[0, -tail.shape[1]:].detach().float().clone()
            hooks.append(model.lm.layers[n - 1].register_forward_hook(hook))
        t1 = time.time()
        mask2 = torch.cat([mask, mask.new_ones(1, tail.shape[1])], 1)
        h = backbone_forward(model.lm, torch.cat([emb, tail], 1), mask2, tail.shape[1])
        print(f"backbone {time.time() - t1:.0f} s", flush=True)
        for hk in hooks:
            hk.remove()
        for n, v in taps.items():
            save(f"tap_L{n}", v)
        hq = h[:, -model.n_tok:].float()
        save("hq", hq[0])
        proj, u = model.head(hq, state.float(), c)
        save("proj", proj[0])
        save("u", u[0])
        logits = model.code_head(proj.float()) + model.code_wide(u.float())
        save("logits", logits[0])
        probs = torch.softmax(logits.float(), -1)
        codes = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=gen).view(1, model.n_tok)
        np.save(os.path.join(a.out, "codes.npy"), codes[0].numpy().astype(np.int32))
        tg = pipe.codec.text_guidance([a.prompt]).float()
        save("clip", tg[0])
        img = pipe.codec.decode(codes, [a.prompt])
        save("img_raw", img[0].permute(1, 2, 0))
        u8 = to_uint8(img)[0]
        np.save(os.path.join(a.out, "img.npy"), u8.astype(np.float32))
        from PIL import Image
        Image.fromarray(u8).save(os.path.join(a.out, "ref.png"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
