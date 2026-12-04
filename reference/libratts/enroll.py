"""Cloning method 2 for Libra-TTS (enrolment): a voice row fitted to recordings of a speaker through the frozen model.

The model reads a voice as one row of its codec embedding (codec_emb.W[3062..3071], the prompt's voice slot). Here
that row is the only thing trained: each recording's 12 Hz codec frames (Qwen3-TTS's speech tokenizer, the codec
Libra speaks) are teacher-forced after the prompt of its transcript, and the row moves to make them likely - the
cross-entropy of every frame's first code (and of the end of speech) under the talker, plus, weighted, of the fifteen
residual codes under the code predictor (which reads the talker's hidden state, so the row reaches it too).
libra_tts' own PyTorch model in float32 (on the CPU, or an XPU); nothing else changes.

    python enroll.py LIBRA_DIR --code LIBRA_CHECKOUT --clips CLIPS.json --tokenizer SPEECH_TOKENIZER_DIR --out ROW.npy
                     [--init XVEC.npy | --init-voice nearest|nina|...] [--init-scale 1] [--steps 150] [--lr 0.01] [--residual 0.5]
                     [--frames-per-step 1500] [--device cpu|xpu] [--report REPORT.json] [--seed 0]

CLIPS.json: [{"wav": "a.wav", "text": "what it says", "lang": "en"}, ...] (each clip an utterance of up to ~20 s; the
last one is held out to report on). The codes are cached beside ROW.npy (ROW.codes/). Prints a JSON line a step
({"step", "loss", "ce0", "ce_res"}); the report has the losses of the init, of the nearest built-in voice and of the
fitted row on every clip.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--code", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--tokenizer", required=True, help="Qwen3-TTS's speech_tokenizer directory (its 12 Hz codec's encoder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--init-voice", default=None, help="a built-in voice to start from; nearest (the default without --init): the one whose row makes the clips likeliest")
    ap.add_argument("--init-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--residual", type=float, default=0.5, help="the residual codes' cross-entropy weight (0: the first code only)")
    ap.add_argument("--frames-per-step", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--report", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import torch
    import torch.nn.functional as F
    from libra_tts.config import Config
    from libra_tts.frontend import FrontEnd
    from libra_tts.prompt import Tokenizer, build_prompt
    from libra_tts.torch_backend import TorchBackend, _rms

    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    dev = torch.device(a.device)
    cfg = Config(a.model)
    tok = Tokenizer(cfg)
    front = FrontEnd(cfg, tok)
    clips = json.load(open(a.clips))
    cache = os.path.splitext(a.out)[0] + ".codes"
    os.makedirs(cache, exist_ok=True)

    # the recordings' codes (cached)
    codes = []
    enc = None
    for i, c in enumerate(clips):
        p = os.path.join(cache, f"{i}.npy")
        if not os.path.exists(p):
            if enc is None:
                from qwen_tts import Qwen3TTSTokenizer
                enc = Qwen3TTSTokenizer.from_pretrained(a.tokenizer, device_map="cpu")
            import librosa
            w, _ = librosa.load(c["wav"], sr=24000, mono=True)
            np.save(p, enc.encode(w.astype(np.float32), sr=24000).audio_codes[0].numpy().astype(np.int64))
        codes.append(np.load(p))
    del enc
    print(json.dumps({"clips": len(clips), "frames": [int(len(x)) for x in codes]}), flush=True)

    be = TorchBackend(cfg, device=str(dev), dtype=torch.float32, compile=False)
    del be.decoder
    T, P = be.talker, be.predictor
    G = cfg.num_groups
    voice0 = cfg.default_voice
    vid = cfg.voice_id(voice0)

    # each clip's prompt (its transcript, the voice slot left for the row) and its frames' input rows, made once
    ex = []
    with torch.no_grad():
        for c, cd in zip(clips, codes):
            text = " ".join(c["text"].split())
            if c.get("lang", "en") == "en":
                text = front.en.apply(text)
            p = build_prompt(cfg, front.encode(text, c.get("lang", "en")), voice0, c.get("lang", "en"))
            ti = torch.from_numpy(p.text_ids.astype(np.int64))[None].to(dev)
            ci = torch.from_numpy(p.codec_ids.astype(np.int64))[None].to(dev)
            cm = torch.from_numpy(p.codec_mask)[None, :, None].float().to(dev)
            slot = int(np.nonzero((p.codec_ids == vid) & p.codec_mask)[0][0])
            keep = torch.ones_like(cm)
            keep[0, slot] = 0
            base = be.text_embed(ti) + be.codec_emb(ci) * cm * keep
            cdt = torch.from_numpy(cd).to(dev)
            e = be.codec_emb(cdt[:, 0])
            for g in range(G - 1):
                e = e + be.pred_emb[g](cdt[:, g + 1])
            fr = (e + be.pad_embed)[None]
            # the predictor's inputs but the talker's hidden state: code 0's row, then codes 1..14
            pin = torch.stack([be.codec_emb(cdt[:, 0])] + [be.pred_emb[g](cdt[:, g + 1]) for g in range(G - 2)], 1)
            pin = be.proj(pin)
            ex.append({"base": base, "slot": slot, "frames": fr, "codes": cdt, "pin": pin, "P": len(p)})

    def losses(v, i, sub=None):
        """CE of clip i's first codes (and end) and of its residual codes (a subsample of frames, `sub`)"""
        x = ex[i]
        row = torch.zeros_like(x["base"])
        row[0, x["slot"]] = v
        h = torch.cat([x["base"] + row, x["frames"]], 1)
        n = h.shape[1]
        cs = T.rope(torch.arange(n, device=dev)[None])
        for k in range(len(T.layers)):
            h = T.layer(k, h, cs, lambda _i, kk, vv: (kk, vv), causal=True)
        hn = _rms(h[0, x["P"] - 1:], T.norm, T.eps)
        tf = len(x["codes"])
        tgt = torch.cat([x["codes"][:, 0], torch.tensor([cfg.codec_ids["eos"]], device=dev)])
        ce0 = F.cross_entropy(be.codec_head(hn), tgt)
        if a.residual <= 0:
            return ce0, torch.zeros((), device=dev)
        idx = torch.arange(tf, device=dev) if sub is None else sub
        q = torch.cat([be.proj(hn[idx])[:, None], x["pin"][idx]], 1)
        cs2 = P.rope(torch.arange(G, device=dev)[None].expand(len(idx), G))
        for k in range(len(P.layers)):
            q = P.layer(k, q, cs2, lambda _i, kk, vv: (kk, vv), causal=True)
        q = _rms(q, P.norm, P.eps)
        ce = 0
        for g in range(1, G):
            ce = ce + F.cross_entropy(be.pred_head[g - 1](q[:, g]), x["codes"][idx, g])
        return ce0, ce / (G - 1)

    def evaluate(v):
        out = []
        with torch.no_grad():
            for i in range(len(ex)):
                c0, cr = losses(v, i)
                out.append({"ce0": float(c0), "ce_res": float(cr)})
        return out

    rows = be.codec_emb.W
    builtin = {n: rows[cfg.voice_id(n)].clone() for n in cfg.voices}
    t0 = time.time()
    ev_builtin = {n: evaluate(r) for n, r in builtin.items()}
    nearest = min(ev_builtin, key=lambda n: sum(e["ce0"] for e in ev_builtin[n]))
    if a.init:
        v0 = torch.from_numpy(np.load(a.init).astype(np.float32).reshape(-1)).to(dev) * a.init_scale
    else:
        v0 = builtin[nearest if a.init_voice in (None, "nearest") else a.init_voice].clone()
    ev_init = evaluate(v0)
    print(json.dumps({"init_ce0": [round(e["ce0"], 4) for e in ev_init], "nearest": nearest,
                      "nearest_ce0": [round(e["ce0"], 4) for e in ev_builtin[nearest]], "eval_s": round(time.time() - t0, 1)}), flush=True)

    v = torch.nn.Parameter(v0.clone())
    opt = torch.optim.Adam([v], lr=a.lr)
    train = list(range(max(1, len(ex) - 1)))
    rng = np.random.default_rng(a.seed)
    hist = []
    t0 = time.time()
    for step in range(a.steps):
        lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, a.steps))))
        for gr in opt.param_groups:
            gr["lr"] = lr
        opt.zero_grad()
        budget, tot, n0, nr = a.frames_per_step, 0.0, 0.0, 0.0
        order = rng.permutation(train)
        used = 0
        for i in order:
            if budget <= 0:
                break
            tf = len(ex[i]["codes"])
            sub = torch.from_numpy(rng.choice(tf, size=min(tf, 64), replace=False)).to(dev)
            c0, cr = losses(v, i, sub)
            loss = c0 + a.residual * cr
            loss.backward()
            tot += float(loss.detach())
            n0 += float(c0.detach())
            nr += float(cr.detach())
            used += 1
            budget -= tf
        opt.step()
        h = {"step": step + 1, "loss": round(tot / used, 4), "ce0": round(n0 / used, 4), "ce_res": round(nr / used, 4),
             "norm": round(float(v.norm()), 3), "s": round(time.time() - t0, 1)}
        hist.append(h)
        print(json.dumps(h), flush=True)
    vf = v.detach()
    np.save(a.out, vf.cpu().numpy().astype(np.float32))
    ev_fit = evaluate(vf)
    rep = {"clips": [{"wav": c["wav"], "frames": int(len(cd))} for c, cd in zip(clips, codes)], "held_out": len(ex) - 1 if len(ex) > 1 else None,
           "init": a.init or (nearest if a.init_voice in (None, "nearest") else a.init_voice), "init_ce": ev_init, "nearest_builtin": nearest, "nearest_ce": ev_builtin[nearest],
           "builtin_ce0_mean": {n: float(np.mean([e["ce0"] for e in r])) for n, r in ev_builtin.items()},
           "fitted_ce": ev_fit, "steps": a.steps, "lr": a.lr, "residual": a.residual, "seconds": round(time.time() - t0, 1),
           "cos_init": float(F.cosine_similarity(vf, v0, 0)), "cos_nearest": float(F.cosine_similarity(vf, builtin[nearest], 0)), "history": hist}
    print(json.dumps({k: rep[k] for k in ("nearest_builtin", "cos_init", "cos_nearest", "seconds")}), flush=True)
    print(json.dumps({"held_out_ce0": {"init": ev_init[-1]["ce0"], "nearest": ev_builtin[nearest][-1]["ce0"], "fitted": ev_fit[-1]["ce0"]}}), flush=True)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
