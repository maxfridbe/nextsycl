"""MOSS-SoundEffect-v2.0's own pipeline (OpenMOSS/MOSS-TTS moss_soundeffect_v2: WanAudioPipeline - the Qwen3 text
encoder, the Wan DiT, the DAC VAE, the flow-match scheduler) on the CPU in float32, with every stage nextsycl's engine
(audio/mosssfx) is checked against dumped as .npy for `nextsycl audio check`.

    TORCHDYNAMO_DISABLE=1 PYTHONPATH=reference/mosssfx/shims python ref.py MODEL_DIR REPO_DIR --out DIR \
        --prompt "..." [--seconds 10] [--steps 100] [--cfg 4] [--shift 5] [--seed 0] [--threads 12]

MODEL_DIR: OpenMOSS-Team/MOSS-SoundEffect-v2.0 as downloaded. REPO_DIR: a checkout of github.com/OpenMOSS/MOSS-TTS (its
moss_soundeffect_v2 package). The shims (ftfy, audiotools) stand in for two packages the reference venv lacks; the VAE's
checkpoint is read with weights_only=True (no pickled code runs).

Offline diagnosis only (Python is never at runtime). The call is MossSoundEffectPipeline.__call__'s - the prompt with its
" duration: X.Xs" suffix, a 30 s latent denoised, the waveform cut to the seconds asked - without its bfloat16 autocast:
the whole run is float32 (the engine's precision is checked against float32).

Dumps (DIR):
    request.json            the prompt as the tokenizer saw it, its ids, the settings, the sigmas / timesteps
    ids.npy                 the prompt's token ids (the valid ones; padding to 512 is not stored)
    te.npy                  the text encoder's last hidden state of those ids [n, 2048] (rows past n are zero)
    te_last.npy             the model's last_hidden_state (the normed one): the same as te.npy when hidden_states[-1] is
    noise.npy               the starting noise [128, 1500] (torch's CPU generator, seeded)
    ctx.npy                 the DiT's text embedding of the positive context [512, 1536]
    temb0.npy, tmod0.npy    step 0's time embedding [1536] and its projection [6, 1536]
    x0.npy, blk0.npy, blk_last.npy, head0.npy   step 0's positive call: the patch embedding, block 0's and the last block's
                            output [1500, 1536], the head's output [1500, 128]
    step_<i>_x.npy          each step's input latents [128, 1500]; step_<i>_vp.npy / _vn.npy the positive / negative velocity
    latents.npy             the sampler's output [128, 1500]
    audio_full.npy          the VAE's decode of the whole latent [1440000]; audio.npy cut to the seconds; audio.wav
"""

import argparse
import json
import os
import sys
import time

import numpy as np

OUT = None


def save(name, t):
    import torch
    a = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    np.save(os.path.join(OUT, name), np.ascontiguousarray(a))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("repo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="A dog barking loudly in a park.")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--step-dumps", type=int, default=12, help="dump each step's latents / velocities for the first N steps and the last")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)

    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.repo)
    from moss_soundeffect_v2.diffsynth.pipelines import wan_audio as wa
    from moss_soundeffect_v2.diffsynth.pipelines.wan_audio import WanAudioPipeline

    t0 = time.time()
    eng = WanAudioPipeline.from_pretrained(a.model, device="cpu", torch_dtype=torch.float32)
    eng.text_encoder.float()
    eng.dit.float()
    eng.vae.float()
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)

    # the text encoder: its ids and output, and the last_hidden_state beside hidden_states[-1]
    te = eng.text_encoder
    orig_te_forward = te.forward
    captured = {}

    def te_forward(ids, mask=None):
        out = orig_te_forward(ids, mask)
        with torch.no_grad():
            full = te.model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        n = int(mask[0].sum().item()) if mask is not None else ids.shape[1]
        key = "pos" if "pos" not in captured else "neg"
        captured[key] = (ids[0, :n].clone(), out[0, :n].clone(), full.hidden_states[-1][0, :n].clone(), n)
        return out

    te.forward = te_forward

    # the DiT's internals on the first call (step 0, positive)
    dit = eng.dit
    first = {"on": True}
    hooks = []

    def hook(name):
        def f(_m, _i, o):
            if first["on"]:
                save(name, o[0])
        return f

    hooks.append(dit.blocks[0].register_forward_hook(hook("blk0.npy")))
    hooks.append(dit.blocks[-1].register_forward_hook(hook("blk_last.npy")))
    hooks.append(dit.head.register_forward_hook(hook("head0.npy")))
    def first_only(name, f=lambda o: o[0]):
        def h(_m, _i, o):
            if first["on"]:
                save(name, f(o))
        return h

    hooks.append(dit.patch_embedding.register_forward_hook(first_only("x0.npy", lambda o: o[0].transpose(0, 1))))
    hooks.append(dit.text_embedding.register_forward_hook(first_only("ctx.npy")))
    hooks.append(dit.time_embedding.register_forward_hook(first_only("temb0.npy")))
    hooks.append(dit.time_projection.register_forward_hook(first_only("tmod0.npy", lambda o: o[0].reshape(6, -1))))

    # every model call: its latents in and velocity out (positive first, then negative, a step)
    calls = []
    orig_fn = wa.model_fn_wan_video
    fn = getattr(orig_fn, "_torchdynamo_orig_callable", orig_fn)

    def model_fn(**kw):
        out = fn(**kw)
        calls.append((kw["latents"][0].clone(), out[0].clone()))
        first["on"] = False
        return out

    eng.model_fn = model_fn

    # the scheduler's last update: the latents the VAE decodes
    last_lat = {}
    orig_step = eng.scheduler.step

    def step(*args, **kw):
        r = orig_step(*args, **kw)
        last_lat["x"] = r[0].clone()
        return r

    eng.scheduler.step = step

    seconds = round(float(a.seconds), 1)
    prompt = f"{a.prompt.strip()} duration: {seconds:.1f}s"
    t0 = time.time()
    with torch.no_grad():
        audio = eng(prompt=prompt, negative_prompt="", seed=a.seed, cfg_scale=a.cfg, sigma_shift=a.shift,
                    num_inference_steps=a.steps, num_samples=48000 * 30, num_channels=1, progress_bar_cmd=lambda x: x)
    print(f"pipeline in {time.time() - t0:.1f} s ({len(calls)} model calls)", flush=True)

    ids, out, last, n = captured["pos"]
    save("ids.npy", ids.to(torch.int64).numpy())
    save("te.npy", out)
    save("te_last.npy", last)
    neg = captured.get("neg")
    neg_n = neg[3] if neg else None

    sch = eng.scheduler
    steps = len(sch.timesteps)
    per = 2 if a.cfg != 1.0 else 1
    dump_at = set(range(min(a.step_dumps, steps))) | {steps - 1}
    for i in range(steps):
        if i not in dump_at:
            continue
        x, vp = calls[i * per]
        save(f"step_{i}_x.npy", x)
        save(f"step_{i}_vp.npy", vp)
        if per == 2:
            save(f"step_{i}_vn.npy", calls[i * per + 1][1])

    # the starting noise is step 0's input (no input audio: latents = noise)
    save("noise.npy", calls[0][0])
    tok = eng.prompter.tokenizer
    req = {"prompt": a.prompt, "text": tok._clean(prompt), "seconds": seconds, "steps": a.steps, "cfg": a.cfg, "shift": a.shift, "seed": a.seed,
           "ids": ids.tolist(), "neg_tokens": neg_n, "sigmas": sch.sigmas.tolist(), "timesteps": sch.timesteps.tolist(),
           "te_last_max_diff": float((out - last).abs().max()), "torch": torch.__version__}
    with torch.no_grad():
        lat = last_lat["x"]
        save("latents.npy", lat)
        full = eng.vae.decode(lat.unsqueeze(0))[0, 0]
        save("audio_full.npy", full)
        samples = int(48000 * seconds)
        save("audio.npy", audio[0, 0, :samples])
        req["audio_vs_full_max_diff"] = float((audio[0, 0, :samples] - full[:samples]).abs().max())
        import wave
        pcm = (np.clip(audio[0, 0, :samples].numpy(), -1, 1) * 32767).round().astype("<i2")
        with wave.open(os.path.join(OUT, "audio.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(pcm.tobytes())
    with open(os.path.join(OUT, "request.json"), "w") as f:
        json.dump(req, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
