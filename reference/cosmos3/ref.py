"""reference/cosmos3/ref.py: NVIDIA Cosmos3-Nano (nvidia/Cosmos3-Nano @ 2cb71cf6) through its own Diffusers pipeline
(diffusers 0a0bdb3, transformers 5.27.1) on the CPU, dumping every stage the cosmos3 engine is checked against
(`nextsycl video job check` with the cosmos3 engine, docs/ports/cosmos3-nano.md).

    python -I ref.py run --repo REPO --out DIR [--prompt TEXT] [--negative TEXT] [--frames 9] [--height 256]
                         [--width 256] [--fps 24] [--steps 2] [--cfg 6] [--seed 7] [--sound] [--weights bf16|int8]
                         [--layers N]
    python -I ref.py vae --repo REPO --latents FILE.npy --out DIR        (the video VAE alone on given latents)
    python -I ref.py snd --repo REPO --latents FILE.npy --out DIR        (the sound decoder alone)

REPO is the Hugging Face repository's files (transformer/, vae/, sound_tokenizer/, text_tokenizer/, scheduler/).
`run` drives Cosmos3OmniPipeline.__call__ itself - its prompt templates, packing, mRoPE positions, CFG, the
UniPC scheduler (karras sigmas between 200 and 0.147, flow sigmas), the VAE and sound decodes - with the transformer's
36 MoT decoder layers read from the shards one at a time as each runs (each forward reads the 30 GB once: the CPU
box has no room to hold them), in bfloat16 as the pipeline loads it (torch_dtype=torch.bfloat16).
--weights int8 rounds every matrix of the decoder layers and the token embedding the way the engine stores them
(int8 per output row over a float32 scale max|w| / 127, rounded half to even, dequantized to bfloat16), so a
difference from the engine is the engine's arithmetic; und8 rounds only the understanding pathway's (and the
embedding: the engine's default, its generation pathway exact from the shards); bf16 runs the checkpoint as it is.
--compute f32 runs the transformer in float32 (the weights' values unchanged: a yardstick for both bfloat16 runs).
--layers N stops the stack after N layers (a quick check of the first layers; the outputs are then meaningless).

Dumps (npy, float32 unless named):
  cond_pixels.npy  [3, F, H, W] the VAE encoder's input (image / video conditioning: the pipeline's preprocessing),
  cond_latents.npy [48, T, h, w] its normalized output (_encode_video)
  ids.json         the cond / uncond token ids (the chat template, the duration and resolution templates, then
                   <|im_end|> <|vision_start|>)
  pos_cond.npy     [3, L] the cond sequence's mRoPE positions (text, vision, sound), pos_uncond.npy the same
  noise.npy        [48, T, h, w] the initial vision latents; noise_sound.npy [64, S] the sound's
  call<i>_v.npy    the i-th transformer call's vision velocity [48, T, h, w] (i even: cond, odd: uncond), call<i>_s.npy
                   its sound velocity [64, S]; call0_l0_und.npy / call0_l0_gen.npy layer 0's outputs (the first call)
  step<i>.npy      the vision latents after scheduler step i, step<i>_s.npy the sound latents
  sigmas.npy, timesteps.npy   the scheduler's
  video.npy        [F, H, W, 3] in [0, 1] (output_type np); audio.npy [2, N] the waveform
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

torch.set_grad_enabled(False)


def lazy_shards(d):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(d, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(d, f), framework="pt")
        return handles[f].get_tensor(name)

    return idx, get


def int8_round(w):
    """the engine's storage: int8 per output row, scale max|w| / 127 in float32, round half to even, back to bfloat16"""
    w32 = w.float()
    s = w32.abs().amax(dim=1, keepdim=True) / 127.0
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(w32 / s).clamp(-127, 127)
    return (q * s).to(torch.bfloat16)


def build_transformer(repo, weights, max_layers, dumps, compute="bf16"):
    from diffusers import Cosmos3OmniTransformer
    from diffusers.models.transformers.transformer_cosmos3 import Cosmos3VLTextMoTDecoderLayer
    tdir = os.path.join(repo, "transformer")
    cfg = json.load(open(os.path.join(tdir, "config.json")))
    n_layers = cfg["num_hidden_layers"]
    tf = Cosmos3OmniTransformer.from_config({**cfg, "num_hidden_layers": 0})
    idx, get = lazy_shards(tdir)
    top = {k: get(k) for k in idx if not k.startswith("layers.")}
    if weights in ("int8", "und8"):
        top["embed_tokens.weight"] = int8_round(top["embed_tokens.weight"])
    missing, unexpected = tf.load_state_dict(top, strict=False)
    if missing:
        sys.exit(f"top-level weights missing: {missing}")
    dt = torch.float32 if compute == "f32" else torch.bfloat16
    tf.to(dt)
    tf.time_embedder.to(torch.float32)  # _keep_in_fp32_modules
    tf.eval()
    layer = Cosmos3VLTextMoTDecoderLayer(hidden_size=cfg["hidden_size"], head_dim=cfg["head_dim"], num_attention_heads=cfg["num_attention_heads"],
                                         num_key_value_heads=cfg["num_key_value_heads"], intermediate_size=cfg["intermediate_size"],
                                         attention_bias=cfg["attention_bias"], rms_norm_eps=cfg["rms_norm_eps"], hidden_act=cfg["hidden_act"],
                                         qk_norm_for_text=cfg.get("qk_norm_for_text", True)).to(dt).eval()
    names = {i: [k for k in idx if k.startswith(f"layers.{i}.")] for i in range(n_layers)}
    state = {"call": 0}

    def run_stack(und, gen, rot):
        call = state["call"]
        t0 = time.time()
        upto = n_layers if max_layers is None else min(max_layers, n_layers)
        for i in range(upto):
            sd = {}
            for k in names[i]:
                t = get(k)
                is_gen = any(g in k for g in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "mlp_moe_gen"))
                if t.ndim == 2 and (weights == "int8" or (weights == "und8" and not is_gen)):
                    t = int8_round(t)
                sd[k[len(f"layers.{i}."):]] = t.to(dt)
            layer.load_state_dict(sd, strict=True)
            und, gen = layer(und, gen, rot)
            if call == 0 and i == 0:
                np.save(os.path.join(dumps, "call0_l0_und.npy"), und.float().numpy())
                np.save(os.path.join(dumps, "call0_l0_gen.npy"), gen.float().numpy())
        print(f"  call {call}: {upto} layers in {time.time() - t0:.0f} s (und {tuple(und.shape)}, gen {tuple(gen.shape)})", flush=True)
        return tf.norm(und), tf.norm_moe_gen(gen)

    tf._run_decoder_stack = run_stack
    inner = tf.forward

    def fwd(*a, **kw):
        out = inner(*a, **kw)
        call = state["call"]
        if call == 0:
            np.save(os.path.join(dumps, "pos_cond.npy"), kw["position_ids"].float().numpy())
        if call == 1:
            np.save(os.path.join(dumps, "pos_uncond.npy"), kw["position_ids"].float().numpy())
        pv, ps = out[0], out[1]
        np.save(os.path.join(dumps, f"call{call}_v.npy"), pv[0].float().numpy()[0])
        if ps is not None:
            np.save(os.path.join(dumps, f"call{call}_s.npy"), ps[0].float().numpy())
        state["call"] += 1
        return out

    tf.forward = fwd
    return tf


def load_vae(repo):
    from diffusers import AutoencoderKLWan
    return AutoencoderKLWan.from_pretrained(os.path.join(repo, "vae"), torch_dtype=torch.bfloat16).eval()


def load_snd(repo):
    from diffusers import Cosmos3AVAEAudioTokenizer
    return Cosmos3AVAEAudioTokenizer.from_pretrained(os.path.join(repo, "sound_tokenizer"), torch_dtype=torch.bfloat16).eval()


def cmd_run(a):
    from diffusers import Cosmos3OmniPipeline, UniPCMultistepScheduler
    from transformers import AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    tf = build_transformer(a.repo, a.weights, a.layers, a.out, a.compute)
    tok = AutoTokenizer.from_pretrained(os.path.join(a.repo, "text_tokenizer"))
    sched = UniPCMultistepScheduler.from_pretrained(os.path.join(a.repo, "scheduler"))
    pipe = Cosmos3OmniPipeline(transformer=tf, text_tokenizer=tok, vae=load_vae(a.repo), scheduler=sched,
                               sound_tokenizer=load_snd(a.repo) if a.sound else None, safety_checker=None, enable_safety_checker=False)
    # the token ids and the initial noise, as the pipeline makes them
    inner_tok = pipe.tokenize_prompt

    def tok_dump(*x, **kw):
        c, u = inner_tok(*x, **kw)
        json.dump({"cond": list(map(int, c)), "uncond": list(map(int, u))}, open(os.path.join(a.out, "ids.json"), "w"))
        return c, u

    pipe.tokenize_prompt = tok_dump
    inner_lat = pipe.prepare_latents

    def lat_dump(*x, **kw):
        r = inner_lat(*x, **kw)
        np.save(os.path.join(a.out, "noise.npy"), r[0].float().numpy()[0])
        if r[1] is not None:
            np.save(os.path.join(a.out, "noise_sound.npy"), r[1].float().numpy())
        return r

    pipe.prepare_latents = lat_dump
    # the VAE encoder's input and output (image / video conditioning)
    inner_enc = pipe._encode_video

    def enc_dump(x):
        z = inner_enc(x)
        if a.image or a.video:
            np.save(os.path.join(a.out, "cond_pixels.npy"), x.float().numpy()[0])
            np.save(os.path.join(a.out, "cond_latents.npy"), z.float().numpy()[0])
        return z

    pipe._encode_video = enc_dump
    image = video = None
    if a.image:
        from PIL import Image
        image = Image.open(a.image).convert("RGB")
    if a.video:
        import imageio.v3 as iio
        from PIL import Image
        video = [Image.fromarray(f) for f in iio.imread(a.video, plugin="pyav")]

    # the sound's steps, by the latent's shape (the pipeline's deep copy of the scheduler steps it: [1, 64, S])
    inner_step = UniPCMultistepScheduler.step
    sound_steps = {"n": 0}

    def step_dump(self, model_output, timestep, sample, return_dict=True):
        r = inner_step(self, model_output, timestep, sample, return_dict=return_dict)
        if sample.ndim == 3:
            np.save(os.path.join(a.out, f"step{sound_steps['n']}_s.npy"), r[0].float().numpy()[0])
            sound_steps["n"] += 1
        return r

    UniPCMultistepScheduler.step = step_dump

    def on_step(p, i, t, kw):
        np.save(os.path.join(a.out, f"step{i}.npy"), kw["latents"].float().numpy()[0])
        if i == 0:
            np.save(os.path.join(a.out, "sigmas.npy"), p.scheduler.sigmas.float().numpy())
            np.save(os.path.join(a.out, "timesteps.npy"), p.scheduler.timesteps.float().numpy())
        return {}

    t0 = time.time()
    extra = {"condition_frame_indexes_vision": tuple(int(x) for x in a.cond_frames.split(","))} if a.video else {}
    out = pipe(prompt=a.prompt, negative_prompt=a.negative, image=image, video=video, **extra, num_frames=a.frames, height=a.height, width=a.width, fps=a.fps,
               num_inference_steps=a.steps, guidance_scale=a.cfg, enable_sound=a.sound, generator=torch.Generator().manual_seed(a.seed),
               output_type="np", callback_on_step_end=on_step,
               callback_on_step_end_tensor_inputs=["latents"],
               enable_safety_check=False, mixed_precision_format="none")
    video, sound = out.video, out.sound
    np.save(os.path.join(a.out, "video.npy"), np.asarray(video, dtype=np.float32))
    if sound is not None:
        np.save(os.path.join(a.out, "audio.npy"), sound.float().numpy())
    print(f"run: {time.time() - t0:.0f} s, video {np.asarray(video).shape}, sound {None if sound is None else tuple(sound.shape)}")


def cmd_vae(a):
    os.makedirs(a.out, exist_ok=True)
    vae = load_vae(a.repo)
    z = torch.from_numpy(np.load(a.latents)).float()[None]  # [1, 48, T, h, w], normalized as the DiT makes them
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    z_raw = (z.to(torch.bfloat16) / (1.0 / std).to(torch.bfloat16) + mean.to(torch.bfloat16))  # as the pipeline (bfloat16)
    t0 = time.time()
    x = vae.decode(z_raw).sample.float()  # [1, 3, F, H, W] in [-1, 1]
    print(f"vae: {time.time() - t0:.0f} s -> {tuple(x.shape)}")
    np.save(os.path.join(a.out, "vae_video.npy"), ((x[0].permute(1, 2, 3, 0) + 1) / 2).clamp(0, 1).numpy())


def cmd_snd(a):
    os.makedirs(a.out, exist_ok=True)
    snd = load_snd(a.repo)
    z = torch.from_numpy(np.load(a.latents)).to(torch.bfloat16)
    t0 = time.time()
    w = snd.decode(z.unsqueeze(0)).squeeze(0).float()
    print(f"snd: {time.time() - t0:.0f} s -> {tuple(w.shape)}")
    np.save(os.path.join(a.out, "snd_audio.npy"), w.numpy())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repo", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--prompt", default="A red fox trots across a snowy meadow at sunrise, its breath steaming in the cold air.")
    r.add_argument("--negative", default="")
    r.add_argument("--frames", type=int, default=9)
    r.add_argument("--height", type=int, default=256)
    r.add_argument("--width", type=int, default=256)
    r.add_argument("--fps", type=float, default=24.0)
    r.add_argument("--steps", type=int, default=2)
    r.add_argument("--cfg", type=float, default=6.0)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--sound", action="store_true")
    r.add_argument("--weights", choices=["bf16", "int8", "und8"], default="bf16")
    r.add_argument("--layers", type=int, default=None)
    r.add_argument("--compute", choices=["bf16", "f32"], default="bf16")
    r.add_argument("--image", default=None, help="image to video: the picture (PNG/JPEG)")
    r.add_argument("--video", default=None, help="video to video: the clip (mp4)")
    r.add_argument("--cond-frames", default="0,1", help="video to video: the latent frames held")
    for name in ("vae", "snd"):
        s = sub.add_parser(name)
        s.add_argument("--repo", required=True)
        s.add_argument("--latents", required=True)
        s.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("REF_THREADS", os.cpu_count() or 8)))
    {"run": cmd_run, "vae": cmd_vae, "snd": cmd_snd}[a.cmd](a)


if __name__ == "__main__":
    main()
