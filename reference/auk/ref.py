"""AuK (Tencent-Hunyuan/AuK) in its own package, on the CPU in float32 - the reference for nextsycl's audio engine
(audio/auk): zero-shot TTS from a reference recording, the stages' tensors dumped as .npy for `nextsycl audio check`.

    python ref.py --auk AUK_SRC --models DIR --ref ref.wav --text "..." --gen-seconds 4 --out DIR [--steps 8] [--cfg 2]
                  [--sway -1] [--seed 0] [--ref-seconds 4]

    AUK_SRC  the repository checkout (its src/ on the path); reference/auk/shims stands in for x_transformers and
             torchdiffeq (the two pieces AuK takes from them, copied)
    DIR      auk_base.safetensors, vae.safetensors, config.yaml and qwen25-omni-3b/ (the Thinker's snapshot)

The instruction is the cookbook's: Say the following with the same voice: "TEXT". Dumps (DIR/out):
  request.json    what was run
  ref16k.npy      the recording at 16 kHz (librosa, as qwen_omni_utils loads it) and ref24k.npy at 24 kHz (torchaudio)
  input_ids.npy   the chat prompt's tokens [L]; mel.npy the Whisper features of the recording [128, frames]
  audio_feats.npy the audio tower's rows [N, 2048]; hs1 / hs18 / hs36.npy the Thinker's hidden states after layers 1,
                  18 and 36 (the last past the final norm); text_embeds.npy the fused rows [L, 2048]
  vae_mean.npy / vae_logstd.npy the VAE encoder's statistics [64, T]; vae_eps.npy the sampling noise used;
                  ref_latents.npy the normalised reference latents [T, 64]
  noise.npy       the sampler's starting noise [Tg, 64]
  v0_cond.npy v0_uncond.npy   the DiT at t = 0 on that noise (with the reference); vmid_*.npy at a middle step
  traj_mid.npy, gen_latents.npy  the trajectory at the middle step and its end [Tg, 64]
  dec_ref.npy     the decoder on the reference's latents (the VAE alone); wav_gen.npy / gen.wav the speech (24 kHz)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml


def save(d, name, x):
    if torch.is_tensor(x):
        x = x.detach().float().cpu().numpy() if x.is_floating_point() else x.detach().cpu().numpy()
    np.save(os.path.join(d, name + ".npy"), np.ascontiguousarray(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auk", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--text", default="Ladies and gentlemen, it is an honor to speak to such a distinguished audience.")
    ap.add_argument("--gen-seconds", type=float, default=4.0)
    ap.add_argument("--ref-seconds", type=float, default=0.0, help="cut the recording to this long (0: whole)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--sway", type=float, default=-1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--no-ref", action="store_true", help="instruct TTS (no recording): the description is --text")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(a.auk, "src"))
    sys.path.insert(0, os.path.join(here, "shims"))
    import librosa
    import torchaudio
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration, WhisperFeatureExtractor

    from auk.model import CFMEdit, Flux2Edit
    from auk.model.vae import load_vae_model
    from auk.model.vae.bigvgan_flow_vae import BigVGANFlowVAEConfig

    os.makedirs(a.out, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(a.models, "config.yaml")))["model"]
    vae_cfg = dict(cfg["vae"]["model_init_kwargs"])
    vae_cfg["latent_dim"] = cfg["vae"]["latent_dim"]
    qwen = os.path.join(a.models, "qwen25-omni-3b")
    latent_dim, hop, sr = cfg["vae"]["latent_dim"], cfg["vae"]["downsample_rate"], cfg["vae"]["target_sample_rate"]

    t0 = time.time()
    # the snapshot is the whole Omni model (its keys under "thinker."): the Thinker built from its config, those weights in
    from safetensors import safe_open
    from transformers import Qwen2_5OmniConfig

    tcfg = Qwen2_5OmniConfig.from_pretrained(qwen).thinker_config
    tcfg.vision_config = None if False else tcfg.vision_config
    thinker = Qwen2_5OmniThinkerForConditionalGeneration._from_config(tcfg, torch_dtype=torch.float32)
    thinker.visual = None
    tsd = {}
    for shard in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors"):
        with safe_open(os.path.join(qwen, shard), "pt") as f:
            for k in f.keys():
                if k.startswith("thinker.") and not k.startswith("thinker.visual"):
                    tsd[k[len("thinker."):]] = f.get_tensor(k).float()
    miss, unexp = thinker.load_state_dict(tsd, strict=False)
    print("thinker missing:", [k for k in miss if not k.startswith("visual")][:5], "unexpected:", unexp[:5])
    del tsd
    thinker.eval()
    # the processor without its video half (it needs torchvision): the chat template, the Whisper features, and the
    # audio placeholder repeated as the processor does (Qwen2_5OmniProcessor.__call__ / replace_multimodal_special_tokens)
    tok = AutoTokenizer.from_pretrained(qwen)
    fe = WhisperFeatureExtractor.from_pretrained(qwen)
    chat_template = json.load(open(os.path.join(qwen, "chat_template.json")))["chat_template"]

    class Proc:
        tokenizer = tok

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return [tok.apply_chat_template(m, chat_template=chat_template, tokenize=False, add_generation_prompt=add_generation_prompt)
                    for m in messages]

    proc = Proc()
    vae = load_vae_model("BigVGANFlowVAE", BigVGANFlowVAEConfig.from_dict(vae_cfg), os.path.join(a.models, "vae.safetensors"),
                         map_location="cpu").eval()
    arch = dict(cfg["arch"])
    arch["attn_backend"] = "torch"
    arch.pop("checkpoint_activations", None)
    arch.pop("checkpoint_every_n_layers", None)
    model = CFMEdit(transformer=Flux2Edit(**arch, latent_dim=latent_dim, checkpoint_activations=False), text_encoder=thinker,
                    text_processor=proc, num_channels=latent_dim, **cfg["schedule"])
    sd = load_file(os.path.join(a.models, "auk_base.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing (not text_encoder):", [k for k in missing if not k.startswith("text_encoder.")][:5], "unexpected:", unexpected[:5])
    model.eval()
    print("loaded in %.0f s" % (time.time() - t0), flush=True)

    instr = f'Say the following with the same voice: "{a.text}"'
    content = [{"type": "text", "text": instr}]
    wav16 = wav24 = None
    if a.no_ref:
        content[0]["text"] = a.text + "|<no_prompt_audio>|"
    else:
        wav16, _ = librosa.load(a.ref, sr=16000, mono=True)
        if a.ref_seconds > 0:
            wav16 = wav16[: int(a.ref_seconds * 16000)]
        raw, rsr = librosa.load(a.ref, sr=None, mono=True)
        if a.ref_seconds > 0:
            raw = raw[: int(a.ref_seconds * rsr)]
        t = torch.from_numpy(raw).unsqueeze(0)
        ref_rms = float(torch.sqrt(torch.mean(torch.square(t))))
        wav24 = torchaudio.transforms.Resample(rsr, sr)(t)
        content.append({"type": "audio", "audio": "x.wav"})
        save(a.out, "ref16k", wav16.astype(np.float32))
        save(a.out, "ref24k", wav24[0])
    messages = [[{"role": "user", "content": content}]]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print(repr(text))
    inputs = {}
    if wav16 is not None:
        fa = fe([wav16], sampling_rate=16000, padding="max_length", return_attention_mask=True, return_tensors="pt")
        inputs["input_features"] = fa["input_features"]
        inputs["feature_attention_mask"] = fa["attention_mask"]
        il = (fa["attention_mask"].sum(-1) - 1) // 2 + 1
        n_audio = int(((il - 2) // 2 + 1)[0])
        text = [t.replace("<|AUDIO|>", "<|AUDIO|>" * n_audio, 1) for t in text]
    ids = tok(text, padding=True, return_tensors="pt")
    inputs["input_ids"] = ids["input_ids"]
    inputs["attention_mask"] = ids["attention_mask"]
    save(a.out, "input_ids", inputs["input_ids"][0])
    if wav16 is not None:
        fm = inputs["feature_attention_mask"][0].bool()
        save(a.out, "mel", inputs["input_features"][0][:, fm])
        with torch.no_grad():
            af = thinker.get_audio_features(inputs["input_features"], inputs["feature_attention_mask"])
        save(a.out, "audio_feats", af)
    # the thinker's hidden states, caught as the fusion reads them
    seen = {}
    real = model.text_encoder.forward

    def fwd(*args, **kw):
        o = real(*args, **kw)
        seen["hs"] = [h[0].detach() for h in o.hidden_states]
        return o

    model.text_encoder.forward = fwd
    with torch.no_grad():
        emb, mask = model.encode_text(inputs, "cpu")
    for k in (1, 18, 36):
        save(a.out, f"hs{k}", seen["hs"][k])
    save(a.out, "text_embeds", emb[0])
    print("text encoded, rows", emb.shape, flush=True)

    # the VAE encoder on the 24 kHz recording, its sampling noise kept
    gen_len = max(1, int(math.ceil(a.gen_seconds * sr / hop)))
    if wav24 is not None:
        rl = wav24.shape[-1] // hop
        aud = wav24.unsqueeze(0)[..., : rl * hop]
        with torch.no_grad():
            stats = vae.audio_encoder(aud)
        mean, log_std = stats.chunk(2, 1)
        g = torch.Generator().manual_seed(a.seed + 1)
        eps = torch.randn(mean.shape, generator=g)
        lat = (mean + eps * torch.exp(log_std)).transpose(1, 2).float()
        ref_lat = (lat - vae.global_mean.float()) / torch.sqrt(vae.global_log_std.float())
        save(a.out, "vae_mean", mean[0])
        save(a.out, "vae_logstd", log_std[0])
        save(a.out, "vae_eps", eps[0])
        save(a.out, "ref_latents", ref_lat[0])
        with torch.no_grad():
            dec = vae.inference_from_latents(vae.denormalize(ref_lat).permute(0, 2, 1))
        save(a.out, "dec_ref", dec[0, 0])
        print("vae encoded/decoded the reference", ref_lat.shape, flush=True)
    else:
        ref_lat = torch.zeros(1, 0, latent_dim)
        rl = 0

    torch.manual_seed(a.seed)
    noise = torch.randn(gen_len, latent_dim)
    save(a.out, "noise", noise)
    ref_lens = torch.tensor([rl])
    ref_mask = (torch.arange(rl)[None, :] < ref_lens[:, None]) if rl else None
    tg = torch.linspace(0, 1, a.steps + 1)
    if a.sway is not None:
        tg = tg + a.sway * (torch.cos(torch.pi / 2 * tg) - 1 + tg)
    mid = a.steps // 2
    tr = model.transformer

    def dit(x, t, cfg_infer):
        with torch.no_grad():
            return tr(x=x[None], text=emb, time=t.reshape(1), mask=None, c_mask=mask, ref=ref_lat, ref_mask=ref_mask, cfg_infer=cfg_infer,
                      drop_audio_cond=False, drop_text=False, cache=False)

    t1 = time.time()
    out = dit(noise, tg[0], True)
    vc, vu = torch.chunk(out, 2, dim=0)
    save(a.out, "v0_cond", vc[0])
    save(a.out, "v0_uncond", vu[0])
    print("one DiT pair in %.1f s" % (time.time() - t1), flush=True)

    with torch.no_grad():
        generated, traj = model.sample(cond=ref_lat, text=inputs, duration=torch.tensor([rl + gen_len]), lens=ref_lens, steps=a.steps,
                                       cfg_strength=a.cfg, sway_sampling_coef=a.sway, seed=a.seed, no_ref_audio=False)
    # sample() made the same noise from the seed: its trajectory[0] is `noise`
    assert torch.allclose(traj[0][0], noise), "the noise differs"
    save(a.out, "traj_mid", traj[mid][0])
    out = dit(traj[mid][0], tg[mid], True)
    vc, vu = torch.chunk(out, 2, dim=0)
    save(a.out, "vmid_cond", vc[0])
    save(a.out, "vmid_uncond", vu[0])
    gen = generated[0, rl : rl + gen_len]
    save(a.out, "gen_latents", gen)
    with torch.no_grad():
        wav = vae.inference_from_latents(vae.denormalize(gen[None]).permute(0, 2, 1))[0, 0]
    save(a.out, "wav_gen", wav)
    if wav24 is not None:
        # AuK's own output step: none (the RMS is not restored in the released code)
        pass
    import soundfile as sf

    sf.write(os.path.join(a.out, "gen.wav"), wav.numpy(), sr)
    json.dump({"text": a.text, "instruction": instr, "gen_seconds": a.gen_seconds, "ref_seconds": a.ref_seconds, "steps": a.steps, "cfg": a.cfg,
               "sway": a.sway, "seed": a.seed, "mid": mid, "ref_latents": rl, "gen_latents": gen_len, "no_ref": a.no_ref,
               "t_grid": [float(x) for x in tg]}, open(os.path.join(a.out, "request.json"), "w"), indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
