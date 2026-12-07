"""dots.tts in its own package (dots_tts, github.com/studio-dots-ai/dots.tts), on the CPU in float32 - the reference for
nextsycl's audio engine (audio/dotstts): the stages' tensors of one clone, dumped as .npy for `nextsycl audio check`.

    python ref.py MODEL_DIR clone --text "..." --prompt p.wav --prompt-text "..." --out DIR [--seed 42] [--steps 10]
    python ref.py MODEL_DIR tokens --text "..." [--prompt-text "..."]

PYTHONPATH holds the package's src/ (a checkout of github.com/studio-dots-ai/dots.tts, its `_check_torch_install()` call
in src/dots_tts/__init__.py commented out: the venv pairs torch 2.14 with torchaudio 2.11, which it refuses; no other
change) and shims/ (stand-ins for lingua and WeTextProcessing, which the run never calls: no language detection, no
text normalization); loguru, torchdiffeq and langcodes beside them. The runtime is built with optimize=False (the eager DiT, no KV cache, no
torch.compile) and precision float32, then given 8 threads (it sets 1 on the CPU).

Dumps (DIR): request.json; schedule.npy (the generation schedule's token ids); prompt48k.npy (the recording after
librosa's trim and the 48 kHz resample, before the patch padding); spk16k.npy (the CAM++ input) fbank.npy [T, 80];
xvec.npy [512]; gcond.npy [1024]; lat_dist.npy [256, T] (the AudioVAE encoder's mean / log std); lat_noise.npy [T, 128]
(the draw that samples the prompt latents); prompt_lat.npy [T', 128] (sampled, the last patch dropped, not normalized);
pe_prompt.npy [P, 1536] (the patch encoder over the prompt latents); llm_prefill.npy [L, 1536] (the LLM's normed last
hidden rows over the prefill); fm0.npy [n, 1024] / fmcfg0.npy (the flow sequence after the prefill, and its unguided
twin); dit_in.npy / dit_v.npy (the first flow evaluation's input [2, n + 4, 1024] and output [2, 4, 128]);
noise.npy [N, 4, 128] (every patch's starting noise, in order); patches.npy [N, 4, 128] (each patch the flow made,
normalized; the first regenerates the prompt's last and is dropped); llm_rows.npy [N, 1536] (the LLM's last row after
each patch); eos.npy [N] (the stop probability checked before each patch); gen.npy [M, 128] (the kept latents,
denormalized); speech.npy (the vocoder's decode of gen, 48 kHz); recon.npy (the vocoder's decode of the prompt's mean
latents).
"""
import argparse
import json
import os

import numpy as np
import torch


def save(d, name, t):
    np.save(os.path.join(d, name), t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("mode", choices=["clone", "tokens"])
    ap.add_argument("--text", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-text", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=1.2)
    ap.add_argument("--max", type=int, default=500)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    from dots_tts.runtime import DotsTtsRuntime

    rt = DotsTtsRuntime.from_pretrained(a.model, precision="float32", optimize=False, max_generate_length=a.max)
    torch.set_num_threads(a.threads)
    model = rt.model

    if a.mode == "tokens":
        inp = rt._prepare_inputs(text=a.text, prompt_audio_path=None, prompt_text=a.prompt_text or None, template_name=None)
        print(json.dumps({"schedule": [int(t) for t in inp["generation_schedule"][0].tolist() if t != model.core.audio_gen_span_id]}))
        return

    d = a.out
    os.makedirs(d, exist_ok=True)
    json.dump({"text": a.text, "prompt": a.prompt, "prompt_text": a.prompt_text, "seed": a.seed, "steps": a.steps, "cfg": a.cfg},
              open(os.path.join(d, "request.json"), "w"), indent=1)

    # --- hooks -------------------------------------------------------------------------------------------------------
    import dots_tts.modules.speaker.encoder as spk_mod
    import dots_tts.models.dots_tts.core as core_mod
    import dots_tts.modules.backbone.dit_inference as dit_mod

    rec = {"noise": [], "patches": [], "llm_rows": [], "eos": [], "dit_in": None, "dit_v": None}

    orig_load = rt._load_prompt_audio

    def load(path):
        x = orig_load(path)
        save(d, "prompt48k.npy", x[0])
        return x
    rt._load_prompt_audio = load

    orig_fb = spk_mod.extract_speaker_fbank

    def fb(w, *, sample_rate):
        save(d, "spk16k.npy", w)
        f = orig_fb(w, sample_rate=sample_rate)
        save(d, "fbank.npy", f)
        return f
    spk_mod.extract_speaker_fbank = fb

    orig_x = model.xvector_extractor.forward

    def xvec(*args, **kw):
        y = orig_x(*args, **kw)
        save(d, "xvec.npy", y[0])
        return y
    model.xvector_extractor.forward = xvec

    orig_xp = model.core.xvec_proj.forward

    def xproj(x):
        y = orig_xp(x)
        save(d, "gcond.npy", y[0])
        return y
    model.core.xvec_proj.forward = xproj

    vi = model._get_vocoder_inference()
    orig_ext = vi.extract_latents

    def ext(x, **kw):
        y = orig_ext(x, **kw)
        save(d, "lat_dist.npy", y[0])
        return y
    vi.extract_latents = ext

    orig_sfl = core_mod.IOHelper.sample_from_latent

    def sfl(latent):
        mean, log_std = latent.chunk(2, 1)
        n = torch.randn_like(mean)
        save(d, "lat_noise.npy", n[0].transpose(0, 1))
        z = (mean + n * torch.exp(log_std)).transpose(1, 2)
        save(d, "prompt_lat.npy", z[0, :-model.config.patch_size])
        return z
    core_mod.IOHelper.sample_from_latent = staticmethod(sfl)

    pei = model._get_patch_encoder_inference()
    orig_pe = pei.prefill_with_state

    def pe(x, state, **kw):
        y, s = orig_pe(x, state, **kw)
        save(d, "pe_prompt.npy", y[0])
        return y, s
    pei.prefill_with_state = pe

    li = model._get_llm_inference()
    orig_step = li.step
    first = {"prefill": True}

    def step(state, **kw):
        out = orig_step(state, **kw)
        if first["prefill"]:
            save(d, "llm_prefill.npy", out[1][0])
            first["prefill"] = False
        elif kw.get("inputs_embeds") is not None:
            rec["llm_rows"].append(out[1][0, -1].clone())
        return out
    li.step = step

    orig_prefill = model._prefill

    def prefill(*args, **kw):
        r = orig_prefill(*args, **kw)
        st = kw["state"]
        save(d, "fm0.npy", st.fm_sequence[0, :st.fm_seq_len])
        save(d, "fmcfg0.npy", st.fm_cfg_sequence[0, :st.fm_seq_len])
        return r
    model._prefill = prefill

    orig_randn = torch.randn

    def randn(*args, **kw):
        y = orig_randn(*args, **kw)
        if tuple(y.shape) == (1, model.config.patch_size, model.config.latent_dim):
            rec["noise"].append(y[0].clone())
        return y
    dit_mod.torch.randn = randn

    orig_vel = dit_mod.EagerDiTRunner._flow_matching_velocity

    def vel(self, t, z, **kw):
        out = orig_vel(self, t, z, **kw)
        if rec["dit_v"] is None:
            seq, cfg = kw["input_sequence"], kw["cfg_sequence"]
            zp = self.coordinate_proj(z)
            x = torch.cat([self._splat_noise(zp, seq), self._splat_noise(zp, cfg)], dim=0)
            rec["dit_in"] = x.clone()
            # the guided and unguided velocities: recompute both branches without the guidance mix
            latent_start = seq.size(1) - self.latent_patch_size
            g = kw["g_cond"].to(dtype=x.dtype)
            pred = self.dit(x=x, timesteps=t.reshape(1).expand(2), attn_mask=kw["attn_mask"], pos_ids=kw["pos_ids"],
                            g_cond=torch.cat([g, torch.zeros_like(g)], dim=0))[:, latent_start:]
            rec["dit_v"] = pred.clone()
        return out
    dit_mod.EagerDiTRunner._flow_matching_velocity = vel

    orig_eos = model._should_stop_after_current_audio

    def eos(state, *, eos_threshold):
        if state.llm_hiddens is not None:
            p = model.core.eos_proj(state.llm_hiddens).softmax(dim=-1)[:, -1, 1]
            rec["eos"].append(float(p))
        return orig_eos(state, eos_threshold=eos_threshold)
    model._should_stop_after_current_audio = eos

    orig_dec = model._decode_next_audio

    def dec(state, **kw):
        y = orig_dec(state, **kw)
        rec["patches"].append(y[0].clone())
        return y
    model._decode_next_audio = dec

    # --- the run -------------------------------------------------------------------------------------------------------
    inp = rt._prepare_inputs(text=a.text, prompt_audio_path=a.prompt, prompt_text=a.prompt_text, template_name=None)
    save(d, "schedule.npy", inp["generation_schedule"][0].numpy().astype(np.int64))
    torch.manual_seed(a.seed)
    lats = list(model._generate_latents_stream(inp, precision="float32", ode_method="euler", num_steps=a.steps, guidance_scale=a.cfg))
    gen = torch.cat(lats, dim=1)[0]
    save(d, "gen.npy", gen)
    save(d, "noise.npy", torch.stack(rec["noise"]))
    save(d, "patches.npy", torch.stack(rec["patches"]))
    save(d, "llm_rows.npy", torch.stack(rec["llm_rows"]))
    save(d, "eos.npy", np.asarray(rec["eos"], dtype=np.float32))
    save(d, "dit_in.npy", rec["dit_in"])
    save(d, "dit_v.npy", rec["dit_v"])
    with torch.no_grad():
        speech = vi.decode_latents(gen[None])
        save(d, "speech.npy", speech[0, 0])
        dist = np.load(os.path.join(d, "lat_dist.npy"))
        mean = torch.from_numpy(dist[:model.config.latent_dim]).T[None]
        save(d, "recon.npy", vi.decode_latents(mean)[0, 0])
    import soundfile as sf
    sf.write(os.path.join(d, "speech.wav"), speech[0, 0].numpy(), rt.sample_rate)
    print(f"patches {len(rec['patches'])} kept {gen.shape[0] // model.config.patch_size} seconds {speech.shape[-1] / rt.sample_rate:.2f}")


if __name__ == "__main__":
    main()
