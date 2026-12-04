"""FireRedTTS3-Base in its own package (fireredtts3), on the CPU in float32 - the reference for nextsycl's audio engine
(audio/fireredtts3): the stages' tensors of one clone, dumped as .npy for `nextsycl audio check`.

    python ref.py MODEL_DIR REPO_DIR clone --text "..." --prompt p.wav --prompt-text "..." [--lang English] --out DIR
    python ref.py MODEL_DIR REPO_DIR tokens --text "..." [--prompt-text "..."] [--lang English]

REPO_DIR is a checkout of github.com/FireRedTeam/FireRedTTS3 with `flash_attention_2` replaced by `eager` and
torch.device('cuda') by torch.device('cpu') (the CPU run; no code change otherwise).

Dumps (DIR): request.json; tokens.npy (the prompt's text ids); prompt24k.npy / prompt16k.npy (the recording as RedAE and
CAM++ take it); fbank.npy [T, 80]; spk.npy [512]; enc_hidden.npy / enc_down.npy (RedAE's encoder after its Qwen3 and after
the downsample), latents.npy [T, 64] (the recording's); patch_prompt.npy [P, 2048]; bb0.npy (the backbone's rows at the
first step); noise.npy [N, 4, 64] (every draw of the flow head, in order); feats.npy [N, 4, 64] (the patches made);
stop.npy (the stop head's logit before each patch, and the last); bb.npy [N, 2048] (the backbone's last row at each step);
dit_x.npy / dit_t.npy / dit_v.npy (the first flow evaluation: input [2, 12, 1600], time, output [2, 12, 64]); gen.npy
[N*4, 64]; speech.npy (RedAE.decode of gen, 24 kHz; the recording's own samples cut), recon.npy (RedAE.decode of the
recording's latents).
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch


def save(d, name, t):
    np.save(os.path.join(d, name), t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("repo")
    ap.add_argument("mode", choices=["clone", "tokens"])
    ap.add_argument("--text", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-text", default="")
    ap.add_argument("--lang", default="English")
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=400)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    import torchaudio
    from fireredtts3.utils.text_tokenizer import load_text_tokenizer

    tok = load_text_tokenizer(os.path.join(a.model, "text_tokenizer"))
    full = f"<|{a.lang}|><|sot|>{a.prompt_text}{a.text}<|eot|>"
    ids = tok(full, truncation=False, padding=False, add_special_tokens=False)["input_ids"]
    if a.mode == "tokens":
        print(json.dumps(ids))
        return
    from fireredtts3.llm.fireredtts3_base import FireRedTTS3Base

    os.makedirs(a.out, exist_ok=True)
    json.dump({"language": a.lang, "prompt_text": a.prompt_text, "text": a.text, "steps": a.steps, "cfg": a.cfg, "seed": a.seed},
              open(os.path.join(a.out, "request.json"), "w"), ensure_ascii=False)
    m = FireRedTTS3Base(a.model)
    core, redae = m.tts_core, m.redae
    save(a.out, "tokens.npy", np.array(ids, dtype=np.int64))
    wav, sr = sf.read(a.prompt, dtype="float32", always_2d=True)
    audio = torch.from_numpy(wav.T.copy())[:1]
    audio = torchaudio.functional.resample(audio, sr, redae.sample_rate)
    audio = redae.pad_to_multiple_of(audio, redae.downsample_rate * core.patch_size)
    save(a.out, "prompt24k.npy", audio[0])
    with torch.no_grad():
        # RedAE's encoder, by stages
        enc = redae.encoder
        xs = audio.unfold(1, enc.audio_patch_size, enc.audio_patch_size)
        xs = enc.in_proj(xs)
        h = enc.qwen3(inputs_embeds=xs, attention_mask=None).last_hidden_state
        save(a.out, "enc_hidden.npy", h[0])
        d = enc.downsample(h)
        save(a.out, "enc_down.npy", d[0])
        lat = redae.encode(audio, redae.sample_rate).to(torch.float32)
        save(a.out, "latents.npy", lat[0])
        a16 = torchaudio.functional.resample(audio, redae.sample_rate, 16000)
        save(a.out, "prompt16k.npy", a16[0])
        from fireredtts3.campp.campp import extract_kaldi_mel

        save(a.out, "fbank.npy", extract_kaldi_mel(audio, redae.sample_rate))
        spk = m.spk_extractor.forward(audio, redae.sample_rate)
        save(a.out, "spk.npy", spk[0])
        recon, _ = redae.decode(lat)
        save(a.out, "recon.npy", recon[0])

        # the generator, as FireRedTTS3BaseCore.generate with every intermediate kept
        gen = torch.Generator().manual_seed(a.seed)
        real_randn = torch.randn
        noise = []

        def randn(*size, **kw):
            if tuple(size) == (1, core.patch_size, core.redae_dim):
                x = real_randn(*size, generator=gen)
                noise.append(x[0].clone())
                return x
            return real_randn(*size, **kw)

        torch.randn = randn
        text_tokens = torch.tensor([ids], dtype=torch.long)
        n_timesteps, cfg = a.steps, a.cfg
        input_embeds = core.backbone_llm.embed_tokens(text_tokens)
        patch_prompt = core.patch_encoder(lat)
        save(a.out, "patch_prompt.npy", patch_prompt[0])
        input_embeds = torch.cat([core.spk_proj_llm(spk).unsqueeze(1), input_embeds, patch_prompt], dim=1)
        t_span = torch.linspace(0, 1, n_timesteps + 1)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        latents_gen = torch.nn.functional.pad(lat, (0, 0, core.history_length, 0))
        dit_spk = core.spk_proj_dit(spk)
        backbone_cond = input_embeds.new_zeros(1, core.history_patches, input_embeds.shape[-1])
        cache = None
        stops, bbs, feats = [], [], []
        first = {}
        orig_dit = core.dit.forward

        def dit_fwd(x, t):
            v = orig_dit(x=x, t=t)
            if not first:
                first.update(x=x.clone(), t=t.clone(), v=v.clone())
            return v

        core.dit.forward = dit_fwd
        for step in range(a.max_steps):
            o = core.backbone_llm.forward(inputs_embeds=input_embeds, use_cache=True, past_key_values=cache)
            bb, cache = o.last_hidden_state, o.past_key_values
            if step == 0:
                save(a.out, "bb0.npy", bb[0])
            logit = core.stop_head(bb[:, -1]).squeeze(-1)
            stops.append(float(logit))
            if torch.sigmoid(logit).item() >= 0.5 and step >= 6:
                break
            one = bb[:, -patch_prompt.shape[1]:] if step == 0 else bb[:, -1:]
            bbs.append(bb[0, -1].clone())
            backbone_cond = torch.cat([backbone_cond, one], dim=1)
            x1 = core._flow_one_step(hist_latents=latents_gen[:, -core.history_length:],
                                     backbone_cond=core.dit_head(backbone_cond[:, -(core.history_patches + 1):]),
                                     spk_cond=dit_spk, t_span=t_span, inference_cfg=cfg)
            feats.append(x1[0].clone())
            input_embeds = core.patch_encoder(x1)
            latents_gen = torch.cat([latents_gen, x1], dim=1)
            print("step", step, flush=True)
        torch.randn = real_randn
        g = latents_gen[:, core.history_length:]
        save(a.out, "noise.npy", torch.stack(noise))
        save(a.out, "feats.npy", torch.stack(feats))
        save(a.out, "stop.npy", np.array(stops, dtype=np.float32))
        save(a.out, "bb.npy", torch.stack(bbs))
        save(a.out, "dit_x.npy", first["x"])
        save(a.out, "dit_t.npy", first["t"])
        save(a.out, "dit_v.npy", first["v"])
        save(a.out, "gen.npy", g[0])
        speech, sr = redae.decode(g)
        speech = speech[:, audio.shape[1]:]
        save(a.out, "speech.npy", speech[0])
        sf.write(os.path.join(a.out, "speech.wav"), speech[0].numpy(), sr)


if __name__ == "__main__":
    main()
