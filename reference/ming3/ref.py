"""Ming-3.0-tts-0.5b reference dump: the model's own code (github.com/inclusionAI/Ming-3.0-tts) in float32 on the CPU.

    python ref.py --model DIR --code DIR --out DUMP [--text T] [--ref WAV --ref-text T] [--max-steps N] [--seed S]

Writes into DUMP (npy, float32 unless noted) what `nextsycl audio check DUMP --model ming3-tts` compares:

  request.json     text, fragment, ref_text, prompt, cfg, sigma, steps
  ids.npy          the input token ids (int64), spk.json: speaker rows' positions, latent_position
  wav16k.npy       the recording at 16 kHz (torchaudio Resample), wav44k.npy at 44.1 kHz (padded as the model pads it)
  fbank.npy        the speaker model's input (kaldi fbank, mean removed) [T, 80]
  spk_emb.npy      campplus.onnx's 192-d embedding
  enc_h.npy        the VAE encoder's output [T, 128] (mean, scale) before sampling; latent.npy the sampled latents [T, 64]
  embeds.npy       the prompt's input embeddings [L, 896] (speaker and latent rows spliced in)
  z0.npy           the language model's last hidden row after the prompt [896]
  z.npy            every step's last hidden row [N, 896]; noise.npy [N, 64] the DiT's starting noise; lat.npy [N, 64] the
                   latent each step made; stop.npy [N, 2] its stop head's probabilities
  agg.npy          the aggregator's embedding of each made latent [N, 896]
  wav.npy          the decoder's speech for the made latents [S] (44.1 kHz, before the silence trim)
  fragments.json   the text splitter's fragments (no normalizer), tok.json token cases
"""
import argparse, json, os, sys, math
import numpy as np
import torch
import torchaudio

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--text", default="The garden will remain open until sunset, provided the weather stays clear.")
p.add_argument("--ref")
p.add_argument("--ref-text")
p.add_argument("--max-steps", type=int, default=80)
p.add_argument("--seed", type=int, default=1895)
p.add_argument("--task", default="TTS")
p.add_argument("--instruction")
p.add_argument("--style")
p.add_argument("--ip")
p.add_argument("--lang")
p.add_argument("--short-mask", action="store_true", help="keep the loop's own 1-wide attention mask for the cached steps (transformers 4.57 then pads it with zeros: every step sees only the first key)")
args = p.parse_args()
sys.path.insert(0, args.code)
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
torch.set_grad_enabled(False)

import tts_tasks
from frontend.text_processing import prepare_text, split_text
from modeling_bailingmm import BailingMMNativeForConditionalGeneration
from spkemb_extractor import SpkembExtractor
from transformers import AutoTokenizer
import torchaudio.compliance.kaldi as kaldi

def save(name, x):
    x = x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    np.save(os.path.join(args.out, name + ".npy"), x)

model = BailingMMNativeForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True).eval().float()
tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model.tokenizer = tok
sr = model.config.audio_tokenizer_config.sample_rate
spk = SpkembExtractor(os.path.join(args.model, "campplus.onnx"))

# tokenizer cases
cases = ["Hello, world.", " Text input:\n", "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", "<audio>", "<audioPatch>", "<|vision_start|><|vision_pad|><|vision_end|>\n",
         "雨后的山谷很安静。", "诶，你今天有空吗？我们能不能聊聊这件事啊？", "[Laughter] That was funny [Sigh].", "Der schnelle braune Fuchs, 12 Uhr.", "Ça va très bien, merci !", "今日は天気がいいですね。",
         "Please generate speech based on the following description.\nTarget language: English.\n"]
json.dump([{"text": c, "ids": tok.encode(c, add_special_tokens=False)} for c in cases], open(os.path.join(args.out, "tok.json"), "w"), ensure_ascii=False)

# the text
req = tts_tasks.build_task_generation_kwargs(
    args.task, text=args.text, language_id=args.lang, instruction=args.instruction,
    controls=({k: v for k, v in (("style", args.style), ("ip", args.ip)) if v} or None),
    prompt_wav_path=args.ref, prompt_text=args.ref_text, use_spk_emb=bool(args.ref),
    use_zero_spk_emb=bool(args.style or args.ip))
text = prepare_text(req["text"], task=req["taskname"], language=req["text_language"], normalizer=None)
frags = split_text(text, 24)
json.dump(frags, open(os.path.join(args.out, "fragments.json"), "w"), ensure_ascii=False)
fragment = frags[0]

spk_emb = None
prompt_latent = None
prompt_text = None
if req["use_zero_spk_emb"]:
    spk_emb = [torch.zeros(1, 192)]
if args.ref:
    import soundfile as sf
    data, rate = sf.read(args.ref, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.T.copy())
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    w16 = torchaudio.transforms.Resample(rate, 16000)(wav) if rate != 16000 else wav
    save("wav16k", w16)
    feat = kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    save("fbank", feat)
    e = spk._extract_spk_embedding(w16)
    save("spk_emb", e)
    spk_emb = [e]
    w44 = torchaudio.transforms.Resample(rate, sr)(wav) if rate != sr else wav
    enc = model.audio.encoder
    align = enc.hop_size * max(1, enc.patch_size) * model.patch_size
    rem = w44.shape[-1] % align
    if rem:
        padded = torch.zeros((1, w44.shape[-1] + align - rem))
        padded[:, -w44.shape[-1]:] = w44
        w44 = padded
    save("wav44k", w44)
    length = torch.tensor([w44.size(1)], dtype=torch.long)
    # the encoder's mean / scale, then the sampled latent
    h, _ = model.audio.encoder(w44)
    save("enc_h", h[0])
    prompt_latent, _ = model.audio.encode_latent(w44, length)
    save("latent", prompt_latent[0])
    prompt_text = args.ref_text
use_spk = None if spk_emb is None else spk_emb

ids, embeds = model.prepare_input_embed(prompt=req["prompt"], text=fragment, spk_emb=use_spk, instruction=req["instruction"],
                                        prompt_latent=prompt_latent, prompt_text=prompt_text, use_zero_spk_emb=req["use_zero_spk_emb"])
save("ids", ids[0].numpy().astype(np.int64))
np.save(os.path.join(args.out, "ids.npy"), ids[0].numpy().astype(np.int64))
save("embeds", embeds[0])
json.dump({"text": args.text, "fragment": fragment, "ref_text": args.ref_text, "prompt": req["prompt"], "instruction": req["instruction"], "task": args.task,
           "cfg": 2.0, "sigma": 0.25, "steps": 10, "seed": args.seed, "zero_spk": req["use_zero_spk_emb"], "ref": bool(args.ref), "rate": sr, "ref_path": args.ref, "lang": args.lang, "task_name": req["taskname"]},
          open(os.path.join(args.out, "request.json"), "w"), ensure_ascii=False)

# the generation loop (BailingMMNativeForConditionalGeneration.sample), recording each step
attention_mask = torch.ones(ids.shape)
position_ids = (attention_mask.cumsum(-1) - 1).masked_fill_((attention_mask == 0), 1)
pkv = None
fl = model.flowloss
Z, NOISE, LAT, STOP, AGG = [], [], [], [], []
history = torch.zeros(1, model.history_patch_size, model.latent_dim)
if prompt_latent is not None:
    n = prompt_latent.size(1)
    si = model.history_patch_size - n
    if si < 0:
        history[:] = prompt_latent[:, -si:, :]
    else:
        history[:, si:, :] = prompt_latent
cur = embeds
budget = (512 - embeds.shape[1]) // model.patch_size
for step in range(min(args.max_steps, budget)):
    out = model.model(attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=cur, output_hidden_states=True, return_dict=True, use_cache=True,
                      past_key_values=pkv)
    pkv = out.past_key_values
    z = out.hidden_states[-1][:, -1:, :]
    if step == 0:
        save("z0", z[0, 0])
    noise = torch.randn((1, model.patch_size, model.latent_dim))
    sde = torch.randn((10, 1, model.patch_size, model.latent_dim))
    lat = fl.cfm.sample(noise=noise, c=z, latent_history=history, sde_noise=sde, cfg_scale=2.0, patch_size=model.patch_size, sigma=0.25, temperature=0.0)
    stop = model.stop_head(z)[0][0].softmax(dim=-1)
    Z.append(z[0, 0]); NOISE.append(noise[0, 0]); LAT.append(lat[0, 0]); STOP.append(stop)
    cur = model.linear_proj_audio(lat)
    AGG.append(cur[0, 0])
    if stop[1] > 0.5 and step > 3:
        break
    position_ids = position_ids[:, -1:] + 1
    attention_mask = torch.ones(1, 1) if args.short_mask else torch.ones(1, attention_mask.shape[-1] + 1)
    history[:, :-model.patch_size, :] = history[:, model.patch_size:, :].clone()
    history[:, -model.patch_size:, :] = lat
save("z", torch.stack(Z)); save("noise", torch.stack(NOISE)); save("lat", torch.stack(LAT)); save("stop", torch.stack(STOP)); save("agg", torch.stack(AGG))
lats = torch.stack(LAT).unsqueeze(0)
wav = model.audio.decode(lats, past_key_values=None, use_cache=False, last_chunk=True)[0]
save("wav", wav[0, 0] if wav.dim() == 3 else wav[0])
print("steps", len(Z), "samples", wav.shape, "sr", sr)
