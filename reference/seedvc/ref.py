"""Seed-VC singing voice conversion reference dump: the model's own code (github.com/Plachtaa/seed-vc, inference.py with
--f0-condition True: Whisper-small encoder -> RMVPE F0 -> InterpolateRegulator -> F0-conditioned DiT (CFM Euler) -> BigVGAN 44 kHz) in
float32 on the CPU, the diffusion noise forced from a seed.

    python ref.py --code SEEDVC_DIR --models DIR --source WAV --target WAV --out DUMP [--limit SEC] [--steps 30] [--cfg 0.7]
                  [--semi-tone-shift 0] [--auto-f0-adjust 0|1] [--seed 7]

DIR holds what the card lists: config.yml, DiT_f0_44k.pth, rmvpe.pt, campplus_cn_common.bin, bigvgan/{config.json,bigvgan_generator.pt},
whisper-small/ (config.json, preprocessor_config.json, model.safetensors). Writes into DUMP (npy; ints as int64) what
`nextsycl audio check DUMP --model seed-vc-sing` compares:

  src44 / ref44 / src16 / ref16   the recordings (librosa at 44.1 kHz, the target cut to 25 s; torchaudio resample to 16 kHz)
  src_feat / ref_feat             the Whisper feature extractor's log-mel [80, 3000] (30 s window, zero padded)
  S_alt / S_ori                   the Whisper-small encoder's output (cut to len / 320 + 1 frames) [T, 768]
  mel_src / mel_ref               44.1 kHz log-mel [128, T]
  fbank / style                   kaldi fbank (mean removed) [T, 80], CAM++ embedding [192]
  rm_mel_src / rm_hid_src / f0_src  RMVPE: log-mel [128, n], the network's salience [n, 360], F0 (Hz, 0 unvoiced) [n]; f0_ref the target's
  rm_hid_ref
  f0_shift                        the source's F0 after the median shift / semitone shift [n]
  cond / prompt_cond              the length regulator's outputs [1, T, 768]
  z                               the diffusion noise [1, 128, T_total]
  dit_in                          the DiT's merged input rows of the first evaluation (cond_x_merge_linear) [2, T, 768]
  dit_res                         the transformer's output of the first evaluation [2, T, 768]
  v1                              the DiT's first evaluation, (conditioned, unconditioned) [2, 128, T]
  mel                             the made mel for the source frames [128, Ts]
  wav                             BigVGAN's sound [S] (44.1 kHz)
"""
import argparse, json, os, sys, time
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--models", required=True)
p.add_argument("--source", required=True)
p.add_argument("--target", required=True)
p.add_argument("--out", required=True)
p.add_argument("--limit", type=float, default=0.0)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--cfg", type=float, default=0.7)
p.add_argument("--semi-tone-shift", type=int, default=0)
p.add_argument("--auto-f0-adjust", type=int, default=0)
p.add_argument("--seed", type=int, default=7)
a = p.parse_args()
sys.path.insert(0, a.code)
os.chdir(a.code)
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
import yaml, librosa, torchaudio
from modules.commons import recursive_munch, build_model, load_checkpoint
from modules.audio import mel_spectrogram
from modules.rmvpe import RMVPE
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from modules.bigvgan.env import AttrDict
from transformers import AutoFeatureExtractor, WhisperModel

M = a.models


def save(n, x):
    x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if x.dtype.kind in "iu":
        x = x.astype(np.int64)
    elif x.dtype.kind == "f":
        x = x.astype(np.float32)
    np.save(os.path.join(a.out, n + ".npy"), x)


config = yaml.safe_load(open(M + "/config.yml"))
mp = recursive_munch(config["model_params"])
mp.dit_type = "DiT"
model = build_model(mp, stage="DiT")
model, _, _, _ = load_checkpoint(model, None, M + "/DiT_f0_44k.pth", load_only_params=True, ignore_modules=[], is_distributed=False)
for k in model:
    model[k].eval()
model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
sp = config["preprocess_params"]["spect_params"]
sr = 44100
mel_args = dict(n_fft=sp["n_fft"], win_size=sp["win_length"], hop_size=sp["hop_length"], num_mels=sp["n_mels"], sampling_rate=sr, fmin=0, fmax=None, center=False)
to_mel = lambda x: mel_spectrogram(x, **mel_args)

f0x = RMVPE(M + "/rmvpe.pt", is_half=False, device="cpu")
cam = CAMPPlus(feat_dim=80, embedding_size=192)
cam.load_state_dict(torch.load(M + "/campplus_cn_common.bin", map_location="cpu"))
cam.eval()
h = AttrDict(json.load(open(M + "/bigvgan/config.json")))
voc = bigvgan.BigVGAN(h, use_cuda_kernel=False)
voc.load_state_dict(torch.load(M + "/bigvgan/bigvgan_generator.pt", map_location="cpu")["generator"])
voc.remove_weight_norm()
voc.eval()
wmodel = WhisperModel.from_pretrained(M + "/whisper-small", torch_dtype=torch.float32)
del wmodel.decoder
wmodel.eval()
wfe = AutoFeatureExtractor.from_pretrained(M + "/whisper-small")


def semantic(w16, name):
    inp = wfe([w16.squeeze(0).numpy()], return_tensors="pt", return_attention_mask=True)
    feats = wmodel._mask_input_features(inp.input_features, attention_mask=inp.attention_mask)
    save(name + "_feat", feats[0])
    out = wmodel.encoder(feats.float(), head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True)
    return out.last_hidden_state.float()[:, : w16.size(-1) // 320 + 1]


def adjust(f, n):
    return f * 2 ** (n / 12)


src = torch.tensor(librosa.load(a.source, sr=sr)[0]).unsqueeze(0).float()
if a.limit > 0:
    src = src[:, : int(a.limit * sr)]
ref = torch.tensor(librosa.load(a.target, sr=sr)[0][: sr * 25]).unsqueeze(0).float()
save("src44", src[0]); save("ref44", ref[0])
src16 = torchaudio.functional.resample(src, sr, 16000)
ref16 = torchaudio.functional.resample(ref, sr, 16000)
save("src16", src16[0]); save("ref16", ref16[0])
t0 = time.time()
assert src16.size(-1) <= 16000 * 30, "the dump takes a source of 30 s at most (the chunked path is the engine's own)"
S_alt = semantic(src16, "src"); S_ori = semantic(ref16, "ref")
save("S_alt", S_alt[0]); save("S_ori", S_ori[0])
print("whisper", time.time() - t0, flush=True)
mel = to_mel(src); mel2 = to_mel(ref)
save("mel_src", mel[0]); save("mel_ref", mel2[0])
tl = torch.LongTensor([mel.size(2)]); t2l = torch.LongTensor([mel2.size(2)])
feat2 = torchaudio.compliance.kaldi.fbank(ref16, num_mel_bins=80, dither=0, sample_frequency=16000)
feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
save("fbank", feat2)
style2 = cam(feat2.unsqueeze(0))
save("style", style2[0])

# RMVPE stage by stage
rm_mel = f0x.mel_extractor(src16[0].float().unsqueeze(0), center=True)
save("rm_mel_src", rm_mel[0])
hid = f0x.mel2hidden(rm_mel)
save("rm_hid_src", hid[0])
F0_alt = torch.from_numpy(f0x.infer_from_audio(src16[0], thred=0.03))[None]
F0_ori = torch.from_numpy(f0x.infer_from_audio(ref16[0], thred=0.03))[None]
save("f0_src", F0_alt[0]); save("f0_ref", F0_ori[0])
rm_mel_r = f0x.mel_extractor(ref16[0].float().unsqueeze(0), center=True)
save("rm_hid_ref", f0x.mel2hidden(rm_mel_r)[0])
print("rmvpe", time.time() - t0, flush=True)
voiced_ori = F0_ori[F0_ori > 1]; voiced_alt = F0_alt[F0_alt > 1]
log_alt = torch.log(F0_alt + 1e-5)
med_ori = torch.median(torch.log(voiced_ori + 1e-5)); med_alt = torch.median(torch.log(voiced_alt + 1e-5))
shifted = log_alt.clone()
if a.auto_f0_adjust:
    shifted[F0_alt > 1] = log_alt[F0_alt > 1] - med_alt + med_ori
shifted_f0 = torch.exp(shifted)
if a.semi_tone_shift != 0:
    shifted_f0[F0_alt > 1] = adjust(shifted_f0[F0_alt > 1], a.semi_tone_shift)
save("f0_shift", shifted_f0[0])

cond, _, _, _, _ = model.length_regulator(S_alt, ylens=tl, n_quantizers=3, f0=shifted_f0)
pcond, _, _, _, _ = model.length_regulator(S_ori, ylens=t2l, n_quantizers=3, f0=F0_ori)
save("cond", cond); save("prompt_cond", pcond)
max_ctx = sr // 512 * 30
assert cond.size(1) <= max_ctx - mel2.size(2), "a source that needs more than one DiT chunk: the dump covers one"
cat = torch.cat([pcond, cond], dim=1)
T = cat.size(1)
g = torch.Generator().manual_seed(a.seed)
z = torch.randn([1, 128, T], generator=g)
save("z", z)
est = model.cfm.estimator
cap = {}
orig = est.forward


def spy(x, prompt_x, x_lens, t, style, cond, mask_content=False):
    if "v1" not in cap:
        h1 = est.cond_x_merge_linear.register_forward_hook(lambda m, i, o: cap.setdefault("dit_in", o.detach().clone()))
        h2 = est.transformer.register_forward_hook(lambda m, i, o: cap.setdefault("dit_res", o.detach().clone()))
        r = orig(x, prompt_x, x_lens, t, style, cond, mask_content)
        h1.remove(); h2.remove()
        cap["v1"] = r.detach().clone()
        return r
    return orig(x, prompt_x, x_lens, t, style, cond, mask_content)


est.forward = spy
t_span = torch.linspace(0, 1, a.steps + 1)
out = model.cfm.solve_euler(z.clone(), torch.LongTensor([T]), mel2, cat.clone(), style2, None, t_span, a.cfg)
vc = out[:, :, mel2.size(-1):]
save("dit_in", cap["dit_in"]); save("dit_res", cap["dit_res"]); save("v1", cap["v1"])
save("mel", vc[0])
print("dit", time.time() - t0, flush=True)
wav = voc(vc.float()).squeeze()
save("wav", wav)
print("bigvgan", time.time() - t0, flush=True)
json.dump({"steps": a.steps, "cfg": a.cfg, "semi_tone_shift": a.semi_tone_shift, "auto_f0_adjust": a.auto_f0_adjust, "seed": a.seed, "frames": T,
           "prompt_frames": int(mel2.size(-1))}, open(os.path.join(a.out, "meta.json"), "w"))
