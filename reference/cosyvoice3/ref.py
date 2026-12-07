"""Fun-CosyVoice3-0.5B voice-conversion reference dump: the model's own code (github.com/FunAudioLLM/CosyVoice,
inference_vc: S3 tokens of the source -> flow-matching DiT conditioned on the prompt -> HiFT) in float32 on the CPU.

    python ref.py --model DIR --code DIR --source WAV --prompt WAV --out DUMP [--limit SEC]

Writes into DUMP (npy; ints as int64) what `nextsycl audio check DUMP --model cosyvoice3-vc` compares:

  src16.npy / prm16.npy / prm24.npy   the recordings, mono, at 16 kHz (source, prompt) and 24 kHz (prompt) (torchaudio Resample, as load_wav)
  src_mel.npy        whisper log-mel of the source [128, T] (the tokenizer's input)
  src_tok.npy / prm_tok.npy  the S3 speech tokens (speech_tokenizer_v3.onnx, onnxruntime)
  fbank.npy          the speaker model's input (kaldi fbank, mean removed) [T, 80]; spk.npy campplus.onnx's 192-d embedding
  prm_feat.npy       the prompt's 24 kHz mel [Tm, 80] (matcha mel_spectrogram, n_fft 1920 hop 480)
  tok_h.npy          the tokenizer's encoder output before quantizing [n, 1280] (s3tokenizer's torch twin of the ONNX file)
  emb.npy            the token embedding of [prompt, source] tokens [n, 80]; h.npy the pre-lookahead layer's output upsampled x2 [2n, 80]
  spk_aff.npy        spk_embed_affine_layer(normalize(spk)) [80]
  z.npy              the flow's starting noise [80, L]
  v1.npy             the DiT's first evaluation (conditioned, unconditioned) [2, 80, L]
  mel.npy            the flow's made mel for the source tokens [80, Ls]
  f0.npy             the F0 predictor's output [Ls]; src_s.npy the source excitation [S]; rand_ini.npy, sine_waves.npy, uv.npy: the noise buffers used
  wav.npy            HiFT's speech (24 kHz) [S]
"""
import argparse, json, os, sys
import numpy as np
import torch
import torchaudio
import onnxruntime

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--code", required=True)
p.add_argument("--source", required=True)
p.add_argument("--prompt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--limit", type=float, default=0.0)
p.add_argument("--yaml", default=None, help="cosyvoice3.yaml cut after the hifigan block plus the feat_extractor block (the data pipeline imports pyworld and more)")
a = p.parse_args()
sys.path.insert(0, a.code)
sys.path.insert(0, os.path.join(a.code, "third_party/Matcha-TTS"))
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
from hyperpyyaml import load_hyperpyyaml
import torchaudio.compliance.kaldi as kaldi
from matcha.utils.audio import mel_spectrogram
import whisper


def save(n, x):
    x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if x.dtype.kind in "iu":
        x = x.astype(np.int64)
    elif x.dtype.kind == "f":
        x = x.astype(np.float32)
    np.save(os.path.join(a.out, n + ".npy"), x)


def load_wav(path, sr):
    import soundfile as sf
    d, r = sf.read(path, dtype="float32", always_2d=True)
    s = torch.from_numpy(d.T).mean(dim=0, keepdim=True)
    if r != sr:
        s = torchaudio.transforms.Resample(orig_freq=r, new_freq=sr)(s)
    return s


src16 = load_wav(a.source, 16000)
if a.limit > 0:
    src16 = src16[:, : int(a.limit * 16000)]
prm16 = load_wav(a.prompt, 16000)
prm24 = load_wav(a.prompt, 24000)
save("src16", src16[0]); save("prm16", prm16[0]); save("prm24", prm24[0])

so = onnxruntime.SessionOptions(); so.intra_op_num_threads = 8
tok_s = onnxruntime.InferenceSession(a.model + "/speech_tokenizer_v3.onnx", so, providers=["CPUExecutionProvider"])
cam_s = onnxruntime.InferenceSession(a.model + "/campplus.onnx", so, providers=["CPUExecutionProvider"])


def tokens(speech, name=None):
    feat = whisper.log_mel_spectrogram(speech, n_mels=128)
    if name:
        save(name, feat[0])
    t = tok_s.run(None, {tok_s.get_inputs()[0].name: feat.numpy(), tok_s.get_inputs()[1].name: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
    return torch.tensor([t.tolist()], dtype=torch.int32)


src_tok = tokens(src16, "src_mel"); prm_tok = tokens(prm16)
save("src_tok", src_tok); save("prm_tok", prm_tok)

# the tokenizer's torch twin (s3tokenizer) for the encoder's hidden state
try:
    import s3tokenizer
    from s3tokenizer.model_v3 import S3TokenizerV3
    sd = s3tokenizer.onnx2torch_v3(a.model + "/speech_tokenizer_v3.onnx", None)
    tm = S3TokenizerV3("speech_tokenizer_v3_25hz"); tm.load_state_dict(sd, strict=False); tm.eval()
    mel = whisper.log_mel_spectrogram(src16, n_mels=128)
    h, hl = tm.encoder(mel, torch.tensor([mel.shape[2]]))
    save("tok_h", h[0])
    code = tm.quantizer.encode(h)
    print("twin tokens equal onnx:", bool((code.flatten() == src_tok.flatten()).all()), int((code.flatten() != src_tok.flatten()).sum()), "of", code.numel())
except Exception as e:
    print("twin skipped:", e)

fb = kaldi.fbank(prm16, num_mel_bins=80, dither=0, sample_frequency=16000)
fb = fb - fb.mean(dim=0, keepdim=True)
save("fbank", fb)
spk = torch.tensor([cam_s.run(None, {cam_s.get_inputs()[0].name: fb.unsqueeze(0).numpy()})[0].flatten().tolist()])
save("spk", spk[0])

cfg = load_hyperpyyaml(open((a.yaml or a.model + "/cosyvoice3.yaml")), overrides={"llm": None, "hift": None, "hifigan": None})
flow = cfg["flow"]
flow.load_state_dict(torch.load(a.model + "/flow.pt", map_location="cpu"), strict=True); flow.eval()
cfg2 = load_hyperpyyaml(open((a.yaml or a.model + "/cosyvoice3.yaml")), overrides={"llm": None, "flow": None, "hifigan": None})
hift = cfg2["hift"]
sd = torch.load(a.model + "/hift.pt", map_location="cpu")
hift.load_state_dict({k.replace("generator.", ""): v for k, v in sd.items()}, strict=True); hift.eval()

feat_ex = cfg["feat_extractor"]
prm_feat = feat_ex(prm24).squeeze(0).transpose(0, 1).unsqueeze(0)
save("prm_feat", prm_feat[0])

# flow, recorded
rec = {}
est = flow.decoder.estimator
orig = est.forward
def fwd(x, mask, mu, t, spks=None, cond=None, streaming=False):
    o = orig(x, mask, mu, t, spks, cond, streaming)
    if "v1" not in rec:
        rec["v1"] = o.clone(); rec["x1"] = x.clone()
    return o
est.forward = fwd
emb = torch.nn.functional.normalize(spk, dim=1)
save("spk_aff", flow.spk_embed_affine_layer(emb)[0])
token = torch.concat([prm_tok, src_tok], dim=1)
save("emb", flow.input_embedding(torch.clamp(token, min=0))[0])
h = flow.pre_lookahead_layer(flow.input_embedding(torch.clamp(token, min=0))).repeat_interleave(2, dim=1)
save("h", h[0])
mel, _ = flow.inference(token=src_tok, token_len=torch.tensor([src_tok.shape[1]], dtype=torch.int32), prompt_token=prm_tok,
                        prompt_token_len=torch.tensor([prm_tok.shape[1]], dtype=torch.int32), prompt_feat=prm_feat,
                        prompt_feat_len=torch.tensor([prm_feat.shape[1]], dtype=torch.int32), embedding=spk, streaming=False, finalize=True)
save("mel", mel[0]); save("v1", rec["v1"]); save("z", rec["x1"][0])
print("mel", tuple(mel.shape), "prompt mel frames", prm_feat.shape[1], "tokens", prm_tok.shape[1], src_tok.shape[1])

# hift, recorded
f0 = hift.f0_predictor.to(torch.float64)(mel.to(torch.float64), finalize=True).to(mel)
save("f0", f0[0])
wav, s = hift.inference(speech_feat=mel, finalize=True)
n = s.shape[2]
save("src_s", s[0, 0]); save("wav", wav[0])
save("rand_ini", hift.m_source.l_sin_gen.rand_ini)
save("sine_waves", hift.m_source.l_sin_gen.sine_waves[:, :n])
save("uv", hift.m_source.uv[:, :n])
import soundfile as sf
sf.write(os.path.join(a.out, "wav.wav"), wav[0].numpy(), 24000)
json.dump({"source": a.source, "prompt": a.prompt, "src_tokens": int(src_tok.shape[1]), "prm_tokens": int(prm_tok.shape[1]), "mel_frames": int(mel.shape[2]), "samples": int(wav.shape[1])},
          open(os.path.join(a.out, "info.json"), "w"))
print("done", wav.shape)
