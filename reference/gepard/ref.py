"""Gepard (nineninesix-ai) in its own inference package and NVIDIA NeMo's NanoCodec modules, on the CPU in float32 - the
reference for nextsycl's audio engine (audio/gepard): the stages of one utterance, dumped as .npy for
`nextsycl audio check`.

    python ref.py MODEL_DIR REPO_DIR NEMO_PY_DIR speak --text "..." [--voice NAME | --audio ref.wav] --out DIR
           [--temperature 0.3] [--seed 0] [--max-frames 400] [--greedy]

MODEL_DIR: nineninesix/gepard-1.1 as downloaded, with the codec's .nemo unpacked into MODEL_DIR/codec (model_config.yaml,
model_weights.ckpt). REPO_DIR: a checkout of github.com/nineninesix-ai/gepard-inference (its package and
ref_audio/platform_voices/ref_codes.pt). NEMO_PY_DIR: NeMo's nemo/collections/tts/modules/audio_codec_modules.py
(as acm.py) and nemo/collections/common/parts/utils.py (as cpu.py): the codec's own module code, run with NeMo's other
imports stubbed (only the encoder, the decoder and the quantizer are built; none of the stubs is on their path).

The model runs in float32 (the checkpoint is bf16, cast up); attention eager.

Dumps (DIR): request.json; ids.npy (the text ids with the repetition and the specials); codes.npy [T, 32] (the voice's
codes: a preset's, or the recording's from the codec); with --audio: wav22k.npy (the recording at 22,050 Hz, trimmed to
15 s, padded to whole frames), enc.npy [32, T] (the codec encoder's output); prefix.npy [8, 1024] (the compressor's
speaker tokens); prefill.npy [K + T, 1024] (the backbone's normed output over the prompt); hid.npy [N + 1, 1024] (the
row each frame is drawn from: the prompt's last, then each step's); logits.npy [N + 1, 224] (the 32 heads' raw logits,
concatenated); stop.npy [N + 1] (the stop head's logit of each row); frames.npy [N, 32] (the frames drawn);
emb0.npy [1024] (the first frame's embedding); deq.npy [32, N] (the frames dequantized); speech.npy (the codec's
decode, 22,050 Hz).
"""
import argparse
import json
import logging
import math
import os
import sys
import types

import numpy as np
import torch


def save(d, name, t):
    np.save(os.path.join(d, name), t.detach().float().cpu().numpy() if torch.is_tensor(t) else np.asarray(t))


def stub_nemo(py_dir):
    """NeMo's imports as stubs, then its codec modules (acm.py) and common utils (cpu.py) run from their files"""
    class Any:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return self

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        def missing(n):
            if n.startswith("__"):
                raise AttributeError(n)
            return Any
        m.__getattr__ = missing
        sys.modules[name] = m
        return m

    def typecheck(*a, **k):
        return lambda f: f

    for n in ["nemo", "nemo.collections", "nemo.collections.asr", "nemo.collections.audio", "nemo.collections.audio.parts",
              "nemo.collections.audio.parts.utils", "nemo.collections.common", "nemo.collections.common.parts", "nemo.core",
              "nemo.core.classes", "nemo.core.neural_types", "nemo.collections.tts", "nemo.collections.tts.modules", "nemo.utils"]:
        mod(n)
    mod("nemo.collections.asr.modules", AudioToMelSpectrogramPreprocessor=Any)
    mod("nemo.collections.audio.parts.utils.transforms", MelSpectrogram=Any, Resample=Any)
    mod("nemo.core.classes.common", typecheck=typecheck)
    mod("nemo.core.classes.module", NeuralModule=torch.nn.Module)
    mod("nemo.core.neural_types.elements")
    mod("nemo.core.neural_types.neural_type", NeuralType=Any)
    # gepard_inference's package imports its NeMo codec wrapper (not used here: the codec is built below)
    mod("nemo.collections.tts.models", AudioCodecModel=torch.nn.Module)
    sys.modules["nemo.core.neural_types"].IntType = Any
    sys.modules["nemo.utils"].logging = logging

    def run(name, file):
        # loaded from the file (TorchScript reads the source of NeMo's snake)
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, os.path.join(py_dir, file))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        return m
    run("nemo.collections.common.parts.utils", "cpu.py")
    return run("nemo.collections.tts.modules.audio_codec_modules", "acm.py")


def load_codec(model_dir, py_dir):
    import yaml
    acm = stub_nemo(py_dir)
    cfg = yaml.safe_load(open(os.path.join(model_dir, "codec", "model_config.yaml")))

    def build(c):
        c = dict(c)
        cls = getattr(acm, c.pop("_target_").rsplit(".", 1)[1])
        return cls(**c)
    enc, dec, vq = build(cfg["audio_encoder"]), build(cfg["audio_decoder"]), build(cfg["vector_quantizer"])
    sd = torch.load(os.path.join(model_dir, "codec", "model_weights.ckpt"), map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    for name, m in [("audio_encoder", enc), ("audio_decoder", dec), ("vector_quantizer", vq)]:
        part = {k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")}
        missing, unexpected = m.load_state_dict(part, strict=False)
        if missing or unexpected:
            print(f"[codec] {name}: missing {missing[:6]} unexpected {unexpected[:6]}")
        m.eval().float()
    return cfg, enc, dec, vq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("repo")
    ap.add_argument("nemo_py")
    ap.add_argument("mode", choices=["speak"])
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", default="")
    ap.add_argument("--audio", default="")
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--greedy", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    os.makedirs(a.out, exist_ok=True)
    _, enc, dec, vq = load_codec(a.model, a.nemo_py)
    from gepard_inference.runner import GepardRunner
    from gepard_inference.codec_ops import unfold_tokens

    runner = GepardRunner.from_checkpoint(a.model, device="cpu", attn_implementation="eager")
    runner.model.float()
    model = runner.model
    levels = [8, 7, 6, 6]
    json.dump({"text": a.text, "voice": a.voice, "audio": os.path.basename(a.audio), "temperature": a.temperature, "seed": a.seed,
               "greedy": a.greedy, "max_frames": a.max_frames}, open(os.path.join(a.out, "request.json"), "w"), ensure_ascii=False)

    with torch.no_grad():
        # the voice's codes
        if a.audio:
            import librosa
            w, _ = librosa.load(a.audio, sr=22050, mono=True)
            w = w[: int(15.0 * 22050)]
            n = math.ceil(len(w) / 1024) * 1024
            w = np.pad(w, (0, n - len(w))).astype(np.float32)
            save(a.out, "wav22k.npy", w)
            x = torch.from_numpy(w)[None]
            e, el = enc(audio=x, audio_len=torch.tensor([x.shape[1]]))
            save(a.out, "enc.npy", e[0])
            tok = vq.encode(inputs=e, input_len=el).permute(1, 0, 2)          # [B, 8, T] packed
            codes = unfold_tokens(tok.long(), levels).permute(0, 2, 1).contiguous()  # [1, T, 32]
        elif a.voice:
            d = torch.load(os.path.join(a.repo, "ref_audio", "platform_voices", "ref_codes.pt"), map_location="cpu", weights_only=False)
            codes = d["voices"][a.voice]["ref_codes"]
        else:
            codes = None
        if codes is not None:
            save(a.out, "codes.npy", codes[0].to(torch.int64))
        # the prompt
        ids = runner.repeater.expand(runner.tokenizer.encode(a.text, add_special_tokens=False))
        save(a.out, "ids.npy", np.array(ids, dtype=np.int64))
        prefix = runner._compute_ref_prefix(codes, None)
        if prefix is not None:
            save(a.out, "prefix.npy", prefix[0])
        hidden, cache, K, T = runner._prefill(prefix, ids)
        save(a.out, "prefill.npy", hidden[0])
        torch.manual_seed(a.seed)
        rows, logits, stops, frames = [], [], [], []
        h = hidden[:, -1:, :]
        step = 0
        while True:
            r = h[:, -1, :]
            rows.append(r[0])
            lg = torch.cat([head(r).float()[0] for head in model.codebook_heads])
            logits.append(lg)
            stops.append(model.stop_head(r).float()[0, 0])
            if step > 0 and torch.sigmoid(stops[-1]).item() > 0.5:
                break
            if step >= a.max_frames:
                break
            if a.greedy:
                f, o = [], 0
                for v in model.vocab_sizes:
                    f.append(int(torch.argmax(lg[o:o + v])))
                    o += v
                frame = torch.tensor(f)
            else:
                frame = runner._sample_frame(h, None, 1.0, a.temperature, 0)
            frames.append(frame)
            emb = runner._embed_frame(frame.unsqueeze(0))
            if step == 0:
                save(a.out, "emb0.npy", emb[0, 0])
            step += 1
            h, cache = runner._decode_step(emb, cache, K + T + step)
        save(a.out, "hid.npy", torch.stack(rows))
        save(a.out, "logits.npy", torch.stack(logits))
        save(a.out, "stop.npy", torch.stack(stops))
        fr = torch.stack(frames)                                   # [N, 32]
        save(a.out, "frames.npy", fr.to(torch.int64))
        # the codec: per-dimension codes -> [-1, 1] -> decoder (gepard_inference's decode_from_codes)
        codes_t = fr.T.unsqueeze(0).float()                        # [1, 32, N]
        scale = torch.tensor([lv // 2 for lv in levels] * 8, dtype=torch.float32)[None, :, None]
        deq = (codes_t - scale) / scale
        save(a.out, "deq.npy", deq[0])
        audio, _ = dec(inputs=deq, input_len=torch.tensor([deq.shape[2]]))
        save(a.out, "speech.npy", audio[0])
        import soundfile as sf
        sf.write(os.path.join(a.out, "speech.wav"), audio[0].numpy(), 22050)
        print(f"{len(frames)} frames, {audio.shape[1] / 22050:.2f} s; ids {len(ids)}, prefix {0 if prefix is None else prefix.shape[1]}")


if __name__ == "__main__":
    main()
