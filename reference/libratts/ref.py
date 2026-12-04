"""Libra-TTS in its own package (github.com/ekambrar100/Libra-TTS: libra_tts), on the CPU in float32 - the reference
for nextsycl's Libra engine (audio/qwen3tts, arch libra-tts): an utterance's prompt, its stages and its speech, dumped
as .npy for `nextsycl audio check DIR --model libra-tts`.

    python ref.py MODEL_DIR --code LIBRA_CHECKOUT --text "..." [--voice nina] [--lang en] [--style warm] [--pace slow]
                  [--seed 0] [--greedy] [--out DIR] [--max-frames N] [--voice-row FILE.npy]

The talker and its predictor run on libra_tts' PyTorch backend in float32 on the CPU (the same model code its CUDA
path runs, the same seeded Gumbel draws as every backend), the codec on its ONNX decoder (float32). Dumps (DIR):
request.json (the request and the sampling), utterances.json (the front end's utterances and their token ids),
prompt.json (utterance 0's text and codec channels), prefill.npy (the talker's input rows [P, 2048]), hidden0.npy and
logits0.npy (the last prompt row's normed hidden state and the first code's logits), codes.npy [T, 16] (utterance 0),
speech.npy / speech.wav (its decode, 24 kHz).
--greedy: top-k 1 for both the first code and the residual codes, no repetition penalty (a deterministic run).
--voice-row: a [2048] float32 row put in the voice's slot of the prompt instead of the voice's codec embedding (a
cloned voice, as nextsycl's engine takes one).
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--code", required=True, help="a Libra-TTS checkout (its libra_tts package)")
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", default="nina")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--style", default=None)
    ap.add_argument("--pace", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--voice-row", default=None)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import torch
    from dataclasses import replace
    from libra_tts.config import Config
    from libra_tts.frontend import FrontEnd
    from libra_tts.prompt import Tokenizer, build_prompt
    from libra_tts.torch_backend import TorchBackend, _rms

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(a.model)
    tok = Tokenizer(cfg)
    front = FrontEnd(cfg, tok)
    s = cfg.sampling
    if a.greedy:
        s = replace(s, temperature=1.0, top_k=1, repetition_penalty=1.0, sub_temperature=1.0, sub_top_k=1)
    instruction = cfg.style_text(a.style, a.pace)
    style_ids = tok.encode_style(instruction) if instruction else None
    utts = front.utterances(a.text, a.lang)
    ids = [front.encode(u, a.lang) for u in utts]
    json.dump({"utterances": utts, "ids": ids, "style_ids": style_ids or []},
              open(os.path.join(a.out, "utterances.json"), "w"), ensure_ascii=False, indent=1)
    p = build_prompt(cfg, ids[0], a.voice, a.lang, style_ids)
    json.dump({"text_ids": p.text_ids.tolist(), "codec_ids": p.codec_ids.tolist(), "codec_mask": p.codec_mask.tolist()},
              open(os.path.join(a.out, "prompt.json"), "w"))
    est = len(utts[0]) / cfg.language(a.lang)["chars_per_second"] * cfg.frame_rate
    cap = a.max_frames or min(cfg.max_frames, int(est * 2.5) + 75)
    seed0 = (a.seed * 1000003) & 0x7FFFFFFF
    json.dump({"text": a.text, "voice": a.voice, "lang": a.lang, "style": a.style, "pace": a.pace, "seed": a.seed,
               "utterance_seed": seed0, "greedy": a.greedy, "cap": cap, "sampling": s.__dict__,
               "voice_row": bool(a.voice_row)},
              open(os.path.join(a.out, "request.json"), "w"), ensure_ascii=False, indent=1)

    be = TorchBackend(cfg, device="cpu", dtype=torch.float32, compile=False)
    if a.voice_row:
        # the voice's codec row replaced (its id stays in the prompt): every use of that id reads the new row
        row = torch.from_numpy(np.load(a.voice_row).astype(np.float32).reshape(-1))
        np.save(os.path.join(a.out, "voice_row.npy"), row.numpy())
        vid = cfg.voice_id(a.voice)
        be.codec_emb.W = be.codec_emb.W.clone()
        be.codec_emb.W[vid] = row
    with torch.inference_mode():
        t = lambda v: torch.from_numpy(np.asarray(v, np.int64))[None]  # noqa: E731
        x = be.text_embed(t(p.text_ids)) * torch.from_numpy(p.text_mask)[None, :, None].float() + \
            be.codec_emb(t(p.codec_ids)) * torch.from_numpy(p.codec_mask)[None, :, None].float()
        np.save(os.path.join(a.out, "prefill.npy"), x[0].numpy().astype(np.float32))
        T, P = be.talker, len(p)
        cs = T.rope(torch.arange(P)[None])
        h = x
        for i in range(len(T.layers)):
            h = T.layer(i, h, cs, lambda i, k, v: (k, v), causal=True)
        hn = _rms(h[:, -1], T.norm, T.eps)
        np.save(os.path.join(a.out, "hidden0.npy"), hn[0].numpy().astype(np.float32))
        np.save(os.path.join(a.out, "logits0.npy"), be.codec_head(hn)[0].float().numpy())
    codes = be.generate([p], [seed0], [cap], s)[0]
    np.save(os.path.join(a.out, "codes.npy"), codes.astype(np.int32))
    print(f"{len(p)} prompt rows, {len(codes)} frames ({len(utts)} utterances)")
    if not a.no_speech and len(codes):
        import onnxruntime as ort
        from libra_tts.onnx_backend import OnnxBackend
        dec = OnnxBackend.__new__(OnnxBackend)
        dec.decoder = ort.InferenceSession(cfg.file("onnx", "decoder.onnx"), ort.SessionOptions(),
                                           providers=["CPUExecutionProvider"])
        dec.dec_state = [(i.name, i.shape) for i in dec.decoder.get_inputs() if i.name not in ("codes", "start")]
        wav = dec.decode(codes)
        np.save(os.path.join(a.out, "speech.npy"), wav.astype(np.float32))
        import soundfile as sf
        sf.write(os.path.join(a.out, "speech.wav"), wav, cfg.sample_rate, subtype="PCM_16")


if __name__ == "__main__":
    main()
