"""The reference for nextsycl's voice isolator (audio/voiceisolator): Inworld's own package (inworld-voice-isolation
1.0.0, github.com/inworld-ai/voice-isolator at c73b3fa) on the CPU in float32, every stage dumped for
`nextsycl audio check`.

    python -I ref.py --model denoiser.safetensors --clips DIR --out DIR [--stages NAME,...]
    python -I ref.py --model denoiser_realtime.safetensors --mode streaming --lookahead 2 --clips DIR --out DIR

The environment: pip install torch torchaudio (CPU) numpy soundfile safetensors huggingface-hub, then
inworld-voice-isolation==1.0.0 (--no-deps). Every clip of DIR (WAV, FLAC) is isolated as the package's
VoiceIsolator.isolate does it (precision fp32, the checkpoint's own chunks offline; the stream over half-second pieces
with its default 6 s windows and 2 s crossfades in streaming mode). Dumps per clip NAME (OUT/NAME/):

- input.npy: the clip as read (mono float32, its own rate), rate.txt its rate
- input48.npy: the clip prepared for the model (mono, kaiser_best to 48 kHz)
- voice.npy: the isolated voice at the clip's rate, the package's answer; background = input - voice
- offline, with --stages (the first chunk: at most chunk_seconds of input48): spec.npy [bins, frames, 2] (the STFT),
  enc.npy [bands, frames, width] (the band tokens), block0.npy ... block6.npy (after each block), raw.npy [bins,
  frames, 4] (the decoder), out.npy (the chunk's forward: the voice of those samples)
- streaming: raw.npy [frames, bins, 4] (the decoder's outputs as the stream made them, lanes blended, before the
  read-ahead)
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from inworld import voice_isolation
from inworld.voice_isolation import audio as audio_lib
from inworld.voice_isolation import streaming


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", default="offline", choices=("offline", "streaming"))
    p.add_argument("--lookahead", type=int, default=0)
    p.add_argument("--stages", default="", help="clip names whose stages are dumped (offline)")
    p.add_argument("--only", default="", help="clip names to run (default: every clip)")
    a = p.parse_args()
    torch.manual_seed(0)
    iso = voice_isolation.VoiceIsolator(a.model, device="cpu", precision="fp32", mode=a.mode, lookahead_frames=a.lookahead)
    net = iso.model
    stages = set(filter(None, a.stages.split(",")))
    only = set(filter(None, a.only.split(",")))
    clips = sorted(glob.glob(os.path.join(a.clips, "*.wav")) + glob.glob(os.path.join(a.clips, "*.flac")))
    for path in clips:
        name = os.path.splitext(os.path.basename(path))[0]
        if only and name not in only:
            continue
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        wav, rate = audio_lib.load_audio(path)
        np.save(os.path.join(out, "input.npy"), wav.numpy().astype(np.float32))
        with open(os.path.join(out, "rate.txt"), "w") as f:
            f.write(str(rate))
        a48 = audio_lib.resample(audio_lib.to_mono(wav), rate, iso.sample_rate)
        np.save(os.path.join(out, "input48.npy"), a48.numpy().astype(np.float32))
        recorded = []
        run_block = streaming.Stream._run_block
        if a.mode == "streaming":

            def spy(self, spectra, _run=run_block):
                raw = _run(self, spectra)
                recorded.append(raw[:, 0].detach().clone())
                return raw

            streaming.Stream._run_block = spy
        voice = iso.isolate(wav.numpy(), rate)
        if a.mode == "streaming":
            streaming.Stream._run_block = run_block
            np.save(os.path.join(out, "raw.npy"), torch.cat(recorded).numpy().astype(np.float32))
        np.save(os.path.join(out, "voice.npy"), np.asarray(voice, dtype=np.float32))
        if a.mode == "offline" and name in stages:
            chunk = int(net.config.chunk_seconds * net.config.sample_rate)
            x = a48[None, :chunk]
            with torch.inference_mode():
                spec = net.stft(x)
                np.save(os.path.join(out, "spec.npy"), torch.view_as_real(spec)[0].numpy())
                feats = net.encode(spec)
                np.save(os.path.join(out, "enc.npy"), feats[0].numpy())
                for i, block in enumerate(net.blocks):
                    feats = block(feats, False)
                    np.save(os.path.join(out, f"block{i}.npy"), feats[0].numpy())
                raw = net.denoise_decoder(feats)
                np.save(os.path.join(out, "raw.npy"), raw[0].numpy())
                np.save(os.path.join(out, "out.npy"), net(x)[0].numpy())
        meta = {"model": os.path.basename(a.model), "mode": a.mode, "lookahead": a.lookahead, "rate": rate, "samples": int(wav.shape[-1]),
                "torch": torch.__version__}
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f)
        print(name, rate, wav.shape[-1], "voice peak", float(np.abs(voice).max()), flush=True)


if __name__ == "__main__":
    main()
