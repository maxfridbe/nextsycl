#!/usr/bin/env python3
"""Reference test: a recording's voice and background (audio.isolate: Inworld's Voice Isolator), through the front
door's API alone.

A clean voice - made by the box's speech model (audio.speak, --speak, the default through the door), or a WAV of clean
speech (--voice FILE) - is mixed here (pure Python) with music drawn by this script (chords of harmonics, a bass line
and noise-burst drums) at --snr dB, and sent to audio.isolate as a float WAV. Both answers' files are read back with
system.files.get. Checked, for each model and look-ahead asked (--models; a realtime model at --lookahead 0,20,40):

- **shape**: a voice and a background, each a mono float WAV at the recording's rate and length;
- **aligned**: voice + background = the recording, to float32 rounding (at most 1e-5 anywhere);
- **separated**: the voice's SI-SDR against the clean voice beats the recording's own by at least --min-gain dB, and
  the background's SI-SDR against the music beats the recording's against the music by as much;
- **levels**: the voice's RMS within 3 dB of the clean voice's (nothing normalized);
- **rate** (--rate HZ): the answer resampled to that rate - each file at it, its length the recording's at that rate (one
  sample either way); aligned and separated are then measured on the recording and the clean voice resampled here
  (linearly), so their bounds are looser (sum within 1e-2, gains --min-gain less 1 dB);
- **response_format** (--format wav): the voice's WAV comes inline (the door: data[0].b64_json beside the links; an
  audio server: the WAV itself) and is the same file the link serves;
- **refused**: a look-ahead other than 0, 20 or 40 ms (lookahead_ms 10) is refused before any work.

    tests/api/test-isolate.py                                    # :8000, the speech model makes the voice
    tests/api/test-isolate.py --voice clean.wav --models voice-isolator-realtime --lookahead 0,20,40
    tests/api/test-isolate.py --rate 16000 --format wav          # the answer at 16 kHz, the voice inline too
    tests/api/test-isolate.py --api server --url http://127.0.0.1:18087 --voice clean.wav   # an audio server directly

Needs Python 3.9+ (no packages). Writes into --out: the mixture, each answer's voice and background, report.json.
Exits 1 when a check fails.
"""

import argparse
import base64
import json
import math
import random
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ------------------------------------------------------------------ WAV, by hand


def read_wav(b):
    """(rate, mono float samples) of a PCM 16 / 24 / 32-bit or float 32 WAV (channels averaged)"""
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE", "not a WAV"
    i, fmt, ch, rate, bits = 12, 0, 0, 0, 0
    while i + 8 <= len(b):
        cid, n = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        body = b[i + 8:i + 8 + n]
        if cid == b"fmt ":
            fmt, ch, rate = struct.unpack("<HHI", body[:8])
            bits = struct.unpack("<H", body[14:16])[0]
            if fmt == 0xFFFE:
                fmt = struct.unpack("<H", body[24:26])[0]
        elif cid == b"data":
            w = bits // 8
            if (fmt, bits) == (3, 32):
                v = struct.unpack(f"<{len(body) // 4}f", body[:len(body) // 4 * 4])
            elif (fmt, bits) == (1, 16):
                v = [x / 32768.0 for x in struct.unpack(f"<{len(body) // 2}h", body[:len(body) // 2 * 2])]
            elif (fmt, bits) == (1, 24):
                v = [int.from_bytes(body[k:k + 3], "little", signed=True) / 8388608.0 for k in range(0, len(body) - 2, 3)]
            elif (fmt, bits) == (1, 32):
                v = [x / 2147483648.0 for x in struct.unpack(f"<{len(body) // 4}i", body[:len(body) // 4 * 4])]
            else:
                raise ValueError(f"WAV format {fmt} at {bits} bits")
            if ch > 1:
                v = [sum(v[k:k + ch]) / ch for k in range(0, len(v) - ch + 1, ch)]
            return rate, list(v)
        i += 8 + n + (n & 1)
    raise ValueError("no data chunk")


def float_wav(samples, rate):
    data = struct.pack(f"<{len(samples)}f", *samples)
    fmt = struct.pack("<HHIIHHH", 3, 1, rate, rate * 4, 4, 32, 0)
    fact = struct.pack("<I", len(samples))
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<I", 4) + fact + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _i0(x):
    """The modified Bessel function I0 (its series, as the engine's dsp.rs)"""
    s, term, k = 1.0, 1.0, 1.0
    while term > 1e-21 * s:
        term *= (x / (2 * k)) ** 2
        s += term
        k += 1.0
    return s


def resample_kaiser(x, rate, to):
    """torchaudio's resample with kaiser_best (width 64, rolloff 0.9475937167399596, beta 14.769656459379492), as the
    isolator resamples (audio/voiceisolator/src/dsp.rs): what voice + background must add up to at another rate"""
    width_z, rolloff, beta = 64.0, 0.9475937167399596, 14.769656459379492
    g = math.gcd(rate, to)
    orig, new = rate // g, to // g
    base = min(orig, new) * rolloff
    width = math.ceil(width_z * orig / base)
    taps = 2 * width + orig
    i0b = _i0(beta)
    kern = []
    for j in range(new):
        row = []
        for k in range(taps):
            t = (-j / new + (k - width) / orig) * base
            t = max(-width_z, min(width_z, t))
            r = t / width_z
            w = _i0(beta * math.sqrt(max(0.0, 1.0 - r * r))) / i0b
            tp = t * math.pi
            row.append((1.0 if tp == 0 else math.sin(tp) / tp) * w * base / orig)
        kern.append(row)
    pad = [0.0] * width + list(x) + [0.0] * (width + orig)
    n = math.ceil(len(x) * to / rate)
    out = []
    for m in range((len(pad) - taps) // orig + 1):
        seg = pad[m * orig:m * orig + taps]
        for row in kern:
            out.append(sum(a * b for a, b in zip(seg, row)))
            if len(out) == n:
                return out
    return out[:n]


def resample(x, rate, to):
    """Linear resampling (what the checks at another rate compare against: a reference, not the isolator's own)"""
    n = round(len(x) * to / rate)
    out = []
    for i in range(n):
        p = i * rate / to
        k = int(p)
        f = p - k
        a, b = x[min(k, len(x) - 1)], x[min(k + 1, len(x) - 1)]
        out.append(a * (1 - f) + b * f)
    return out


# ------------------------------------------------------------------ signals


def music(n, rate, seed=3):
    """Chords of harmonics (a bar each), a bass line, noise-burst drums: something that is not a voice"""
    rng = random.Random(seed)
    chords = [(220.0, 277.18, 329.63), (196.0, 246.94, 293.66), (174.61, 220.0, 261.63), (196.0, 246.94, 329.63)]
    bar = int(rate * 2.0)
    beat = bar // 4
    out = [0.0] * n
    for k in range(n):
        t = k / rate
        c = chords[(k // bar) % len(chords)]
        s = 0.0
        for f in c:
            for h, a in ((1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12)):
                s += a * math.sin(2 * math.pi * f * h * t)
        s += 1.2 * math.sin(2 * math.pi * c[0] / 2 * t)
        out[k] = s * 0.1
    for b0 in range(0, n, beat):
        for k in range(min(int(rate * 0.12), n - b0)):
            out[b0 + k] += (rng.random() * 2 - 1) * 0.6 * math.exp(-k / (rate * 0.02))
    return out


def rms(x):
    return math.sqrt(sum(v * v for v in x) / max(len(x), 1))


def si_sdr(got, want):
    gw = sum(g * w for g, w in zip(got, want))
    ww = sum(w * w for w in want) or 1e-30
    a = gw / ww
    t2 = sum((a * w) ** 2 for w in want)
    n2 = sum((g - a * w) ** 2 for g, w in zip(got, want)) or 1e-30
    return 10 * math.log10(t2 / n2)


# ------------------------------------------------------------------ the API


def token_of(args):
    if args.token:
        return args.token
    for p in (args.token_file, str(Path.home() / ".local/state/nextsycl/serve.json")):
        try:
            return json.loads(Path(p).read_text())["token"]
        except (OSError, KeyError, ValueError):
            pass
    return ""


class Door:
    def __init__(self, url, token, api):
        self.url, self.token, self.api = url.rstrip("/"), token, api

    def post(self, path, body, timeout):
        q = urllib.request.Request(f"{self.url}{path}", json.dumps(body).encode(),
                                   {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(q, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            return e.read()

    def rpc(self, method, body, timeout=3600):
        v = json.loads(self.post(f"/rpc/{method}", body, timeout))
        if not v.get("ok"):
            raise RuntimeError(f"{method}: {v.get('error', {}).get('code')}: {v.get('error', {}).get('message')}")
        return v["result"]

    def isolate(self, body):
        """The answer's JSON; an audio server asked for wav answers the voice's WAV itself: (None, its bytes)"""
        if self.api == "server":
            raw = self.post("/internal_api/audio/isolate", body, 3600)
            if raw[:4] == b"RIFF":
                return None, raw
            v = json.loads(raw)
            if "error" in v:
                raise RuntimeError(f"isolate: {v['error'].get('message')}")
            return v, None
        return self.rpc("audio.isolate", body), None

    def refused(self, body):
        """Whether the call is refused (the door: ok false; an audio server: an error body), and its words"""
        if self.api == "server":
            v = json.loads(self.post("/internal_api/audio/isolate", body, 600))
            return "error" in v, str(v.get("error"))
        v = json.loads(self.post("/rpc/audio.isolate", body, 600))
        return not v.get("ok"), str(v.get("error"))

    def file(self, url):
        """A file an answer linked: system.files.get through the door (in chunks), the server's own route directly"""
        name = url.rsplit("/", 1)[-1]
        if self.api == "server":
            with urllib.request.urlopen(f"{self.url}/internal_api/files/{name}", timeout=600) as r:
                return r.read()
        out, off = b"", 0
        while True:
            r = self.rpc("system.files.get", {"kind": "audio", "name": name, "offset": off})
            out += base64.b64decode(r["data_base64"])
            off += r["length"]
            if r["done"]:
                return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--token", default="")
    ap.add_argument("--speak-voice", default="ryan", help="the speech model's voice for the clean recording (default ryan)")
    ap.add_argument("--token-file", default="/var/lib/nextsycl/serve.json")
    ap.add_argument("--api", default="door", choices=("door", "server"), help="the front door's /rpc, or an audio server's own route")
    ap.add_argument("--voice", help="a WAV of clean speech (else --speak)")
    ap.add_argument("--speak", default="The lighthouse keeper climbed the stairs at dusk. Below him the harbour lights came on, one by one, "
                    "and the fishing boats turned for home before the storm.", help="the text the speech model says (door only)")
    ap.add_argument("--speech-model", default="", help="audio.speak's model (default: the door's choice)")
    ap.add_argument("--models", default="voice-isolator", help="comma-separated isolators (door: their ids; server: ignored)")
    ap.add_argument("--lookahead", default="", help="a realtime model's look-aheads to run, ms (e.g. 0,20,40; default: its own)")
    ap.add_argument("--snr", type=float, default=0.0, help="the voice's level over the music, dB")
    ap.add_argument("--min-gain", type=float, default=6.0, help="dB the voice (and the background) must gain over the recording")
    ap.add_argument("--rate", type=int, default=0, help="the answer's rate, Hz (audio.isolate's rate; default: the recording's)")
    ap.add_argument("--format", default="url", choices=("url", "wav"), help="audio.isolate's response_format")
    ap.add_argument("--out", default="isolate-out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    door = Door(args.url, token_of(args), args.api)

    if args.voice:
        rate, clean = read_wav(Path(args.voice).read_bytes())
    else:
        if args.api == "server":
            sys.exit("--api server needs --voice FILE (a clean speech WAV)")
        body = {"input": args.speak, "voice": args.speak_voice, "response_format": "url"}
        if args.speech_model:
            body["model"] = args.speech_model
        r = door.rpc("audio.speak", body)
        rate, clean = read_wav(door.file(r["data"][0]["url"]))
    clean = [v for v in clean]
    noise = music(len(clean), rate)
    g = rms(clean) / (rms(noise) * 10 ** (args.snr / 20))
    noise = [v * g for v in noise]
    mix = [a + b for a, b in zip(clean, noise)]
    peak = max(abs(v) for v in mix)
    if peak > 0.95:
        s = 0.95 / peak
        clean, noise, mix = [v * s for v in clean], [v * s for v in noise], [v * s for v in mix]
    wav = float_wav(mix, rate)
    (out / "mixture.wav").write_bytes(wav)
    (out / "clean.wav").write_bytes(float_wav(clean, rate))
    print(f"mixture: {len(mix) / rate:.2f} s at {rate} Hz, voice {args.snr:+.1f} dB over the music; recording SI-SDR {si_sdr(mix, clean):.2f} dB (voice), "
          f"{si_sdr(mix, noise):.2f} dB (music)")
    audio = base64.b64encode(wav).decode()
    runs = []
    for model in [m for m in args.models.split(",") if m]:
        las = [int(x) for x in args.lookahead.split(",") if x != ""] or [None]
        for la in las:
            runs.append((model, la))
    report, failed = [], False
    # a look-ahead other than 0, 20 or 40 ms: refused before any work
    bad = {"audio": audio, "lookahead_ms": 10}
    if args.api == "door":
        bad["model"] = runs[0][0] if runs else "voice-isolator"
    no, words = door.refused(bad)
    print(f"lookahead_ms 10: {'refused' if no else 'TAKEN'} ({words[:120]})")
    if not no:
        failed = True
    out_rate = args.rate or rate
    want_len = round(len(mix) * out_rate / rate)
    # what the answer is measured against: the recording and the clean voice at the answer's rate (resampled here)
    ref_mix, ref_clean, ref_noise = (mix, clean, noise) if out_rate == rate else (resample(mix, rate, out_rate), resample(clean, rate, out_rate), resample(noise, rate, out_rate))
    # voice + background against the recording through the isolator's own resampler (linear would differ by aliasing)
    sum_mix = ref_mix if out_rate == rate else resample_kaiser(mix, rate, out_rate)
    sum_tol, gain = (1e-5, args.min_gain) if out_rate == rate else (1e-4, args.min_gain - 1.0)
    for model, la in runs:
        body = {"audio": audio}
        if args.api == "door":
            body["model"] = model
        if la is not None:
            body["lookahead_ms"] = la
        if args.rate:
            body["rate"] = args.rate
        if args.format != "url":
            body["response_format"] = args.format
        t0 = time.time()
        r, inline = door.isolate(body)
        wall = time.time() - t0
        tag = f"{model}" + (f"-la{la}" if la is not None else "") + (f"-{args.rate}" if args.rate else "")
        checks = {}
        if r is None:
            # an audio server's wav: the voice alone, nothing kept to compare with
            (out / f"{tag}-voice.wav").write_bytes(inline)
            r_rate, v = read_wav(inline)
            checks["the WAV answered is the voice at the rate asked for and the recording's length"] = r_rate == out_rate and abs(len(v) - want_len) <= 1
            level = 20 * math.log10(rms(v) / max(rms(ref_clean), 1e-12))
            checks["the voice's level within 3 dB of the clean voice's"] = abs(level) <= 3.0
            ok = all(checks.values())
            failed |= not ok
            print(f"{tag}: the voice's WAV inline, level {level:+.2f} dB ({wall:.2f} s the call)")
            for k, c in checks.items():
                print(f"  {'ok  ' if c else 'FAIL'} {k}")
            report.append({"model": model, "lookahead_ms": la, "rate": out_rate, "level_db": level, "checks": checks, "ok": ok})
            continue
        files = {d["role"]: d for d in r["data"]}
        got = {}
        for role in ("voice", "background"):
            b = door.file(files[role]["url"])
            (out / f"{tag}-{role}.wav").write_bytes(b)
            fmt = struct.unpack("<HH", b[20:24])
            r_rate, v = read_wav(b)
            got[role] = v
            checks[f"{role} is a mono float WAV at {out_rate} Hz and the recording's length"] = (fmt == (3, 1) and r_rate == out_rate and abs(len(v) - want_len) <= 1)
            if role == "voice" and args.format == "wav":
                checks["the voice's WAV inline (b64_json) is the file its link serves"] = base64.b64decode(files[role].get("b64_json") or "") == b
        # the run's details: run through the door's /rpc, nextsycl from an audio server's own route
        checks["the answer says the rate of its files"] = (r.get("run") or r.get("nextsycl") or {}).get("rate") == out_rate
        v, bg = got["voice"], got["background"]
        n = min(len(v), len(bg), len(sum_mix))
        worst = max(abs(v[k] + bg[k] - sum_mix[k]) for k in range(n))
        checks[f"voice + background = the recording (<= {sum_tol:g})"] = worst <= sum_tol
        sv, sb = si_sdr(v[:n], ref_clean[:n]), si_sdr(bg[:n], ref_noise[:n])
        checks[f"the voice gains >= {gain} dB SI-SDR"] = sv - si_sdr(ref_mix[:n], ref_clean[:n]) >= gain
        checks[f"the background gains >= {gain} dB SI-SDR"] = sb - si_sdr(ref_mix[:n], ref_noise[:n]) >= gain
        level = 20 * math.log10(rms(v) / max(rms(ref_clean), 1e-12))
        checks["the voice's level within 3 dB of the clean voice's"] = abs(level) <= 3.0
        ok = all(checks.values())
        failed |= not ok
        n_ = r.get("run") or r.get("nextsycl") or {}
        print(f"{tag}: voice SI-SDR {sv:.2f} dB, background {sb:.2f} dB, level {level:+.2f} dB, sum error {worst:.2e}; "
              f"took {n_.get('took', 0):.2f} s ({wall:.2f} s the call) for {len(mix) / rate:.2f} s, look-ahead {n_.get('lookahead_ms')}")
        for k, c in checks.items():
            print(f"  {'ok  ' if c else 'FAIL'} {k}")
        report.append({"model": model, "lookahead_ms": la, "rate": out_rate, "voice_si_sdr": sv, "background_si_sdr": sb, "level_db": level, "sum_error": worst,
                       "took": n_.get("took"), "checks": checks, "ok": ok})
    (out / "report.json").write_text(json.dumps({"rate": rate, "seconds": len(mix) / rate, "snr": args.snr, "runs": report}, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
