#!/usr/bin/env python3
"""Reference test: pictures in a chat (a language model with a vision tower), through the front door's API.

Two pictures drawn here, none downloaded (pure Python, no packages): flat shapes on white (a red circle, a blue square,
a green triangle) and a sign that reads "OPEN". Each is sent the ways a client sends one:

- `/v1/chat/completions`, the picture as an OpenAI content part (`image_url` with a `data:` URL), whole and streamed;
- `/rpc/llm.chat`, the same body (not with --api server: an engine server has no /rpc);
- a second turn after the first answer, which must read only what is new (directive 1, prompt caching: the server's
  `timings.prompt_n` - the tokens it read - below `usage.prompt_tokens`), the picture still in the conversation.

Checks: the answers name what is in the pictures (the shapes' colours and kinds, the word on the sign, the triangle's
colour in the second turn), the second turn reused the first's prompt, and nothing failed. Exits 1 when a check fails.

    tests/api/test-vision-chat.py --model minimax-m3.1-flash-iq1m
    tests/api/test-vision-chat.py --model qwen3.8-27b-q4 --picture cat.jpg --expect cat
    tests/api/test-vision-chat.py --api server --url http://127.0.0.1:8095     # an engine server (nextsycl llm serve), no token

--api server talks to one engine server directly (its own /v1/chat/completions, no token): a build that is not the
box's yet. Needs Python 3.9+ (no packages). Writes the pictures and report.json into --out.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

# ------------------------------------------------------------------ PNG, by hand (8-bit RGB, not interlaced)


def png_bytes(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb[y * w * 3:(y + 1) * w * 3]) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


def canvas(w, h, colour):
    return bytearray(bytes(colour) * (w * h))


def put(img, w, x, y, c):
    k = (y * w + x) * 3
    img[k:k + 3] = bytes(c)


def shapes(w=672, h=672):
    """a red circle at the left, a blue square at the right and a green triangle below them, on white"""
    img = canvas(w, h, (255, 255, 255))
    cx, cy, r = int(w * 0.28), int(h * 0.32), int(w * 0.17)
    for y in range(cy - r, cy + r):
        for x in range(cx - r, cx + r):
            if (x - cx) ** 2 + (y - cy) ** 2 < r * r:
                put(img, w, x, y, (220, 30, 40))
    for y in range(int(h * 0.16), int(h * 0.48)):
        for x in range(int(w * 0.56), int(w * 0.88)):
            put(img, w, x, y, (30, 70, 210))
    top, base = int(h * 0.58), int(h * 0.92)
    for y in range(top, base):
        half = (y - top) / (base - top) * w * 0.2
        for x in range(int(w / 2 - half), int(w / 2 + half)):
            put(img, w, x, y, (40, 170, 70))
    return w, h, img


FONT = {  # 5 x 7
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
}


def sign(w=896, h=504, word="OPEN"):
    """yellow block letters reading OPEN on a dark navy board"""
    img = canvas(w, h, (20, 30, 70))
    s = 18
    total = len(word) * 6 * s - s
    x0, y0 = (w - total) // 2, (h - 7 * s) // 2
    for i, ch in enumerate(word):
        for r, bits in enumerate(FONT[ch]):
            for c, bit in enumerate(bits):
                if bit == "1":
                    for y in range(y0 + r * s, y0 + (r + 1) * s):
                        for x in range(x0 + (i * 6 + c) * s, x0 + (i * 6 + c + 1) * s):
                            put(img, w, x, y, (250, 200, 30))
    return w, h, img


# ------------------------------------------------------------------ the API


class Api:
    def __init__(self, url, token, model, server):
        self.url, self.token, self.model, self.server = url.rstrip("/"), token, model, server

    def _post(self, path, body, timeout):
        h = {"Content-Type": "application/json"}
        if self.token and not self.server:
            h["Authorization"] = f"Bearer {self.token}"
        if self.model:
            body = dict(body, model=self.model)
        return urllib.request.urlopen(urllib.request.Request(f"{self.url}{path}", json.dumps(body).encode(), h), timeout=timeout)

    def chat(self, body, timeout=3600):
        """/v1/chat/completions, whole: (the answer's text, the response)"""
        v = json.load(self._post("/v1/chat/completions", dict(body, stream=False), timeout))
        return v["choices"][0]["message"].get("content") or "", v

    def chat_stream(self, body, timeout=3600):
        """/v1/chat/completions, streamed (server-sent events): the answer's text, the chunks it came in"""
        r = self._post("/v1/chat/completions", dict(body, stream=True), timeout)
        text, chunks = "", 0
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            v = json.loads(line[6:])
            for c in v.get("choices", []):
                d = c.get("delta", {}).get("content")
                if d:
                    text += d
                    chunks += 1
        return text, chunks

    def rpc_chat(self, body, timeout=3600):
        """/rpc/llm.chat: the answer's text"""
        v = json.load(self._post("/rpc/llm.chat", body, timeout))
        if not v.get("ok"):
            raise RuntimeError(f"llm.chat: {v.get('error', {}).get('code')}: {v.get('error', {}).get('message')}")
        r = v["result"]
        if isinstance(r, dict) and r.get("choices"):
            return r["choices"][0]["message"].get("content") or ""
        return r.get("content", "") if isinstance(r, dict) else str(r)


def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


def turn(png, question):
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(png)}}, {"type": "text", "text": question}]}


def has(text, *words):
    t = text.lower()
    return all(w.lower() in t for w in words)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--token")
    ap.add_argument("--token-file", default="/var/lib/nextsycl/serve.json")
    ap.add_argument("--model", help="a chat model that reads pictures (its card has a vision file); --api server: optional")
    ap.add_argument("--api", choices=["door", "server"], default="door")
    ap.add_argument("--picture", help="one more picture of your own (PNG, JPEG, WebP)")
    ap.add_argument("--expect", default="", help="with --picture: words its description must contain (comma-separated)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", default="vision-chat-out")
    args = ap.parse_args()
    server = args.api == "server"
    token = args.token
    if not server and not token:
        try:
            token = json.load(open(args.token_file))["token"]
        except OSError:
            sys.exit(f"no token: --token, or a readable {args.token_file}")
    if not server and not args.model:
        sys.exit("--model: a chat model that reads pictures")
    api = Api(args.url, token, args.model, server)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pics = {"shapes": png_bytes(*shapes()), "sign": png_bytes(*sign())}
    for k, v in pics.items():
        (out / f"{k}.png").write_bytes(v)
    base = {"max_tokens": args.max_tokens, "temperature": 0}
    failed, report = [], {}

    def run(name, f):
        t0 = time.time()
        try:
            r = f()
        except Exception as x:  # noqa: BLE001 - a test reports every failure and goes on
            failed.append(f"{name}: {x}")
            print(f"[{name}] FAILED: {x}")
            return None
        dt = time.time() - t0
        print(f"[{name}] {dt:.1f} s: {(r[0] if isinstance(r, tuple) else r)!r}"[:600])
        report[name] = {"seconds": round(dt, 2), "answer": r[0] if isinstance(r, tuple) else r}
        return r

    q1 = "What shapes are in this picture, and what colour is each? Answer in one sentence."
    r = run("shapes /v1/chat/completions", lambda: api.chat(dict(base, messages=[turn(pics["shapes"], q1)])))
    if r is not None:
        text, resp = r
        if not (has(text, "red") and has(text, "blue") and has(text, "circle")):
            failed.append(f"shapes: the answer does not name the red circle and the blue shape: {text!r}")
        # the second turn: the first answer kept, a new question; only what is new is read
        msgs = [turn(pics["shapes"], q1), {"role": "assistant", "content": text}, {"role": "user", "content": "What colour is the triangle? One word."}]
        r2 = run("second turn (prompt cache)", lambda: api.chat(dict(base, messages=msgs)))
        if r2 is not None:
            t2, v2 = r2
            n, read = v2.get("usage", {}).get("prompt_tokens", 0), v2.get("timings", {}).get("prompt_n")
            report["second turn (prompt cache)"].update({"prompt_tokens": n, "read": read})
            print(f"[second turn] {n} prompt tokens, {read} read")
            if read is None or not read < n - 16:
                failed.append(f"second turn: {read} of {n} prompt tokens read - the first turn's prompt (and its picture) was not reused")
            if not has(t2, "green"):
                failed.append(f"second turn: the triangle is not green in {t2!r}")
    r = run("sign /v1/chat/completions streamed", lambda: api.chat_stream(dict(base, messages=[turn(pics["sign"], "What does the sign say? Answer with the word only.")])))
    if r is not None:
        text, chunks = r
        if "OPEN" not in text.upper() or chunks < 1:
            failed.append(f"sign: the answer does not read OPEN ({chunks} chunks): {text!r}")
    if not server:
        r = run("shapes /rpc/llm.chat", lambda: api.rpc_chat(dict(base, messages=[turn(pics["shapes"], "Name the colour of the circle in one word.")])))
        if r is not None and not has(r, "red"):
            failed.append(f"llm.chat: the circle is not red in {r!r}")
    if args.picture:
        png = Path(args.picture).read_bytes()
        r = run("your picture", lambda: api.chat(dict(base, max_tokens=max(args.max_tokens, 200), messages=[turn(png, "Describe this picture in two sentences.")])))
        if r is not None:
            for w in [w.strip() for w in args.expect.split(",") if w.strip()]:
                if not has(r[0], w):
                    failed.append(f"your picture: {w!r} not in {r[0]!r}")
    report["failed"] = failed
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("\n" + ("PASS" if not failed else "FAIL:\n  " + "\n  ".join(failed)))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
