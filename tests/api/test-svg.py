#!/usr/bin/env python3
"""Reference test: pictures redrawn as SVG (image.svg: Unlimited-SVG), through the front door's API alone.

Four pictures: three drawn by this script (pure Python, no packages) - a flow diagram (boxes, arrows, block-letter
labels), a logo with transparency (a ring, a triangle, a word, on a clear background: the model sees it on white), a
bar chart (axes, ticks, bars, figures) - and a photo (--photo FILE; else one rendered by the box's image model with
--render MODEL; else a drawn landscape with noise). Each is sent to image.svg (greedy for the drawings, --photo-temp
for the photo, as the model's README advises) with render: true, so the answer carries the SVG drawn on the server
(resvg). Checked:

- **valid**: the SVG parses as XML with an <svg> root (the server's valid / parse_error) and is closed;
- **drawn**: it has at least --min-elements drawing elements (path, rect, circle, ellipse, line, polygon, polyline,
  text);
- **no runaway**: the writing ended by itself (not at max_tokens) and no line repeats more than --max-repeats times
  in a row;
- **looks like the picture**: the drawing (the model draws the picture padded to a square, so the picture's own area
  of the drawing is compared) against the picture flattened on white - the correlation of their 32 x 32 grey
  thumbnails (layout) and the intersection of their colour histograms (4 x 4 x 4 bins) - at least --min-layout and
  --min-colour (the photo: --min-layout-photo, a photo redrawn in strokes is looser).

Then OpenAI's way (unless --no-chat): POST /v1/chat/completions with the logo as an image_url part, whole (the content an
SVG that parses, finish_reason stop) and streamed at temperature 0.3 (server-sent chunks to [DONE] that add up to an SVG).

    tests/api/test-svg.py                                       # unlimited-svg, :8000
    tests/api/test-svg.py --photo fox.png --only photo,logo
    tests/api/test-svg.py --url http://127.0.0.1:18000 --token e2etok --api door
    tests/api/test-svg.py --api server --url http://127.0.0.1:18086   # an image server directly (its POST /internal_api/svg)

Needs Python 3.9+ (no packages). Writes into --out: each picture, its SVG, the server's drawing of it, a side-by-side
sheet (picture | drawing), report.json. Exits 1 when a check fails.
"""

import argparse
import base64
import json
import math
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

# ------------------------------------------------------------------ PNG, by hand (8-bit, not interlaced)


def png_bytes(w, h, px, channels=3):
    ctype = {3: 2, 4: 6}[channels]
    stride = w * channels
    raw = b"".join(b"\x00" + bytes(px[y * stride:(y + 1) * stride]) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def read_png(data):
    """(width, height, channels, pixels) of an 8-bit grey, RGB or RGBA PNG"""
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    i, idat = 8, b""
    w = h = bpp = 0
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        t, d = data[i + 4:i + 8], data[i + 8:i + 8 + n]
        if t == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", d)
            assert depth == 8 and ctype in (0, 2, 4, 6) and inter == 0, f"PNG depth {depth} type {ctype} interlace {inter}"
            bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
        elif t == b"IDAT":
            idat += d
        i += 12 + n
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        if f == 1:
            for x in range(bpp, stride):
                line[x] = (line[x] + line[x - bpp]) & 255
        elif f == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif f == 3:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                line[x] = (line[x] + ((a + prev[x]) >> 1)) & 255
        elif f == 4:
            for x in range(stride):
                a = line[x - bpp] if x >= bpp else 0
                b, c = prev[x], prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, bpp, bytes(out)


def to_rgb_on_white(w, h, ch, px):
    """the README's flatten_alpha: alpha onto white; grey to RGB"""
    out = bytearray(w * h * 3)
    for i in range(w * h):
        if ch == 4:
            r, g, b, a = px[i * 4:i * 4 + 4]
            out[i * 3:i * 3 + 3] = bytes(((c * a + 255 * (255 - a) + 127) // 255) for c in (r, g, b))
        elif ch == 3:
            out[i * 3:i * 3 + 3] = px[i * 3:i * 3 + 3]
        elif ch == 2:
            v, a = px[i * 2:i * 2 + 2]
            out[i * 3:i * 3 + 3] = bytes([(v * a + 255 * (255 - a) + 127) // 255] * 3)
        else:
            out[i * 3:i * 3 + 3] = bytes([px[i]] * 3)
    return bytes(out)


# ------------------------------------------------------------------ drawing, by hand

FONT = {  # 5 x 7 block letters, rows top to bottom
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"], "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"], "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"], "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"], "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"], "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"], "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"], "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"], "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"], "X": ["10001", "01010", "00100", "00100", "00100", "01010", "10001"],
    "Y": ["10001", "01010", "00100", "00100", "00100", "00100", "00100"], "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "0": ["01110", "10011", "10101", "10101", "10101", "11001", "01110"], "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"], "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"], "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"], "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"], "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"], "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    " ": ["00000"] * 7,
}


class Canvas:
    def __init__(self, w, h, colour, channels=3):
        self.w, self.h, self.ch = w, h, channels
        self.px = bytearray(bytes(colour) * (w * h))

    def dot(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            k = (y * self.w + x) * self.ch
            self.px[k:k + self.ch] = bytes(c)

    def rect(self, x0, y0, x1, y1, c):
        row = bytes(c) * (x1 - x0)
        for y in range(max(y0, 0), min(y1, self.h)):
            k = (y * self.w + x0) * self.ch
            self.px[k:k + len(row)] = row

    def frame(self, x0, y0, x1, y1, t, c):
        self.rect(x0, y0, x1, y0 + t, c)
        self.rect(x0, y1 - t, x1, y1, c)
        self.rect(x0, y0, x0 + t, y1, c)
        self.rect(x1 - t, y0, x1, y1, c)

    def disc(self, cx, cy, r, c, r_in=0):
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                d = (x - cx) ** 2 + (y - cy) ** 2
                if r_in * r_in <= d <= r * r:
                    self.dot(x, y, c)

    def poly(self, pts, c):
        ys = [p[1] for p in pts]
        for y in range(int(min(ys)), int(max(ys)) + 1):
            xs = []
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                if (y0 <= y < y1) or (y1 <= y < y0):
                    xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
            xs.sort()
            for a, b in zip(xs[::2], xs[1::2]):
                for x in range(int(a), int(b) + 1):
                    self.dot(x, y, c)

    def line(self, x0, y0, x1, y1, t, c):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            self.rect(int(x - t / 2), int(y - t / 2), int(x + t / 2) + 1, int(y + t / 2) + 1, c)

    def text(self, s, x, y, scale, c, centre=True):
        width = len(s) * 6 * scale - scale
        x0 = x - width // 2 if centre else x
        for i, ch in enumerate(s.upper()):
            for r, bits in enumerate(FONT.get(ch, FONT[" "])):
                for k, bit in enumerate(bits):
                    if bit == "1":
                        self.rect(x0 + (i * 6 + k) * scale, y + r * scale, x0 + (i * 6 + k + 1) * scale, y + (r + 1) * scale, c)

    def png(self):
        return png_bytes(self.w, self.h, self.px, self.ch)


def diagram():
    c = Canvas(1200, 800, (255, 255, 255))
    for label, x, y in [("UPLOAD", 100, 100), ("ENCODE", 500, 100), ("DECODE", 900, 100), ("CHECK", 500, 450), ("DRAW", 900, 450)]:
        c.rect(x - 20, y, x + 200, y + 120, (220, 232, 255))
        c.frame(x - 20, y, x + 200, y + 120, 5, (30, 60, 140))
        c.text(label, x + 90, y + 46, 4, (20, 20, 60))

    def arrow(x0, y0, x1, y1):
        c.line(x0, y0, x1, y1, 5, (60, 60, 60))
        a = math.atan2(y1 - y0, x1 - x0)
        c.poly([(x1, y1), (x1 - 26 * math.cos(a - 0.4), y1 - 26 * math.sin(a - 0.4)), (x1 - 26 * math.cos(a + 0.4), y1 - 26 * math.sin(a + 0.4))], (60, 60, 60))

    arrow(300, 160, 475, 160)
    arrow(700, 160, 875, 160)
    arrow(1000, 220, 610, 445)
    arrow(700, 510, 875, 510)
    c.text("FIGURE 1 THE PIPELINE", 600, 700, 4, (0, 0, 0))
    return c.png()


def logo():
    c = Canvas(800, 800, (0, 0, 0, 0), channels=4)
    c.disc(400, 380, 300, (232, 76, 61, 255), r_in=180)
    c.poly([(400, 240), (530, 500), (270, 500)], (44, 62, 80, 255))
    c.text("NEXTSYCL", 400, 720, 7, (44, 62, 80, 255))
    return c.png()


def chart():
    c = Canvas(1000, 700, (255, 255, 255))
    c.text("TOKENS BY CARD", 500, 30, 5, (0, 0, 0))
    c.rect(120, 598, 920, 601, (0, 0, 0))
    c.rect(118, 100, 121, 600, (0, 0, 0))
    for i, (name, v, col) in enumerate([("B70", 410, (52, 152, 219)), ("B65", 330, (46, 204, 113)), ("CPU", 60, (231, 126, 34)), ("REF", 220, (155, 89, 182))]):
        x = 200 + i * 180
        c.rect(x, 600 - v, x + 110, 600, col)
        c.text(name, x + 55, 615, 4, (0, 0, 0))
        c.text(str(v), x + 55, 565 - v, 3, (0, 0, 0))
    for t in range(0, 501, 100):
        c.rect(108, 600 - t - 1, 120, 600 - t + 1, (0, 0, 0))
        c.text(str(t), 70, 600 - t - 10, 3, (0, 0, 0))
    return c.png()


def landscape(seed=7):
    """a photo-like picture with no download: sky, hills, a lake, a sun, noise"""
    rnd = random.Random(seed)
    w, h = 1024, 768
    c = Canvas(w, h, (0, 0, 0))
    for y in range(h):
        for x in range(w):
            if y < 300 + 60 * math.sin(x / 140.0) + 30 * math.sin(x / 37.0):
                t = y / 360
                base = (int(90 + 110 * t), int(150 + 70 * t), int(230 + 20 * t))
            elif y < 560:
                base = (int(40 + 30 * math.sin(x / 50.0)), int(110 + 40 * math.sin(y / 23.0)), 50)
            else:
                base = (40, int(90 + 20 * math.sin(x / 9.0 + y / 4.0)), int(150 + 30 * math.sin(x / 13.0)))
            n = rnd.randint(-14, 14)
            c.dot(x, y, tuple(max(0, min(255, v + n)) for v in base))
    c.disc(780, 130, 60, (250, 220, 120))
    return c.png()


# ------------------------------------------------------------------ comparing


def square_crop(w, h, side):
    """where the picture sits in the model's square of `side` (ImageOps.pad: aspect kept, centred)"""
    if w >= h:
        nw, nh = side, round(h / w * side)
    else:
        nw, nh = round(w / h * side), side
    return (side - nw) // 2, (side - nh) // 2, nw, nh


def thumb(w, h, rgb, box, n):
    """an n x n grey thumbnail and a 64-bin colour histogram of the box (x, y, bw, bh) of an RGB picture"""
    x0, y0, bw, bh = box
    grey, hist = [], [0] * 64
    for ty in range(n):
        for tx in range(n):
            acc, cnt = 0.0, 0
            for sy in range(3):
                for sx in range(3):
                    x = x0 + int((tx + (sx + 0.5) / 3) * bw / n)
                    y = y0 + int((ty + (sy + 0.5) / 3) * bh / n)
                    k = (min(y, h - 1) * w + min(x, w - 1)) * 3
                    r, g, b = rgb[k], rgb[k + 1], rgb[k + 2]
                    acc += 0.299 * r + 0.587 * g + 0.114 * b
                    hist[(r >> 6) * 16 + (g >> 6) * 4 + (b >> 6)] += 1
                    cnt += 1
            grey.append(acc / cnt)
    s = sum(hist)
    return grey, [v / s for v in hist]


def correlation(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def resize_nearest(w, h, rgb, nw, nh):
    out = bytearray(nw * nh * 3)
    for y in range(nh):
        sy = min(h - 1, y * h // nh)
        for x in range(nw):
            sx = min(w - 1, x * w // nw)
            out[(y * nw + x) * 3:(y * nw + x) * 3 + 3] = rgb[(sy * w + sx) * 3:(sy * w + sx) * 3 + 3]
    return bytes(out)


def sheet(pic, drawn, box):
    """picture | drawing (its picture area), side by side at 512 high"""
    (pw, ph, prgb), (dw, dh, drgb) = pic, drawn
    x0, y0, bw, bh = box
    crop = bytearray()
    for y in range(y0, y0 + bh):
        crop += drgb[(y * dw + x0) * 3:(y * dw + x0 + bw) * 3]
    H = 512
    W1, W2 = max(1, round(pw * H / ph)), max(1, round(bw * H / bh))
    a, b = resize_nearest(pw, ph, prgb, W1, H), resize_nearest(bw, bh, bytes(crop), W2, H)
    out = bytearray()
    for y in range(H):
        out += a[y * W1 * 3:(y + 1) * W1 * 3] + b"\x80\x80\x80" * 8 + b[y * W2 * 3:(y + 1) * W2 * 3]
    return png_bytes(W1 + 8 + W2, H, out)


# ------------------------------------------------------------------ the API


def token_from_disk():
    for p in ("/var/lib/nextsycl/serve.json", str(Path.home() / ".local/state/nextsycl/serve.json")):
        try:
            return json.loads(Path(p).read_text())["token"]
        except (OSError, KeyError, ValueError):
            pass
    return ""


def post(url, body, token, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url}: HTTP {e.code}: {e.read().decode(errors='replace')[:600]}")


def svg_of(args, token, png, temperature, name):
    body = {"image": "data:image/png;base64," + base64.b64encode(png).decode(), "temperature": temperature,
            "max_tokens": args.max_tokens, "seed": 1, "render": True, "render_size": 1024}
    if args.api == "door":
        body.update({"model": args.model, "label": f"test-svg-{name}-{int(time.time())}", "wait": True})
        r = post(f"{args.url}/rpc/image.svg", body, token, args.timeout)
        if r.get("error"):
            raise SystemExit(f"image.svg: {r['error']}")
        return r["result"]
    return post(f"{args.url}/internal_api/svg", body, token, args.timeout)


def chat_checks(args, token, failed):
    """OpenAI's way: POST /v1/chat/completions, the logo as an image_url part - whole, then streamed (SSE) at a
    temperature; the SVG is the assistant's content, and the streamed pieces add up to an SVG too"""
    from xml.etree import ElementTree
    url = "data:image/png;base64," + base64.b64encode(logo()).decode()
    msg = [{"role": "user", "content": [{"type": "text", "text": "Redraw this as SVG."}, {"type": "image_url", "image_url": {"url": url}}]}]
    out = {}
    # the front door's OpenAI route; an image server answers it only inside (its /internal_api/v1/chat/completions)
    chat = f"{args.url}/v1/chat/completions" if args.api == "door" else f"{args.url}/internal_api/v1/chat/completions"
    t0 = time.time()
    r = post(chat, {"model": args.model, "messages": msg, "max_tokens": 4000}, token, args.timeout)
    content = r["choices"][0]["message"]["content"]
    (args.out / "chat.svg").write_text(content)
    try:
        ElementTree.fromstring(content)
        parses = True
    except ElementTree.ParseError:
        parses = False
    out["whole"] = {"parses": parses, "finish_reason": r["choices"][0]["finish_reason"], "usage": r.get("usage"), "seconds": round(time.time() - t0, 1)}
    if not (parses and content.lstrip().startswith("<svg") and r["choices"][0]["finish_reason"] == "stop"):
        failed.append("chat: the whole answer is not a finished SVG")
    # streamed, sampled
    req = urllib.request.Request(chat, method="POST",
                                 data=json.dumps({"model": args.model, "messages": msg, "stream": True, "temperature": 0.3, "seed": 2, "max_tokens": 4000}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    pieces, finish, events, done = [], None, 0, False
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ev = json.loads(data)
            if "error" in ev:
                failed.append(f"chat stream: {ev['error']}")
                break
            events += 1
            ch = ev["choices"][0]
            pieces.append(ch["delta"].get("content") or "")
            finish = ch.get("finish_reason") or finish
    text = "".join(pieces)
    (args.out / "chat-stream.svg").write_text(text)
    out["stream"] = {"events": events, "finish_reason": finish, "chars": len(text), "done": done, "seconds": round(time.time() - t0, 1)}
    if not (done and events > 10 and "<svg" in text and "</svg>" in text):
        failed.append("chat: the stream did not carry an SVG to [DONE]")
    print(f"chat     whole: parses {parses}, {out['whole']['usage']}; stream: {events} chunks, {len(text)} characters, finish {finish}")
    return out


ELEMENTS = re.compile(r"<(path|rect|circle|ellipse|line|polygon|polyline|text)\b")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--token", default="")
    ap.add_argument("--api", choices=["door", "server"], default="door", help="door: the front door's image.svg; server: an image server's own POST /internal_api/svg")
    ap.add_argument("--model", default="unlimited-svg")
    ap.add_argument("--only", default="", help="comma-separated: diagram, logo, chart, photo")
    ap.add_argument("--photo", type=Path, help="the photo (PNG); else --render, else a drawn landscape")
    ap.add_argument("--render", default="", help="an image model id: the photo rendered by the box (image.generate)")
    ap.add_argument("--photo-temp", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--no-chat", action="store_true", help="skip the OpenAI check (POST /v1/chat/completions, whole and streamed)")
    ap.add_argument("--min-elements", type=int, default=3)
    ap.add_argument("--max-repeats", type=int, default=8)
    ap.add_argument("--min-layout", type=float, default=0.8)
    ap.add_argument("--min-layout-photo", type=float, default=0.6)
    ap.add_argument("--min-colour", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--out", type=Path, default=Path("test-svg-out"))
    args = ap.parse_args()
    token = args.token or token_from_disk()
    args.out.mkdir(parents=True, exist_ok=True)

    pictures = {"diagram": (diagram, 0.0), "logo": (logo, 0.0), "chart": (chart, 0.0), "photo": (None, args.photo_temp)}
    only = [x for x in args.only.split(",") if x] or list(pictures)
    report, failed = {}, []
    for name in only:
        make, temp = pictures[name]
        if name == "photo":
            if args.photo:
                png = args.photo.read_bytes()
            elif args.render:
                r = post(f"{args.url}/rpc/image.generate", {"model": args.render, "prompt": "a red fox in tall autumn grass at golden hour, photograph",
                                                           "size": "1024x1024", "seed": 7, "response_format": "b64_json", "wait": True}, token, args.timeout)
                png = base64.b64decode(r["result"]["data"][0]["b64_json"])
            else:
                png = landscape()
        else:
            png = make()
        (args.out / f"{name}.png").write_bytes(png)
        w, h, ch, px = read_png(png)
        rgb = to_rgb_on_white(w, h, ch, px)
        t0 = time.time()
        r = svg_of(args, token, png, temp, name)
        secs = time.time() - t0
        # the run details: the image server calls them "nextsycl", the front door "run"
        d, ns = r["data"][0], r.get("nextsycl") or r.get("run") or {}
        svg = d["svg"]
        (args.out / f"{name}.svg").write_text(svg)
        checks = {}
        checks["valid"] = bool(d.get("valid")) and bool(d.get("closed"))
        n_el = len(ELEMENTS.findall(svg))
        checks["drawn"] = n_el >= args.min_elements
        lines = [l.strip() for l in svg.splitlines() if l.strip()]
        run = best = 1
        for a, b in zip(lines, lines[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        checks["no_runaway"] = not d.get("truncated") and best <= args.max_repeats
        layout = colour = None
        if d.get("png"):
            drawn_png = base64.b64decode(d["png"])
            (args.out / f"{name}-drawn.png").write_bytes(drawn_png)
            dw, dh, dch, dpx = read_png(drawn_png)
            drgb = to_rgb_on_white(dw, dh, dch, dpx)
            box = square_crop(w, h, dw) if dw == dh else (0, 0, dw, dh)
            g1, h1 = thumb(w, h, rgb, (0, 0, w, h), 32)
            g2, h2 = thumb(dw, dh, drgb, box, 32)
            layout, colour = correlation(g1, g2), sum(min(a, b) for a, b in zip(h1, h2))
            (args.out / f"{name}-sheet.png").write_bytes(sheet((w, h, rgb), (dw, dh, drgb), box))
            checks["looks_like"] = layout >= (args.min_layout_photo if name == "photo" else args.min_layout) and colour >= args.min_colour
        else:
            checks["looks_like"] = False
        report[name] = {"size": [w, h], "temperature": temp, "tokens": d.get("tokens"), "elements": n_el, "longest_repeat": best,
                        "truncated": d.get("truncated"), "valid": d.get("valid"), "parse_error": d.get("parse_error"),
                        "layout": layout, "colour": colour, "seconds": round(secs, 1), "prompt_seconds": ns.get("prompt_seconds"),
                        "pp_tok_s": ns.get("pp_tok_s"), "tg_tok_s": ns.get("tok_s"), "checks": checks}
        bad = [k for k, v in checks.items() if not v]
        failed += [f"{name}: {k}" for k in bad]
        print(f"{name:8s} {w}x{h} T={temp}: {d.get('tokens')} tokens, {n_el} elements, valid {d.get('valid')}, "
              f"layout {layout if layout is None else round(layout, 3)}, colour {colour if colour is None else round(colour, 3)}, "
              f"pp {ns.get('pp_tok_s', 0):.0f} tok/s, tg {ns.get('tok_s', 0):.0f} tok/s, {secs:.1f} s - {'ok' if not bad else 'FAILED ' + ', '.join(bad)}")
    if not args.no_chat:
        report["chat"] = chat_checks(args, token, failed)
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    if failed:
        print("failed: " + "; ".join(failed))
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()
