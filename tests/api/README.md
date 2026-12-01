# API reference tests

These are the top layer of the platform's tests; `tests/run.sh --help` lists the layers below them (unit, architecture,
and the front door end to end, all without a GPU).

Scripts that use a running front door (`nextsycl serve`, :8000) the way a client would: only its API, with the
bearer token. Each is a worked example of a whole job and a test of it: it checks what it made and exits 1 when a
check fails. They need Python 3.9+ (no packages) and, where they say so, ffmpeg (or poppler's pdftoppm / pdftotext for test-ocr.py).

| Script | What it makes | Through | Time on a B70 |
|---|---|---|---|
| `kaiju_lighthouse.py` | a 30 s film with sound: a painted lighthouse (or `--picture`) knocked over by a kaiju rising from the sea, in the painting's style - three clips at 768x768 (each carrying on the last: its last 22 frames and their sound), upscaled to 1536x1536, joined here with ffmpeg (sound to -18 LUFS, 1.5 s fade) | `image.generate`, `system.unload`, `video.upload`, `video.generate`, `video.timeline`, `video.status`, `video.jobs.get`, `GET /v1/video/files/<file>` | ~30 min (each later clip ~9.5 min on Q6_K, 12 steps); `--quick` ~4 min |
| `scene_boundaries.py` | the atlas of cuts: a clip A, then every kind of boundary (the same shot goes on, the same speaker, a new speaker, a new place, a match cut, an effect, a loop, motion transfer, a voice-over, a restyle, a fix) made each way the model offers, with a contact sheet per clip and report.json; `--only S1,S3`, `--list` | `image.generate`, `audio.speak`, `video.upload`, `video.generate` (INT8 and REF2VA), `video.timeline`, `GET /v1/video/files/<file>` | ~25 min at 384x384 (25 clips) |
| `test-ocr.py` | OCR of three public sample high-school transcripts (cairn.edu, wtamu.edu, hslda.org), each PDF rendered here to pictures (pdftoppm) and only the pictures sent; checks the text against the PDF's own text layer (word recall, order and spacing ignored), a list of facts each must contain, and that no line loops; `--only`, `--model`, `--prompt` (default: the model's own), `--api openai` (an OpenAI-style server: llama-server) | `image.ocr` | ~40 s (Q8_0, the three) |
| `test-svg.py` | four pictures redrawn as SVG by Unlimited-SVG: a flow diagram, a logo with transparency and a bar chart drawn by the script (pure Python), and a photo (`--photo FILE`, else `--render MODEL` makes one, else a drawn landscape); each through image.svg with `render: true`, then the logo through `/v1/chat/completions` (whole and streamed); checks the SVG is valid XML and closed, has drawing elements, ended by itself with no run of repeated lines, and looks like the picture (32 x 32 grey layout correlation, colour-histogram intersection over the picture's area of the drawing); a side-by-side sheet each; `--api server` an image server's own POST /internal_api/svg directly | `image.svg`, `/v1/chat/completions` | ~1.5 min (B65; the photo at temperature 0.6 ~12K tokens) |
| `test-describe.py` | a picture to its prompt and back: five pictures made here (three drawn by the script - shapes, a barn, a sign reading OPEN - and two rendered by the box's image model from fixed prompts), each described for the target (`--target`), drawn again (`--draw`) at the suggested size, and compared with the original (colour-histogram intersection, 16 x 16 layout correlation, an optional vision-model judge 0-10) against the baseline of other pictures' copies; `--speed 512,1024,2048` the describe's pp / tg by picture size; `--describe-cli` / `--gen-url` for a build that is not the box's | `image.describe`, `image.generate` | ~2 min (B70 + B65, Z-Image-Turbo) |
| `harbour_dialogue.py` | a short scene of two people talking across cuts (establishing shot, four lines, a walk away): each person's picture and voice as Ref2VA references on every clip, one speaker a shot, lines sized to the clip, plain cuts; checks each person's pitch against their voice reference; `--voices sample\|lines\|design`, `--quick` | `image.generate`, `audio.speak`, `video.upload`, `video.generate`, `video.timeline`, `GET /v1/video/files/<file>` | ~25 min (768x576, 12 steps, upscale 1.5); `--quick` ~6 min |
| `trope_scenes.py` | two film tropes of 3 clips each (T14 the mystery object: find, macro, reaction; T30 the farewell at the station: shot, reverse shot, the train leaving), pictures and voices as Ref2VA references; measured checks (size, length, sound, pitch) plus a vision-model judge (default `qwen3.8-27b-q4`) scoring each consistency dimension 1-5 from frames, with the frames kept for review; `--only T14,T30`, `--quick`, `--no-judge` | `image.generate`, `audio.speak`, `video.upload`, `video.generate`, `/v1/chat/completions`, `GET /v1/video/files/<file>` | ~30 min a trope (768x576, 12 steps, upscale 1.5); `--quick` ~10 min |

```sh
tests/api/kaiju_lighthouse.py --quick                       # the smoke run
tests/api/kaiju_lighthouse.py --picture lighthouse.png      # the film, from your own painting
tests/api/kaiju_lighthouse.py --url http://box:8000 --token ns-...
```

The token is `--token`, else the server's `serve.json` on the same machine (the page's API tab shows it).
Each run is its own video project (`kaiju-lighthouse <time>`), so it can be watched in the studio and run again.
