"""Synthetic smoke test for the private Drama 3 worker with --wfe on loopback."""
import base64
import io
import json
from pathlib import Path
import sys
from urllib import error, request
from urllib.parse import urlsplit
import wave

BASE = "http://127.0.0.1:18087"
SENTENCE = "The last lantern is still glowing."
DIALOGUE = "<|speaker:0|>Is that our train? <|speaker:1|>[laughs] That is a bicycle."


def get(path):
    with request.urlopen(BASE + path, timeout=30) as response:
        return response.read()


def speak(text, seconds, seed=42, **fields):
    body = dict(model="drama-3", input=text, seconds=seconds, seed=seed,
                response_format="wav")
    body.update(fields)
    req = request.Request(BASE + "/internal_api/v1/audio/speech",
                          json.dumps(body).encode(), {"Content-Type": "application/json"})
    with request.urlopen(req, timeout=300) as response:
        data = response.read()
    if body["response_format"] == "url":
        # The audio kit's here() maps a manager URL to the worker's own file route.
        path = urlsplit(json.loads(data)["data"][0]["url"]).path
        prefix = "/v1/audio/files/"
        name = path.removeprefix(prefix)
        assert path.startswith(prefix) and "/" not in name and name.endswith(".wav")
        data = get("/internal_api/files/" + name)
    with wave.open(io.BytesIO(data)) as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 44100)
        length = clip.getnframes() / 44100
        assert 0.1 < length <= seconds
        print(f"{text} (seed {seed}) {length:.3f} s", flush=True)
    return data


def check(out):
    info = json.loads(get("/internal_api/info"))
    assert info["arch"] == "drama-3" and info["defaults"]["rate"] == 44100
    assert info["speech"]["speakers"] == 16 and info["speech"]["clone_needs_text"]
    assert b"ui/s2pro/src/main.js" in get("/")
    assert b"Built with Fish Audio" in get("/ui/s2pro/src/components/App.js")
    out.mkdir(parents=True, exist_ok=True)
    sample = speak(SENTENCE, 6, response_format="url")
    (out / "lantern.wav").write_bytes(sample)
    ref = "data:audio/wav;base64," + base64.b64encode(sample).decode()
    try:
        speak("Good morning.", 3, ref_audio=ref)
    except error.HTTPError as exc:
        assert exc.code == 400 and b"transcript" in exc.read()
    else:
        raise AssertionError("accepted a reference without its transcript")
    (out / "reply.wav").write_bytes(speak("We should leave before sunrise.", 8,
                                          ref_audio=ref, ref_text=SENTENCE))
    (out / "dialogue.wav").write_bytes(speak(DIALOGUE, 12))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
