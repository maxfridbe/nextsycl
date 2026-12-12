// This page's request rules, run on the compiled modules: ./build.sh --test acestep (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/acestep/src/", import.meta.url);
const { body, canGo, emptyForm, tasksOf, taskOf, isBase, LYRIC_TAGS, LANGUAGES, HANDLED } = await import(new URL("request.js", root));

const opts = ["bpm", "key", "time-signature", "language", "task", "track", "source-lyrics", "edit-n-min", "edit-n-max", "edit-n-avg", "cover-strength", "cover-noise",
  "repaint-start", "repaint-end", "repaint-mode", "repaint-strength", "planner", "decode-chunk", "vae-sample", "shift", "dcw", "normalize"].map((name) => ({ name, value: "1", help: "" }));
const turbo = { model: "acestep-1.5", sources: true, defaults: { seconds: 30, max_seconds: 600, steps: 8, cfg: 1, rate: 48000, max_steps: 100, max_cfg: 20 }, options: opts };
const base = { ...turbo, model: "acestep-1.5-base", defaults: { ...turbo.defaults, steps: 50, cfg: 7 } };
const form = (o = {}) => ({ ...emptyForm(), prompt: " indie pop ", ...o });

test("the checkpoint is read from the defaults, not the card's id: the turbo has no guidance, the base has real guidance", () => {
  assert.equal(isBase(turbo), false);
  assert.equal(isBase(base), true);
  assert.deepEqual(tasksOf(turbo), ["text2music", "cover", "repaint", "edit"]);
  assert.deepEqual(tasksOf(base), ["lego", "cover", "repaint", "edit"]);
  // a task the checkpoint does not offer falls to its first
  assert.equal(taskOf(base, form({ task: "text2music" })), "lego");
  assert.equal(taskOf(turbo, form({ task: "lego" })), "text2music");
  // an engine without a recording input: a song from words alone
  assert.deepEqual(tasksOf({ ...turbo, sources: false }), ["text2music"]);
});

test("a song from words needs the caption; lyrics may be empty (an instrumental)", () => {
  assert.equal(canGo(turbo, emptyForm()), false);
  assert.equal(canGo(turbo, form()), true);
  assert.equal(canGo(null, form()), false);
});

test("text2music: caption as instructions, lyrics as input, the length; no recording, no task, no cfg on the turbo", () => {
  assert.deepEqual(body(turbo, form({ lyrics: "[Verse]\nla" })), { model: "acestep-1.5", instructions: "indie pop", input: "[Verse]\nla", seconds: 60, response_format: "url" });
  const b = body(turbo, form({ cfg: 4, steps: 8, seed: 3, options: { bpm: "96", key: "C major", "time-signature": "4", language: "en", planner: "0", shift: "2" } }));
  assert.equal("cfg" in b, false);
  assert.equal("steps" in b, false);
  assert.equal(b.seed, 3);
  assert.deepEqual(b.options, { bpm: "96", key: "C major", "time-signature": "4", language: "en", planner: "0", shift: "2" });
  assert.equal("audio" in b, false);
});

test("a song from words sends none of another task's options", () => {
  const b = body(turbo, form({ options: { bpm: "90", "cover-strength": "0.3", "repaint-start": "4", "source-lyrics": "x", track: "drums", "edit-n-min": "0.2" } }));
  assert.deepEqual(b.options, { bpm: "90" });
});

test("cover, repaint, edit need the recording; the song is as long as it (no seconds); each sends its own options", () => {
  const rec = "data:audio/wav;base64,AAAA";
  assert.equal(canGo(turbo, form({ task: "cover" })), false);
  assert.equal(canGo(turbo, form({ task: "cover", source: rec })), true);
  // a recording makes the caption optional
  assert.equal(canGo(turbo, { ...emptyForm(), task: "cover", source: rec }), true);
  const c = body(turbo, form({ task: "cover", source: rec, options: { "cover-strength": "0.7", "cover-noise": "0.2", planner: "0", "repaint-start": "3" } }));
  assert.equal(c.audio, rec);
  assert.equal("seconds" in c, false);
  assert.deepEqual(c.options, { task: "cover", "cover-strength": "0.7", "cover-noise": "0.2" });
  const r = body(turbo, form({ task: "repaint", source: rec, options: { "repaint-start": "4", "repaint-end": "9", "repaint-mode": "conservative", "repaint-strength": "0.4", "cover-noise": "1" } }));
  assert.deepEqual(r.options, { task: "repaint", "repaint-start": "4", "repaint-end": "9", "repaint-mode": "conservative", "repaint-strength": "0.4" });
  // an empty span is refused before the request
  assert.equal(canGo(turbo, form({ task: "repaint", source: rec, options: { "repaint-start": "9", "repaint-end": "4" } })), false);
  assert.equal(canGo(turbo, form({ task: "repaint", source: rec, options: { "repaint-start": "9", "repaint-end": "-1" } })), true);
});

test("edit needs the words the recording sings now; its schedule options go with it", () => {
  const rec = "data:audio/wav;base64,AAAA";
  assert.equal(canGo(turbo, form({ task: "edit", source: rec })), false);
  const f = form({ task: "edit", source: rec, lyrics: "new", options: { "source-lyrics": "old", "edit-n-min": "0.1", "edit-n-max": "0.8", "edit-n-avg": "2", "cover-strength": "0.2" } });
  assert.equal(canGo(turbo, f), true);
  const b = body(turbo, f);
  assert.equal(b.input, "new");
  assert.deepEqual(b.options, { task: "edit", "source-lyrics": "old", "edit-n-min": "0.1", "edit-n-max": "0.8", "edit-n-avg": "2" });
});

test("the base checkpoint: lego with a track and real guidance, no planner", () => {
  const rec = "data:audio/wav;base64,AAAA";
  const b = body(base, form({ task: "lego", source: rec, lyrics: "[Verse]\nla", cfg: 5, steps: 30, options: { track: "drums", planner: "1", "cover-strength": "0.2" } }));
  assert.equal(b.cfg, 5);
  assert.equal(b.steps, 30);
  assert.deepEqual(b.options, { task: "lego", track: "drums" });
  // a cfg equal to the model's own is not sent
  assert.equal("cfg" in body(base, form({ task: "lego", source: rec, cfg: 7 })), false);
  // a song from words alone is not the base's
  assert.equal("seconds" in body(base, form({ source: rec })), false);
});

test("options the engine does not list are never sent; the advanced ones always are", () => {
  const few = { ...turbo, options: [{ name: "bpm", value: "120", help: "" }] };
  assert.deepEqual(body(few, form({ options: { bpm: "100", key: "A minor", shift: "2" } })).options, { bpm: "100" });
  assert.equal(HANDLED.includes("shift"), false);
});

test("the tags and languages are the guide's and the engine's", () => {
  assert.deepEqual(LYRIC_TAGS.map((t) => t.tag), ["[Verse]", "[Pre-Chorus]", "[Chorus]", "[Bridge]", "[Outro]", "[Instrumental]"]);
  assert.ok(LYRIC_TAGS.every((t) => t.line));
  assert.equal(LANGUAGES.length, 50);
  assert.ok(!LANGUAGES.includes("unknown"));
});
