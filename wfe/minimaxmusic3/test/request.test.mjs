// This page's request rules, run on the compiled modules: ./build.sh --test minimaxmusic3 (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/minimaxmusic3/src/", import.meta.url);
const { body, canGo, emptyForm, LYRIC_TAGS, LENGTHS } = await import(new URL("request.js", root));

const info = { model: "minimax-music3", defaults: { seconds: 60, max_seconds: 360, steps: 30, cfg: 1.7, rate: 44100, max_steps: 100, max_cfg: 20 }, options: [] };
const form = (o = {}) => ({ ...emptyForm(), prompt: " a folk song ", ...o });

test("the description is required; the lyrics are not (an instrumental)", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  assert.equal(canGo(null, form()), false);
});

test("description goes as instructions, lyrics as input; steps and cfg only when they differ from the model's own", () => {
  assert.deepEqual(body(info, form({ lyrics: "[verse]\nla" })), { model: "minimax-music3", instructions: "a folk song", input: "[verse]\nla", seconds: 60, response_format: "url" });
  const b = body(info, form({ steps: 30, cfg: 1.7, seed: 4 }));
  assert.equal("steps" in b, false);
  assert.equal("cfg" in b, false);
  assert.equal(b.seed, 4);
  const c = body(info, form({ steps: 12, cfg: 2.5 }));
  assert.equal(c.steps, 12);
  assert.equal(c.cfg, 2.5);
});

test("no voice, language or recording is ever sent: the model has none", () => {
  const b = body(info, form({ lyrics: "x" }));
  for (const k of ["voice", "language", "ref_audio", "ref_text"]) assert.equal(k in b, false);
});

test("its load-time options are no request's: none is sent", () => {
  const withLoad = { ...info, options: [{ name: "int8", value: "0|1", help: "" }] };
  // the server does not list load-time options in info; one set anyway is sent only if listed, so nothing here
  assert.equal("options" in body(info, form({ options: { int8: "1" } })), false);
  assert.deepEqual(body(withLoad, form({ options: { int8: "1" } })).options, { int8: "1" });
});

test("the structure tags are the model's, each on a line of its own", () => {
  assert.deepEqual(LYRIC_TAGS.map((t) => t.tag), ["[intro]", "[verse]", "[pre-chorus]", "[chorus]", "[bridge]", "[instrumental]", "[solo]", "[outro]"]);
  assert.ok(LYRIC_TAGS.every((t) => t.line));
  assert.ok(LENGTHS.every(([, s]) => s <= 360));
});
