// This page's request rules, run on the compiled modules: ./build.sh --test yue2 (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/yue2/src/", import.meta.url);
const { body, canGo, emptyForm, canCover, covering, cotOf, LYRIC_TAGS, SCORE_TOKENS } = await import(new URL("request.js", root));

const opts = ["cot", "abc", "sing-lead", "instrumental", "score-tokens", "score-only"].map((name) => ({ name, value: "x", help: "" }));
const info = { model: "yue2-3b-q8", sources: true, defaults: { seconds: 360, max_seconds: 600, steps: 32, cfg: 1, rate: 48000, max_steps: 100, max_cfg: 20 }, options: opts };
const form = (o = {}) => ({ ...emptyForm(), prompt: " Indie folk ", ...o });
const rec = "data:audio/wav;base64,AAAA";

test("the style is required (also for a cover); the lyrics are not", () => {
  assert.equal(canGo(info, emptyForm()), false);
  assert.equal(canGo(info, form()), true);
  assert.equal(canGo(info, { ...emptyForm(), source: rec }), false);
  assert.equal(canGo(null, form()), false);
});

test("a song: style as instructions, lyrics as input, the most it may run; steps and cfg only when they differ from the model's own", () => {
  assert.deepEqual(body(info, form({ lyrics: "[Intro]\n\n[Verse]\nla" })), { model: "yue2-3b-q8", instructions: "Indie folk", input: "[Intro]\n\n[Verse]\nla", seconds: 360, response_format: "url" });
  const b = body(info, form({ steps: 32, cfg: 1, seed: 7, seconds: 120 }));
  assert.equal("steps" in b, false);
  assert.equal("cfg" in b, false);
  assert.equal(b.seed, 7);
  assert.equal(b.seconds, 120);
  const c = body(info, form({ steps: 16, cfg: 1.2 }));
  assert.equal(c.steps, 16);
  assert.equal(c.cfg, 1.2);
});

test("no voice, language or reference is ever sent: YuE2 has none", () => {
  const b = body(info, form({ lyrics: "x" }));
  for (const k of ["voice", "language", "ref_audio", "ref_text", "audio"]) assert.equal(k in b, false);
});

test("cot, a score to sing over and the score budget travel as options; the cover's own never without a recording", () => {
  const b = body(info, form({ cot: "melody", abc: " X:1\nK:C ", scoreTokens: 8000, instrumental: true, scoreOnly: true, singLead: "0" }));
  assert.deepEqual(b.options, { cot: "melody", abc: "X:1\nK:C", "score-tokens": "8000" });
  assert.equal(cotOf(info, form({ cot: "off" })), "off");
  // cot off draws no score to sing over: no abc with it
  assert.equal("abc" in (body(info, form({ cot: "off", abc: "X:1" })).options ?? {}), false);
  assert.equal(canGo(info, form({ cot: "off", abc: "X:1" })), false);
  assert.ok(SCORE_TOKENS[0] === 32 && SCORE_TOKENS[1] === 12288);
});

test("a cover: the recording goes as audio; its score is its own, so no abc; cot off is never sent with it", () => {
  assert.equal(canCover(info), true);
  assert.equal(canCover({ ...info, sources: false }), false);
  assert.equal(covering({ ...info, sources: false }, form({ source: rec })), false);
  const f = form({ source: rec, lyrics: "[Verse]\nla", cot: "off", abc: "X:1", singLead: "0", scoreTokens: null });
  assert.equal(canGo(info, f), false, "a recording and a score: one or the other");
  const g = { ...f, abc: "" };
  assert.equal(canGo(info, g), true);
  const b = body(info, g);
  assert.equal(b.audio, rec);
  assert.deepEqual(b.options, { "sing-lead": "0" });
  assert.equal(b.input, "[Verse]\nla");
  // a recording the engine cannot take is not sent
  assert.equal("audio" in body({ ...info, sources: false }, g), false);
});

test("an instrumental cover is played: no lyrics sent, no sing-lead; score only comes back with the score and no song", () => {
  const b = body(info, form({ source: rec, lyrics: "ignored", instrumental: true, singLead: "0" }));
  assert.equal("input" in b, false);
  assert.deepEqual(b.options, { instrumental: "true" });
  assert.deepEqual(body(info, form({ source: rec, scoreOnly: true, cot: "full" })).options, { cot: "full", "score-only": "true" });
});

test("the section tags are the guide's, each on a line of its own", () => {
  assert.deepEqual(LYRIC_TAGS.map((t) => t.tag), ["[Intro]", "[Verse]", "[Pre-Chorus]", "[Chorus]", "[Bridge]", "[Interlude]", "[Outro]"]);
  assert.ok(LYRIC_TAGS.every((t) => t.line));
});
