// The kit's pure logic, run on the compiled modules: ./build.sh --test (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/kit/", import.meta.url);
const { insertAtCursor } = await import(new URL("tags.js", root));
const { encodeWav } = await import(new URL("wav.js", root));
const { here } = await import(new URL("api.js", root));
const { fmtT, mss, pretty, clamp } = await import(new URL("fmt.js", root));

test("an inline tag lands at the caret with a space on each side", () => {
  // a blank on the far side already: not doubled
  const r = insertAtCursor("Hello there", 5, 5, "[sigh]");
  assert.equal(r.text, "Hello [sigh] there");
  assert.equal(r.text.slice(0, r.caret), "Hello [sigh]");
  // mid-word: a space each side
  assert.equal(insertAtCursor("abcd", 2, 2, "[x]").text, "ab [x] cd");
});

test("an inline tag at the end gets a trailing space, at the start none before it", () => {
  assert.equal(insertAtCursor("Hello", 5, 5, "(laugh)").text, "Hello (laugh) ");
  assert.equal(insertAtCursor("Hello", 0, 0, "(laugh)").text, "(laugh) Hello");
  assert.equal(insertAtCursor("", 0, 0, "[sigh]").text, "[sigh] ");
});

test("a selection is replaced by the tag", () => {
  const r = insertAtCursor("one two three", 4, 7, "[pause]");
  assert.equal(r.text, "one [pause] three");
});

test("a structure tag goes on a line of its own", () => {
  assert.equal(insertAtCursor("", 0, 0, "[verse]", true).text, "[verse]\n");
  assert.equal(insertAtCursor("la la", 5, 5, "[chorus]", true).text, "la la\n[chorus]\n");
  assert.equal(insertAtCursor("la la\n", 6, 6, "[bridge]", true).text, "la la\n[bridge]\n");
  // in the middle of a line: the rest of the text follows on the next line
  const r = insertAtCursor("ab\ncd", 3, 3, "[x]", true);
  assert.equal(r.text, "ab\n[x]\ncd");
  assert.equal(r.text.slice(r.caret), "cd");
});

test("a caret out of range is held inside the text", () => {
  assert.equal(insertAtCursor("ab", 99, 99, "[t]").text, "ab [t] ");
  assert.equal(insertAtCursor("ab", -3, -3, "[t]").text, "[t] ab");
});

test("a recording becomes a 16-bit mono WAV", () => {
  const buf = encodeWav([new Float32Array([0, 1, -1, 0.5])], 16000);
  const v = new DataView(buf);
  assert.equal(buf.byteLength, 44 + 8);
  assert.equal(String.fromCharCode(v.getUint8(0), v.getUint8(1), v.getUint8(2), v.getUint8(3)), "RIFF");
  assert.equal(v.getUint32(24, true), 16000);
  assert.equal(v.getInt16(46, true), 32767);
  assert.equal(v.getInt16(48, true), -32768);
});

test("links the server gives are made relative to the page", () => {
  assert.equal(here("/v1/audio/files/a.wav"), "internal_api/files/a.wav");
  assert.equal(here("http://x:8000/v1/audio/files/a.wav"), "internal_api/files/a.wav");
  assert.equal(here("/v1/audio/voices/ann.wav"), "internal_api/voices/ann.wav");
  assert.equal(here("data:audio/wav;base64,AA=="), "data:audio/wav;base64,AA==");
});

test("small formatting", () => {
  assert.equal(mss(75), "1:15");
  assert.equal(fmtT(4.26), "4.3s");
  assert.equal(fmtT(125), "2m 05s");
  assert.equal(pretty("uncle_fu"), "Uncle Fu");
  assert.equal(clamp(9, 1, 5), 5);
});

// the live conversation's session (kit/realtime.ts)
const { sessionUpdate, emptySession, textTurn, performedTags } = await import(new URL("realtime.js", root));

test("a session sends only what was set", () => {
  const s = sessionUpdate({ ...emptySession(), rate: 24000, language: "de" });
  assert.deepEqual(s.nextsycl, { input_sample_rate: 24000, language: "de" });
  assert.deepEqual(s.turn_detection, { type: "server_vad" });
  for (const k of ["voice", "instructions", "temperature", "max_response_output_tokens"]) assert.equal(k in s, false, k);
});

test("a typed turn is an item and a request to answer; the tags a card performs are its events", () => {
  assert.equal(textTurn(" hi ")[0].item.content[0].text, "hi");
  assert.deepEqual(performedTags(["[sigh]", " "]), ["[sigh]"]);
  assert.deepEqual(performedTags(undefined), []);
});

test("a long history shows a page at a time; show more adds the next page and repaints", async () => {
  const { More, setRepaint, showMore, shownCount } = await import(new URL("More.js", root));
  const { h } = await import(new URL("../vendor/snabbdom/h.js", root));
  let painted = 0;
  setRepaint(() => { painted++; });
  const items = Array.from({ length: 30 }, (_, i) => i);
  const each = (i) => h("div.song", {}, String(i));
  let v = More({ items, name: "t-history", step: 12, each });
  const songs = (n) => n.children.filter((c) => c.sel === "div.song").length;
  assert.equal(songs(v), 12);
  assert.ok(v.children.some((c) => c.sel === "div.more"), "a show-more row under a long list");
  showMore("t-history", 12);
  assert.equal(painted, 1);
  assert.equal(shownCount("t-history", 12), 24);
  v = More({ items, name: "t-history", step: 12, each });
  assert.equal(songs(v), 24);
  showMore("t-history", 12, 6);
  v = More({ items, name: "t-history", step: 12, each });
  assert.equal(songs(v), 30);
  assert.ok(!v.children.some((c) => c.sel === "div.more"), "no row once everything is shown");
  // a short list: everything, no row
  const short = More({ items: [1, 2], name: "t-short", step: 12, each });
  assert.equal(songs(short), 2);
  assert.ok(!short.children.some((c) => c.sel === "div.more"));
});
