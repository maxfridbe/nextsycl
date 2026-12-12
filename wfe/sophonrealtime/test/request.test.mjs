// Sophon-Realtime's session rules, run on the compiled modules: ./build.sh --test sophonrealtime (node --test; no DOM).
import test from "node:test";
import assert from "node:assert/strict";

const root = new URL("../../build/", import.meta.url);
const { canStart, emptyForm, session, shownText, speakable, tagsOf, voiceOf } = await import(new URL("sophonrealtime/src/request.js", root));
const { sessionUpdate, textTurn, withoutTags, filledCard } = await import(new URL("kit/realtime.js", root));

const options = [{ name: "greedy", value: "0|1", help: "" }, { name: "clone", value: "xvector|icl", help: "" }, { name: "turn-checks", value: "0.2,0.35", help: "" }];
const rt = { input_rate: 16000, output_rate: 24000, frame_ms: 0, voices: ["chelsie", "brand"], clone: true, languages: ["en", "zh"], tools: true };
const events = ["[laughter]", "[breath]", "[sigh]", "[cough]", "[quick_breath]", "<laughter>...</laughter>", "<strong>...</strong>"];
const plain = { model: "sophon-realtime-32b-flash", realtime: rt, speech: { events: [] }, options };
const tags = { model: "sophon-realtime-32b-flash-tags", realtime: rt, speech: { events }, options };
const voices = [{ name: "ann", kind: "clone", seconds: 9, created: 0 }];

test("the tag legend comes from what the card says it performs, not its id", () => {
  assert.deepEqual(tagsOf(plain), []);
  assert.equal(tagsOf(tags).length, 7);
  assert.deepEqual(tagsOf({ model: "x" }), []);
});

test("a plain card's answer is shown without tags, the -tags card's as written", () => {
  const said = "Ha, <laughter>that is funny</laughter> [laughter] truly [sigh] fine.";
  assert.equal(shownText(plain, said), "Ha, that is funny truly fine.");
  assert.equal(shownText(tags, said), said);
});

test("the voice: a built-in one by default, a saved one when chosen and still there", () => {
  assert.equal(voiceOf(plain, emptyForm(), voices), "chelsie");
  assert.equal(voiceOf(plain, { ...emptyForm(), voice: "brand" }, voices), "brand");
  assert.equal(voiceOf(plain, { ...emptyForm(), voice: "ann" }, voices), "ann");
  assert.equal(voiceOf(plain, { ...emptyForm(), voice: "gone" }, voices), "chelsie");
  assert.deepEqual(speakable({ model: "x", realtime: { ...rt, clone: false } }, voices), [], "a model that does not clone speaks no saved voice");
});

test("nothing chosen is nothing sent", () => {
  const s = sessionUpdate(session(plain, emptyForm(), [], 48000));
  for (const k of ["instructions", "temperature", "max_response_output_tokens"]) assert.equal(k in s, false, k);
  for (const k of ["seed", "options", "card"]) assert.equal(k in s.nextsycl, false, k);
  assert.deepEqual(s.turn_detection, { type: "server_vad" });
  assert.equal(s.voice, "chelsie");
  assert.equal(s.nextsycl.language, "en");
});

test("the settings it takes: instructions, pause, answer length, temperature, seed, options", () => {
  const f = { ...emptyForm(), language: "zh", instructions: " Be brief. ", pause: 1.5, maxTokens: 300.7, temperature: 0.2, seed: 9, options: { greedy: "1", clone: "", bogus: "1" } };
  const s = sessionUpdate(session(plain, f, voices, 16000));
  assert.equal(s.instructions, "Be brief.");
  assert.equal(s.turn_detection.silence_duration_ms, 1500);
  assert.equal(s.max_response_output_tokens, 300);
  assert.equal(s.temperature, 0.2);
  assert.equal(s.nextsycl.seed, 9);
  assert.deepEqual(s.nextsycl.options, { greedy: "1" });
  assert.equal(s.nextsycl.language, "zh");
});

test("the pause is at least what the server holds (0.3 s)", () => {
  assert.equal(sessionUpdate(session(plain, { ...emptyForm(), pause: 0.1 }, [], 16000)).turn_detection.silence_duration_ms, 300);
});

test("it takes no character card (that is Haru's)", () => {
  assert.equal("card" in sessionUpdate(session(plain, emptyForm(), [], 16000)).nextsycl, false);
  assert.equal(filledCard({ persona: " ", name: "" }), null);
});

test("a typed turn is the item and the request to answer it", () => {
  const [item, ask] = textTurn("  hello  ");
  assert.equal(item.type, "conversation.item.create");
  assert.deepEqual(item.item.content, [{ type: "input_text", text: "hello" }]);
  assert.equal(ask.type, "response.create");
});

test("a model that converses can start; one that does not, cannot", () => {
  assert.equal(canStart(plain), true);
  assert.equal(canStart({ model: "x" }), false);
  assert.equal(withoutTags("a [x] b", [/\[x\]/g]), "a b");
});
