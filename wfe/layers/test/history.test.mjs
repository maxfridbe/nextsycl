// The layers page's history grouping and answer parsing (pure, no DOM): ./build.sh --test
import test from "node:test";
import assert from "node:assert/strict";

const { groupRuns, splitAnswer, errorText, modelStem } = await import(new URL("../../build/layers/src/history.js", import.meta.url));

const M = "qwen-image-layered-q8";
const e = (stem, layer, extra = {}) => ({ kind: "layer", url: `/v1/images/files/${stem}-layer${layer}.png`, prompt: "a wolf", seed: 777, steps: 50, seconds: 168.5, width: 640, height: 640, layer, created: 100, ...extra });

test("groupRuns: layers sharing a file stem are one run, layers in order, newest run first", () => {
  const a = "100-2-1-aaaa-" + M, b = "200-2-2-bbbb-" + M;
  const runs = groupRuns([e(b, 3, { created: 200 }), e(b, 2, { created: 200 }), e(b, 1, { created: 200 }), e(b, 0, { created: 200 }), e(a, 1), e(a, 0)], M);
  assert.equal(runs.length, 2);
  assert.equal(runs[0].id, b);
  assert.deepEqual(runs[0].layers.map((l) => l.index), [0, 1, 2, 3]);
  assert.deepEqual(runs[1].layers.map((l) => l.index), [0, 1]);
  assert.equal(runs[1].caption, "a wolf");
  assert.equal(runs[1].seed, 777);
  assert.equal(runs[1].steps, 50);
  assert.equal(runs[1].seconds, 168.5);
});

test("groupRuns: only layer entries; other kinds and foreign files are left out", () => {
  const mine = "100-2-1-aaaa-" + M, other = "100-2-2-bbbb-z-image-turbo";
  const runs = groupRuns([e(mine, 0), e(other, 0), { kind: "cutout", url: "/v1/images/files/x-layer0.png" }, { kind: "layer" }, { kind: "layer", url: "/v1/images/files/odd.png" }, null], M);
  assert.deepEqual(runs.map((r) => r.id), [mine]);
  assert.equal(groupRuns([e(mine, 0), e(other, 0)]).length, 2);
});

test("groupRuns: a repeated layer is kept once, no history is no runs, the layer number falls back on the file name", () => {
  const a = "100-2-1-aaaa-" + M;
  assert.equal(groupRuns([e(a, 0), e(a, 0)], M)[0].layers.length, 1);
  assert.deepEqual(groupRuns([], M), []);
  assert.deepEqual(groupRuns(undefined, M), []);
  const { layer: _l, ...noLayer } = e(a, 2);
  assert.equal(groupRuns([noLayer], M)[0].layers[0].index, 2);
});

test("modelStem matches how the server writes a model into a file stem", () => {
  assert.equal(modelStem("qwen-image-layered-q8"), "qwen-image-layered-q8");
  assert.equal(modelStem("a.b c"), "a_b_c");
});

test("splitAnswer: the read-back is item 0 only when there is one more than the layers asked", () => {
  const d = ["r", "1", "2", "3", "4"];
  assert.deepEqual(splitAnswer({ data: d, layers: 4 }, 4), { readback: "r", layers: ["1", "2", "3", "4"] });
  assert.deepEqual(splitAnswer({ data: d.slice(1), layers: 4 }, 4), { readback: null, layers: ["1", "2", "3", "4"] });
  assert.equal(splitAnswer({ data: d.slice(1) }, 4).layers.length, 4);
  assert.deepEqual(splitAnswer({ data: [] }, 4), { readback: null, layers: [] });
});

test("errorText: the message, never [object Object] or empty", () => {
  assert.equal(errorText(new Error("boom")), "boom");
  assert.equal(errorText(new Error("")), "Error");
  assert.equal(errorText("text"), "text");
  assert.equal(errorText({ error: "x" }), '{"error":"x"}');
  assert.equal(errorText(undefined), "undefined");
});
