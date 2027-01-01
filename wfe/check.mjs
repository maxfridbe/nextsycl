// The web front end's smoke test (H3's check.mjs, for nextsycl's apps): against a running server (NS_WFE, default
// http://localhost:8086 - the image page; an audio server's page works the same), fetch the page and every ES module
// it imports, check that each parses, then render the app headlessly from a made-up state - App() must build a vnode
// tree with its panels, no DOM needed until patch().
import { mkdir, writeFile, rm } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";

const base = process.env.NS_WFE || "http://localhost:8086";
const root = process.env.NS_WFE_ROOT || "/tmp/nswfecheck";
await rm(root, { recursive: true, force: true });
await mkdir(root, { recursive: true });
await writeFile(join(root, "package.json"), '{"type":"module"}');

const page = await (await fetch(base + "/")).text();
if (page.includes("__CSS__")) throw new Error("the page's stylesheet was not inlined");
// the page's paths are relative (it is also served under /open/<id>/): the module's own, from the root
const entry = "/" + /src="([^"]+)"/.exec(page.slice(page.indexOf("<script")))[1].replace(/^\.?\//, "");
const seen = new Set();
const norm = (dir, spec) => {
  const out = [];
  for (const p of (dir + "/" + spec).split("/")) { if (p === "..") out.pop(); else if (p !== "." && p !== "") out.push(p); }
  return "/" + out.join("/");
};
async function walk(path) {
  if (seen.has(path)) return;
  seen.add(path);
  const r = await fetch(base + path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  const src = await r.text();
  const file = join(root, path.replace(/^\/ui\//, ""));
  await mkdir(dirname(file), { recursive: true });
  await writeFile(file, src);
  const dir = path.slice(0, path.lastIndexOf("/"));
  for (const m of src.matchAll(/from\s+"([^"]+)"/g)) if (m[1].startsWith(".")) await walk(norm(dir, m[1]));
}
await walk(entry);
console.log(`${seen.size} modules fetched`);
let bad = 0;
for (const p of seen) {
  try { execFileSync(process.execPath, ["--check", join(root, p.replace(/^\/ui\//, ""))], { stdio: "pipe" }); }
  catch (e) { bad++; console.log("PARSE FAIL", p, String(e.stderr).split("\n")[2] ?? ""); }
}
console.log(bad ? `${bad} modules failed to parse` : "all modules parse as ES modules");

const OWN = {
  jeveration: {"present": ["512 \u00d7 512", "seed"], "absent": ["also a negative", "LoRAs", "an edit", "strength", "sampler", "schedule", "shift", "transparent", "guidance (cfg)", "native"], "edit": false, "loras": false, "family": "natural", "native": false, "negative": false},
  janus: {"present": ["guidance (cfg)", "384 \u00d7 384"], "absent": ["also a negative", "LoRAs", "an edit", "strength", "sampler", "schedule", "shift", "transparent", "native"], "edit": false, "loras": false, "family": "natural", "native": false, "negative": false},
  mingimage: {"present": ["guidance (cfg)", "trained at", "1024x1024", "2048x2048", "16:9"], "absent": ["also a negative", "LoRAs", "an edit", "strength", "sampler", "schedule", "shift", "transparent", "start-sigma", "native"], "edit": false, "loras": false, "family": "ming-image", "native": false, "negative": false},
  mossimage: {"present": ["negative prompt", "guidance (cfg)", "shift", "LoRAs", "steps", "also a negative prompt", "1:8"], "absent": ["an edit", "strength", "sampler", "schedule", "transparent", "magic", "start-sigma", "native"], "edit": false, "loras": true, "family": "moss-image", "native": false, "negative": true},
  ph3image: {"present": ["Pictures", "LoRAs", "8 (fixed)", "picture 1", "trained at"], "absent": ["strength", "start-sigma", "min-area", "shift", "negative", "sampler", "schedule", "transparent", "guidance (cfg)", "(changed)"], "edit": true, "strength": false, "loras": true, "family": "h3", "native": true, "negative": false},
  minimaxh3: {"present": ["strength", "start-sigma", "min-area", "LoRAs", "Pictures", "shift", "picture 1 (changed)"], "absent": ["negative", "sampler", "schedule", "transparent", "guidance (cfg)", "magic", "native"], "edit": true, "strength": true, "loras": true, "family": "h3", "native": false, "negative": false},
};
globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { getElementById: () => null, baseURI: "http://localhost/" };
// the app the page loads: /ui/<app>/src/main.js
const app = entry.split("/")[2];
const { App } = await import(join(root, `${app}/src/components/App.js`));
const stateModule = await import(join(root, `${app}/src/state.js`));
// a page built on the kit (wfe/kit, docs/wfe-audio-pages.md) keeps its state in a Page object
const state = stateModule.state ?? stateModule.page;
// the 3D pages (wfe/kit3d, docs/wfe-3d-pages.md): the model3d server's own routes
const THREED = ["trellis2", "pixal3d", "hunyuan3d", "hunyuan3dpaint", "budget3d", "hi3d", "direct3d", "rignet", "unirig", "skintokens", "animateanymesh", "unimate"];
const three = THREED.includes(app);
// the servers' routes are under /internal_api/ (docs/api-standard.md); an older server's /api/ when that is all it has
const read = async (what) => {
  const r = await fetch(base + "/internal_api/" + what);
  return (r.ok ? r : await fetch(base + "/api/" + what)).json();
};
state.info = await read("info");
state.gpu = await read("gpu");
state.busy = true;
if (app === "audio") {
  state.progress = { busy: true, phase: "tokens", at: 300, of: 750, seconds: 15.2 };
  const song = { url: "/v1/audio/files/x.wav", prompt: "Genre: folk", lyrics: "[verse]\nla la", seed: 7, steps: 30, cfg: 1.7, seconds: 30, took: 60, wh: 3.6, created: 0 };
  state.result = song;
  state.history = [song, { ...song, seed: 8 }];
} else if (app === "qwen3tts") {
  // Qwen3-TTS's page: each checkpoint shows its own controls only (what info.speech says it takes), no tag palette, no steps or guidance
  const spec = (o) => ({ voices: [], languages: ["english", "german"], instructions: false, design: false, clone: false, clone_needs_text: false, clone_takes_text: false, requires: null, ...o });
  const base = { arch: "qwen3-tts", streams: true, defaults: { seconds: 60, max_seconds: 600, steps: 0, cfg: 1, rate: 24000 }, options: [{ name: "temperature", value: "0.9", help: "t" }, { name: "greedy", value: "0|1", help: "g" }] };
  const modes = {
    "qwen3-tts-custom": { sp: spec({ voices: ["vivian", "ryan"], instructions: true, requires: "voice" }), present: ["Vivian", "Ryan", "how to say it", "language", "seed"], absent: ["the voice to clone", "what the recording says", "x-vector", "record from"] },
    "qwen3-tts-design": { sp: spec({ instructions: true, design: true, requires: "instructions" }), present: ["the voice", "A calm elderly woman", "seed"], absent: ["Vivian", "the voice to clone", "how to say it", "record from"] },
    "qwen3-tts-base": { sp: spec({ clone: true, clone_takes_text: true, requires: "reference" }), present: ["the voice to clone", "record", "what the recording says", "x-vector clone"], absent: ["Vivian", "how to say it", "A calm elderly woman"] },
  };
  state.historyLoaded = true;
  state.progress = { busy: false };
  state.busy = false;
  for (const [model, m] of Object.entries(modes)) {
    state.info = { ...base, model, speech: m.sp };
    state.history = [{ url: "/v1/audio/files/x.wav", prompt: "hello", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model }];
    state.result = state.history[0];
    const html = JSON.stringify(App());
    for (const w of ["Speak", "at most (s)", "Advanced", ...m.present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", model, "page lacks", w); process.exit(1); }
    for (const w of ["steps", "guidance", "[sigh]", "lyrics", "Isolate", "Conversation", ...m.absent]) if (html.includes(w)) { console.log("RENDER FAIL: the", model, "page shows", w); process.exit(1); }
  }
} else if (app === "breezetts2" || app === "omnivoice" || app === "s2pro") {
  // the three tag-reading speech models: each its own palette and controls (the engines' speech()/options(); docs/wfe-audio-pages.md)
  const sp = { voices: [], languages: ["english", "chinese"], instructions: true, clone: true, clone_needs_text: true, clone_takes_text: true, direction: true, requires: null };
  const own = {
    breezetts2: { model: "breeze-tts-2", arch: "breeze-tts-2", sp: { ...sp, design: true }, defaults: { seconds: 60, max_seconds: 120, steps: 0, cfg: 4, max_steps: 100, max_cfg: 20, rate: 24000 },
                  options: [{ name: "temperature", value: "0.9", help: "t" }, { name: "top-k", value: "50", help: "k" }],
                  present: ["(laugh)", "(clears throat)", "[笑]", "design from a description", "guidance (cfg)", "temperature", "top-k"],
                  absent: ["[laughter]", "[whisper]", "<|speaker", "steps", "language", "[sigh]"] },
    omnivoice: { model: "omnivoice", arch: "omnivoice", sp: { ...sp, design: true }, defaults: { seconds: 15, max_seconds: 600, steps: 32, cfg: 2, max_steps: 100, max_cfg: 20, rate: 24000 },
                 options: [{ name: "t-shift", value: "0.1", help: "t" }, { name: "denoise", value: "1|0", help: "d" }],
                 present: ["[laughter]", "[sigh]", "[question-en]", "[dissatisfaction-hnn]", "design from attributes", "English accent", "Chinese dialect", "language", "steps", "guidance (cfg)", "t-shift", "denoise"],
                 absent: ["(laugh)", "[whisper]", "<|speaker", "[笑]"] },
    s2pro: { model: "s2-pro", arch: "s2-pro", sp: { ...sp, design: false }, defaults: { seconds: 60, max_seconds: 120, steps: 0, cfg: 1, max_steps: 100, max_cfg: 20, rate: 44100 },
             options: [{ name: "temperature", value: "0.7", help: "t" }, { name: "top-p", value: "0.7", help: "p" }, { name: "top-k", value: "30", help: "k" }],
             present: ["[whisper]", "[laughing]", "[pause]", "[excited tone]", "<|speaker:0|>", "short description", "own voice", "top-p", "direction"],
             absent: ["(laugh)", "[laughter]", "[笑]", "design from", "guidance", "steps", "language"] },
  }[app];
  state.panels.advanced = true;
  state.info = { arch: own.arch, model: own.model, speech: own.sp, defaults: own.defaults, options: own.options };
  state.historyLoaded = true;
  state.progress = { busy: false };
  state.busy = false;
  state.history = [{ url: "/v1/audio/files/x.wav", prompt: "hello", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: own.model }];
  state.result = state.history[0];
  const html = JSON.stringify(App());
  for (const w of ["Speak", "at most (s)", "seed", "Advanced", ...own.present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", app, "page lacks", w); process.exit(1); }
  for (const w of ["lyrics", "Isolate", "Conversation", "x-vector", ...own.absent]) if (html.includes(w)) { console.log("RENDER FAIL: the", app, "page shows", w); process.exit(1); }
} else if (app === "minimaxmusic3") {
  // MiniMax Music 3's page: description, lyrics with the structure tags, length, seed, steps and guidance; no voices, language or recording
  state.info = { model: "minimax-music3", arch: "minimax-music3", lyrics: true, speech: null, defaults: { seconds: 60, max_seconds: 360, steps: 30, cfg: 1.7, max_steps: 100, max_cfg: 20, rate: 44100 }, options: [] };
  state.historyLoaded = true;
  state.progress = { busy: true, phase: "flow", at: 12, of: 30, seconds: 40 };
  const song = { url: "/v1/audio/files/x.wav", prompt: "Genre: folk", lyrics: "[verse]\nla la", seed: 7, steps: 30, cfg: 1.7, seconds: 30, took: 60, wh: 3.6, created: 0, model: "minimax-music3" };
  state.result = song;
  state.history = [song];
  const html = JSON.stringify(App());
  for (const w of ["description", "lyrics", "[chorus]", "[pre-chorus]", "[instrumental]", "steps", "guidance", "6:00", "seed", "rendering the sound"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the minimaxmusic3 page lacks", w); process.exit(1); }
  }
  for (const w of ["saved voice", "Isolate", "Conversation", "[sigh]", "record"]) if (html.includes(w)) { console.log("RENDER FAIL: the minimaxmusic3 page shows", w); process.exit(1); }
} else if (app === "mosssfx") {
  // MOSS-SoundEffect's page: description with examples, length to a tenth, seed, steps, guidance and its options; no lyrics, voices, language or recording
  const options = ["negative", "shift", "duration-suffix", "decode-margin"].map((name) => ({ name, value: "1", help: name }));
  state.info = { model: "moss-soundeffect-v2", arch: "mosssfx", lyrics: false, speech: null, defaults: { seconds: 10, max_seconds: 30, steps: 100, cfg: 4, max_steps: 100, max_cfg: 20, rate: 48000 }, options };
  state.historyLoaded = true;
  state.panels.advanced = true;
  state.progress = { busy: true, phase: "flow", at: 40, of: 100, seconds: 12 };
  const sound = { url: "/v1/audio/files/x.wav", prompt: "rain on a roof", lyrics: "", seed: 7, steps: 100, cfg: 4, seconds: 10, took: 20, created: 0, model: "moss-soundeffect-v2" };
  state.result = sound;
  state.history = [sound];
  const html = JSON.stringify(App());
  for (const w of ["description", "examples", "seconds", "seed", "steps", "guidance", "negative", "shift", "30 s", "shaping the sound"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the mosssfx page lacks", w); process.exit(1); }
  }
  for (const w of ["lyrics", "saved voice", "Isolate", "Conversation", "[chorus]", "record"]) if (html.includes(w)) { console.log("RENDER FAIL: the mosssfx page shows", w); process.exit(1); }
} else if (app === "acestep") {
  // ACE-Step's page: each checkpoint shows its own controls (the turbo: the planner, no guidance, no lego; the base: guidance and lego, no planner); no voices
  const names = ["bpm", "key", "time-signature", "language", "task", "track", "source-lyrics", "edit-n-min", "edit-n-max", "edit-n-avg", "cover-strength", "cover-noise", "repaint-start", "repaint-end", "repaint-mode", "repaint-strength", "planner", "shift", "dcw", "normalize"];
  const options = names.map((name) => ({ name, value: "1", help: name }));
  const turbo = { model: "acestep-1.5", arch: "acestep", lyrics: true, speech: null, sources: true, defaults: { seconds: 30, max_seconds: 600, steps: 8, cfg: 1, max_steps: 100, max_cfg: 20, rate: 48000 }, options };
  const baseInfo = { ...turbo, model: "acestep-1.5-base", defaults: { ...turbo.defaults, steps: 50, cfg: 7 } };
  state.historyLoaded = true;
  state.busy = false;
  state.progress = { busy: true, phase: "codes", at: 40, of: 750, seconds: 9 };
  state.panels = { advanced: true };
  const song = { url: "/v1/audio/files/x.wav", prompt: "indie pop", lyrics: "[Verse]\nla", seed: 7, steps: 8, cfg: 1, seconds: 30, took: 5, created: 0 };
  state.result = song;
  state.history = [song];
  const cases = [
    ["acestep-1.5", turbo, "text2music", ["caption", "lyrics", "[Chorus]", "[Pre-Chorus]", "tempo (bpm)", "time signature", "lyrics language", "off: faster, less structured", "length", "seed", "cover", "repaint", "edit", "planning: the song"], ["guidance", "Ogg or M4A", "track", "from (s)", "saved voice", "[sigh]"]],
    ["acestep-1.5", turbo, "repaint", ["Ogg or M4A", "from (s)", "to (s)", "keep the rest", "strength"], ["guidance", "off: faster, less structured", "length", "new lyrics", "track"]],
    ["acestep-1.5", turbo, "edit", ["Ogg or M4A", "new lyrics", "the words it sings now", "edit from", "draws averaged"], ["guidance", "off: faster, less structured", "length", "from (s)"]],
    ["acestep-1.5-base", baseInfo, "lego", ["Ogg or M4A", "guidance", "track", "vocals", "drums", "tempo (bpm)"], ["off: faster, less structured", "length", "from (s)", "new lyrics", "text2music"]],
  ];
  for (const [model, info, task, present, absent] of cases) {
    state.info = { ...info, model };
    state.form = { ...state.form, task, source: "", sourceName: "", options: {} };
    const html = JSON.stringify(App());
    for (const w of ["Create", "Songs", "Advanced", ...present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", model, task, "page lacks", w); process.exit(1); }
    for (const w of ["Isolate", "Conversation", "saved voice", ...absent]) if (html.includes(w)) { console.log("RENDER FAIL: the", model, task, "page shows", w); process.exit(1); }
  }
} else if (app === "yue2") {
  // YuE2's page: style, lyrics with the section tags, the most it may run; the score and a cover only when the engine can; no voices, language or tempo
  const options = ["cot", "abc", "sing-lead", "instrumental", "score-tokens", "score-only"].map((name) => ({ name, value: "x", help: name }));
  const info = { model: "yue2-3b-q8", arch: "yue2", lyrics: true, speech: null, sources: true, defaults: { seconds: 360, max_seconds: 600, steps: 32, cfg: 1, max_steps: 100, max_cfg: 20, rate: 48000 }, options };
  state.historyLoaded = true;
  state.busy = false;
  state.progress = { busy: true, phase: "score", at: 300, of: 4096, seconds: 12 };
  state.panels = { advanced: true };
  const song = { url: "/v1/audio/files/x.wav", prompt: "Indie folk", lyrics: "[Verse]\nla", seed: 7, steps: 32, cfg: 1, seconds: 90, took: 40, created: 0, score: "X:1\nK:C\n" };
  state.result = song;
  state.history = [song];
  state.info = info;
  state.form = { ...state.form, source: "", sourceName: "" };
  let html = JSON.stringify(App());
  for (const w of ["style", "lyrics", "[Intro]", "[Interlude]", "[Chorus]", "10:00", "seed", "a recording to cover", "score", "steps (flow)", "guidance", "writing the score", "the score it was sung over", "sing this score again", "a score to sing over"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the yue2 page lacks", w); process.exit(1); }
  }
  for (const w of ["saved voice", "Isolate", "Conversation", "[sigh]", "tempo (bpm)", "lyrics language", "instrumental recording"]) if (html.includes(w)) { console.log("RENDER FAIL: the yue2 page shows", w); process.exit(1); }
  // without SheetSage2 (no `sources`) there is no cover; with a recording the cover's own controls show and the score to sing over goes
  state.info = { ...info, sources: false };
  html = JSON.stringify(App());
  for (const w of ["a recording to cover", "score only"]) if (html.includes(w)) { console.log("RENDER FAIL: the yue2 page without SheetSage2 shows", w); process.exit(1); }
  state.info = info;
  state.form = { ...state.form, source: "data:audio/wav;base64,AAAA", sourceName: "a.wav" };
  html = JSON.stringify(App());
  for (const w of ["score only", "instrumental", "instrumental recording", "Make the cover"]) if (!html.includes(w)) { console.log("RENDER FAIL: the yue2 cover page lacks", w); process.exit(1); }
  if (html.includes("a score to sing over")) { console.log("RENDER FAIL: the yue2 cover page shows a score to sing over"); process.exit(1); }
} else if (app === "gepard") {
  // Gepard's page: presets by language, a clone, guidance and its sampling options; no tags, steps, how-to-say-it box or transcript
  state.info = { model: "gepard", arch: "gepard", streams: true, speech: { voices: ["tara_bay_area_f", "matt_boston_m", "emily_posh_london_f", "sophie_amsterdam_f"], languages: ["English", "Spanish"], instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: false, requires: null },
                 defaults: { seconds: 60, max_seconds: 600, steps: 0, cfg: 1, max_steps: 100, max_cfg: 20, rate: 22050 }, options: [{ name: "temperature", value: "0.3", help: "t" }, { name: "stream-first", value: "8", help: "s" }] };
  state.historyLoaded = true;
  state.panels.advanced = true;
  state.progress = { busy: true, phase: "tokens", at: 100, of: 1290, seconds: 3 };
  const clip = { url: "/v1/audio/files/x.wav", prompt: "hello", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: "gepard" };
  state.result = clip;
  state.history = [clip];
  const html = JSON.stringify(App());
  for (const w of ["Speak", "English (US)", "English (UK)", "Dutch", "Tara", "or clone a voice", "guidance", "temperature", "stream-first", "seed", "at most (s)", "speaking:"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the gepard page lacks", w); process.exit(1); }
  }
  for (const w of ["[sigh]", "steps", "how to say it", "what the recording says", "Isolate", "Conversation", "lyrics"]) if (html.includes(w)) { console.log("RENDER FAIL: the gepard page shows", w); process.exit(1); }
} else if (app === "voxtraltts") {
  // Voxtral's page: presets by language, saved voices with their enrolment, steps and guidance; no recording, tags, how-to-say-it box or options
  state.info = { model: "voxtral-4b-tts", arch: "voxtral-tts", speech: { voices: ["neutral_female", "casual_male", "fr_female", "hi_male"], languages: ["english", "french", "hindi"], instructions: false, design: false, clone: false, clone_needs_text: false, enrolled: true, requires: null },
                 defaults: { seconds: 60, max_seconds: 160, steps: 7, cfg: 1.2, max_steps: 100, max_cfg: 20, rate: 24000 }, options: [{ name: "steps", value: "7", help: "s" }, { name: "enrolled", value: "FILE.npy", help: "e" }] };
  state.historyLoaded = true;
  state.panels.advanced = true;
  state.progress = { busy: true, phase: "tokens", at: 50, of: 750, seconds: 3 };
  state.voices = [{ name: "ann", kind: "clone", seconds: 5, created: 0 }];
  const clip = { url: "/v1/audio/files/x.wav", prompt: "bonjour", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: "voxtral-4b-tts", voice: "fr_female" };
  state.result = clip;
  state.history = [clip];
  const html = JSON.stringify(App());
  for (const w of ["Speak", "Neutral Female", "French", "Hindi", "a saved voice", "language", "steps (each frame)", "guidance", "seed", "speaking:"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the voxtraltts page lacks", w); process.exit(1); }
  }
  for (const w of ["[sigh]", "or clone a voice", "what the recording says", "how to say it", "FILE.npy", "Isolate", "Conversation", "lyrics", "record"]) if (html.includes(w)) { console.log("RENDER FAIL: the voxtraltts page shows", w); process.exit(1); }
} else if (app === "vibevoice") {
  // VibeVoice's page: the script with its Speaker buttons, a voice a speaker, steps and guidance; no presets, language box, how-to-say-it box or tags
  state.info = { model: "vibevoice-1.5b", arch: "vibevoice", speech: { voices: [], languages: ["chinese", "english"], instructions: false, design: false, clone: true, clone_needs_text: false, clone_takes_text: false, requires: null, speakers: 4 },
                 defaults: { seconds: 600, max_seconds: 5400, steps: 10, cfg: 1.3, max_steps: 100, max_cfg: 20, rate: 24000 }, options: [] };
  state.historyLoaded = true;
  state.panels.advanced = true;
  state.progress = { busy: true, phase: "tokens", at: 75, of: 4500, seconds: 3 };
  state.voices = [{ name: "ann", kind: "clone", seconds: 5, created: 0 }];
  state.form.text = "Speaker 1: Hi.\nSpeaker 2: Hello.";
  const clip = { url: "/v1/audio/files/x.wav", prompt: "Speaker 1: Hi.", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: "vibevoice-1.5b" };
  state.result = clip;
  state.history = [clip];
  const html = JSON.stringify(App());
  for (const w of ["script", "Speaker 1:", "Speaker 4:", "next speaker", "saved voice", "record", "2 speakers in the script", "steps (each frame)", "guidance", "seed", "speaking:"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the vibevoice page lacks", w); process.exit(1); }
  }
  for (const w of ["[sigh]", "how to say it", "what the recording says", "Isolate", "Conversation"]) if (html.includes(w)) { console.log("RENDER FAIL: the vibevoice page shows", w); process.exit(1); }
} else if (app === "auk" || app === "dotstts" || app === "fireredtts3" || app === "voxcpm2") {
  // the voice-cloning speech pages (docs/wfe-audio-pages.md): each card shows its own settings, never a tag palette or a built-in voice
  const lang = ["english", "german"];
  const sp = (o) => ({ voices: [], languages: [], instructions: false, design: false, clone: false, clone_needs_text: false, clone_takes_text: true, requires: null, ...o });
  const dflt = (seconds, max_seconds, steps, cfg, rate) => ({ seconds, max_seconds, steps, cfg, max_steps: 100, max_cfg: 10, rate });
  const opt = (name, value) => ({ name, value, help: name });
  const none = ["describe a voice", "the model's pick", "[sigh]", "Vivian", "Isolate", "Conversation", "how to say it"];
  const dots = (model, steps, cfg, present, absent) => ({ model, arch: "dotstts", speech: sp({ clone: true, languages: lang, requires: "reference" }), defaults: dflt(60, 80, steps, cfg, 48000),
                                                          options: [opt("eos", "0.8"), opt("speaker-scale", "1.5")],
                                                          present: ["the voice to clone", "what the recording says", "language", "at most (s)", "eos", "speaker-scale", ...present], absent });
  const cases = {
    auk: [{ model: "auk", arch: "auk", speech: sp({ design: true, clone: true }), defaults: dflt(0, 60, 32, 2, 24000), options: [opt("sway", "-1"), opt("speed", "1.0")],
            present: ["clone a recording", "describe a voice", "the model's pick", "the voice to clone", "what the recording says", "length (s)", "32 steps", "guidance (cfg)", "sway", "speed", "seed"],
            absent: ["language", "at most (s)", "[sigh]", "Vivian", "Isolate", "Conversation", "how to say it"] }],
    voxcpm2: [{ model: "voxcpm2", arch: "voxcpm2", speech: sp({ design: true, clone: true }), defaults: dflt(60, 320, 10, 2, 48000), options: [opt("max-ratio", "6")],
                present: ["describe a voice", "clone a recording", "the model's pick", "the voice", "at most (s)", "10 steps", "guidance (cfg)", "max-ratio", "seed"],
                absent: ["what the recording says", "[sigh]", "Vivian", "Isolate", "Conversation"] }],
    dotstts: [dots("dots-tts", 10, 1.2, ["10 flow steps", "guidance (cfg)", "for each patch"], [...none, "fused into its weights"]),
              dots("dots-tts-mf", 4, 0, ["4 flow steps", "for each patch", "fused into its weights"], [...none, "guidance (cfg)"]),
              dots("dots-tts-mf-1step", 1, 0, ["fixed 1 flow step"], [...none, "guidance (cfg)", "for each patch"]),
              dots("dots-tts-mf-2steps", 2, 0, ["fixed 2 flow steps"], [...none, "guidance (cfg)", "for each patch"])],
    fireredtts3: [{ model: "fireredtts3", arch: "fireredtts3", speech: sp({ clone: true, clone_needs_text: true, languages: [...lang, "sichuanese"], requires: "reference" }), defaults: dflt(60, 64, 10, 2, 24000),
                    options: [opt("stop", "0.5"), opt("cross-fade-ms", "50"), opt("split", "0|1")],
                    present: ["the voice to clone", "required: the model continues", "language", "at most (s)", "10 steps", "guidance (cfg)", "stop", "cross-fade-ms", "split", "seed"],
                    absent: [...none] }],
  };
  state.historyLoaded = true;
  state.progress = { busy: false };
  state.busy = false;
  state.panels.advanced = true;
  for (const c of cases[app]) {
    state.info = { model: c.model, arch: c.arch, speech: c.speech, defaults: c.defaults, options: c.options };
    state.history = [{ url: "/v1/audio/files/x.wav", prompt: "hello", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: c.model }];
    state.result = state.history[0];
    const html = JSON.stringify(App());
    for (const w of ["Speak", "Advanced", ...c.present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", c.model, "page lacks", w); process.exit(1); }
    for (const w of ["lyrics", ...c.absent]) if (html.includes(w)) { console.log("RENDER FAIL: the", c.model, "page shows", w); process.exit(1); }
  }
} else if (app === "ming3" || app === "zonos3" || app === "libratts") {
  // Ming-3.0-tts, ZONOS3-Mini and Libra-TTS: each page shows its own model's controls and tags only
  const spec = (o) => ({ voices: [], languages: ["en", "de"], instructions: false, design: false, clone: false, clone_needs_text: false, clone_takes_text: false, requires: null, ...o });
  const opt = (name, value) => ({ name, value, help: name });
  const models = {
    ming3: { arch: "ming3", model: "ming3-tts", sp: spec({ voices: ["US_Emma", "UK_George"], instructions: true, design: true, clone: true, clone_needs_text: true, clone_takes_text: true }),
             options: [opt("task", "tts|design|freeform|ip|basic|emotion|dialect"), opt("emotion", "a|b"), opt("speed", "a|b"), opt("pitch", "a|b"), opt("volume", "a|b"), opt("dialect", "cantonese|chuanyu dialect"), opt("split", "24"), opt("trim", "0|1")],
             defaults: { seconds: 30, max_seconds: 100, steps: 10, cfg: 2, max_steps: 100, max_cfg: 20, rate: 44100 },
             present: ["ask for", "built-in voice", "voice design", "voice cloning", "delivery instruction", "[Breathing]", "[Question-huh]", "US Emma", "steps", "guidance (cfg)", "language"],
             absent: ["[pause", "<laugh>", "[steer", "what the recording says", "direction", "saved voice", "Isolate", "Conversation"] },
    zonos3: { arch: "zonos3", model: "zonos3-mini", sp: spec({ voices: ["savannah", "rupert", "none"], clone: true }), edits: true,
              options: [opt("speaker-mode", "reference|embedding"), opt("controls", "ID=DOSE,..."), opt("speaking-rate", "BYTES/S"), opt("loudness", "LUFS"), opt("fmax", "HZ"), opt("decoder", "keep2|full"), opt("temperature", "0.75"), opt("top-k", "80"), opt("top-p", "0.69"), opt("repetition-penalty", "2.4"), opt("normalize", "on|off"), opt("laci", "on|off"), opt("short-text", "auto|off"), opt("level", "on|off"), opt("silence", "0..30")],
              defaults: { seconds: 60, max_seconds: 600, steps: 0, cfg: 1, max_cfg: 20, rate: 44100 },
              present: ["[pause 0.25]", "[pause 2]", "[start]", "[ipa", "[steer] around the selection", "steer the whole take", "Savannah", "a recording", "speaker guidance (cfg)", "edit a recording", "temperature", "LACI", "short text"],
              absent: ["[Sigh]", "<laugh>", "how to say it", "what the recording says", "steps", "Isolate", "Conversation"] },
    libratts: { arch: "libra-tts", model: "libra-tts", sp: spec({ voices: ["nina", "omar"], instructions: true, clone_takes_text: true }),
                options: [opt("greedy", "0|1"), opt("temperature", "0.5"), opt("top-k", "50"), opt("pace", "slow|fast"), opt("enrolled", "FILE.npy"), opt("in-context", "0|1"), opt("clone-scale", "1.0")],
                defaults: { seconds: 600, max_seconds: 3600, steps: 0, cfg: 1, max_cfg: 20, rate: 24000 },
                present: ["<laugh>", "<throat-clearing>", "unverified", "Nina", "style", "documentary", "language", "temperature", "top-k", "greedy"],
                absent: ["[Sigh]", "[pause", "the voice to clone", "record", "saved voice", "enrolled", "in-context", "clone-scale", "steps", "guidance", "Isolate", "Conversation"] },
  };
  const m = models[app];
  state.historyLoaded = true;
  state.progress = { busy: false };
  state.busy = false;
  state.info = { model: m.model, arch: m.arch, streams: true, speech: m.sp, options: m.options, defaults: m.defaults, edits: m.edits };
  state.history = [{ url: "/v1/audio/files/x.wav", prompt: "hello", lyrics: "", seed: 7, seconds: 3, took: 1, created: 0, model: m.model }];
  state.result = state.history[0];
  state.panels = { advanced: true, voicing: true };
  const html = JSON.stringify(App());
  for (const w of ["Speak", ...m.present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", app, "page lacks", w); process.exit(1); }
  for (const w of m.absent) if (html.includes(w)) { console.log("RENDER FAIL: the", app, "page shows", w); process.exit(1); }
} else if (app === "whisper") {
  // Whisper's page: a recording, language, task, word times, prompt, spoken stretches; its transcript timed; no voice, seed, steps, tags or sound history
  state.info = { model: "whisper-large-v3-turbo", arch: "whisper", recogniser: { languages: ["en", "de"], words: true, translate: true }, speech: null,
                 options: [{ name: "condition", value: "0|1", help: "c" }, { name: "no-speech", value: "0.6", help: "n" }, { name: "fallback", value: "0|1", help: "f" }] };
  state.busy = false;
  state.progress = { busy: false };
  stateModule.session.push({ name: "a.wav", t: { model: "w", text: " Hello there.", language: "en", duration: 5, segments: [{ start: 0, end: 2, text: " Hello there." }],
                                                 words: [{ start: 0, end: 1, text: "Hello", probability: 0.9 }], created: 0, nextsycl: { took: 1, seconds: 5 }, spoken: [{ start: 0, end: 2 }] } });
  const html = JSON.stringify(App());
  for (const w of ["Transcribe", "the recording", "language", "translate to English", "word times", "prompt", "spoken stretches", "Advanced", "copy", ".srt", "Timed lines", "Timed words", "Hello there."]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the whisper page lacks", w); process.exit(1); }
  }
  for (const w of ["seed", "voice", "steps", "guidance", "lyrics", "Isolate", "Conversation", "[sigh]", "Speech"]) if (html.includes(w)) { console.log("RENDER FAIL: the whisper page shows", w); process.exit(1); }
} else if (app === "voiceisolator") {
  // the isolator's page: a streaming checkpoint shows the look-ahead, an offline one the chunk and crossfade; never text, voice, seed or steps
  state.historyLoaded = true;
  state.progress = { busy: false };
  state.busy = false;
  state.history = [{ url: "/v1/audio/files/x.wav", prompt: "voice", role: "voice", lookahead_ms: 20, seed: 0, seconds: 5, took: 1, created: 0, model: "voice-isolator-realtime" }];
  const common = { arch: "voice-isolator", speech: null, options: [{ name: "precision", value: "fp32|bf16x2|bf16", help: "p" }] };
  const modes = {
    "voice-isolator-realtime": { iso: { lookahead_ms: [0, 20, 40], default_lookahead_ms: 20, chunk_seconds: null, overlap_seconds: null }, present: ["look-ahead", "40 ms"], absent: ["chunk (s)", "crossfade (s)"] },
    "voice-isolator": { iso: { lookahead_ms: [], default_lookahead_ms: null, chunk_seconds: 8, overlap_seconds: 2 }, present: ["chunk (s)", "crossfade (s)", "offline"], absent: ["look-ahead", "40 ms"] },
  };
  for (const [model, m] of Object.entries(modes)) {
    state.info = { ...common, model, isolator: m.iso };
    state.history = [{ ...state.history[0], model, lookahead_ms: m.iso.lookahead_ms.length ? 20 : null }];
    const html = JSON.stringify(App());
    for (const w of ["Isolate", "the recording", "answer rate", "background", "Advanced", "Isolated here", ...m.present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", model, "page lacks", w); process.exit(1); }
    for (const w of ["seed", "steps", "guidance", "lyrics", "Conversation", "[sigh]", ...m.absent]) if (html.includes(w)) { console.log("RENDER FAIL: the", model, "page shows", w); process.exit(1); }
  }
} else if (app === "haru") {
  // Haru's page: the voice (required), the card, the language, temperature, seed and its options; no instructions, tools, pause or tags
  state.info = { model: "haru-4b", arch: "haru", speech: null, realtime: { input_rate: 24000, output_rate: 24000, frame_ms: 133, voices: [], clone: true, languages: ["en", "ja"], tools: false },
                 options: [{ name: "top-k", value: "25", help: "k" }, { name: "speak-first", value: "0|1", help: "s" }, { name: "dry", value: "1|0", help: "d" }, { name: "stereo", value: "0|1", help: "offline" }] };
  state.busy = false;
  state.voices = [{ name: "ann", kind: "clone", seconds: 9, created: 0 }];
  const html = JSON.stringify(App());
  for (const w of ["Conversation", "Start talking", "its voice", "ann", "character card", "persona", "back-channels", "language", "temperature", "seed", "Advanced", "transcript"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the haru page lacks", w); process.exit(1); }
  }
  for (const w of ["instructions", "longest pause", "[sigh]", "stereo", "Isolate", "Transcribe", "lyrics", "steps"]) if (html.includes(w)) { console.log("RENDER FAIL: the haru page shows", w); process.exit(1); }
} else if (app === "sophonrealtime") {
  // Sophon's page: voice, language, instructions, pause, answer length, temperature, seed, options, a typed turn; the tag legend only on the card that performs tags (from info)
  const rt = { input_rate: 16000, output_rate: 24000, frame_ms: 0, voices: ["chelsie", "brand"], clone: true, languages: ["en", "zh"], tools: true };
  state.busy = false;
  state.voices = [];
  const options = [{ name: "greedy", value: "0|1", help: "g" }, { name: "turn-checks", value: "0.2,0.35", help: "t" }];
  for (const [model, events] of [["sophon-realtime-32b-flash", []], ["sophon-realtime-32b-flash-tags", ["[laughter]", "[sigh]"]]]) {
    state.info = { model, arch: "sophon-realtime", realtime: rt, speech: { voices: [], languages: [], instructions: false, design: false, clone: true, clone_needs_text: false, events }, options };
    const html = JSON.stringify(App());
    for (const w of ["Conversation", "Start talking", "Chelsie", "Brand", "language", "instructions", "longest pause", "answer at most", "temperature", "seed", "Advanced", "transcript", "type a turn"]) {
      if (!html.includes(w)) { console.log("RENDER FAIL: the", model, "page lacks", w); process.exit(1); }
    }
    const tags = events.length > 0;
    if (html.includes("sound tags it performs") !== tags || html.includes("[laughter]") !== tags) { console.log("RENDER FAIL: the", model, "page's tag legend is", !tags ? "shown" : "missing"); process.exit(1); }
    for (const w of ["character card", "back-channels", "Isolate", "Transcribe", "lyrics", "steps"]) if (html.includes(w)) { console.log("RENDER FAIL: the", model, "page shows", w); process.exit(1); }
  }
} else if (app === "cosyvoice3vc" || app === "seedvcsing") {
  // a converter's own page: its Convert panel with its settings, its own history, and none of the generic audio page's panels
  const sing = app === "seedvcsing";
  state.info = { model: sing ? "seed-vc-sing" : "cosyvoice3-vc", converter: { max_source_seconds: 30, max_target_seconds: 30, rate: 24000 }, options: [] };
  state.historyLoaded = true;
  state.history = [{ url: "/v1/audio/files/x.wav", prompt: "styletransfer", model: state.info.model, seed: 1, seconds: 5, took: 2, created: 0 }];
  const html = JSON.stringify(App());
  for (const w of ["Convert", "the source", "the target voice", "Converted", ...(sing ? ["pitch shift", "guidance", "steps", "sung in the target voice"] : ["spoken in the target voice"])]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the", app, "page lacks", w); process.exit(1); }
  }
  for (const w of ["Create", "Songs", "Speech", "Conversation", "Isolate", "lyrics", ...(sing ? [] : ["pitch shift", "guidance"])]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the", app, "page shows", w); process.exit(1); }
  }
} else if (app === "olmocr") {
  // olmOCR-2's page: a reading with a heading, a table, an equation and a figure, rendered beside the model's text; its own few controls only
  state.info = { model: "olmocr-2-7b-q8", arch: "olmocr2", reads: true, max_pages: 24, prompts: [{ id: "page", prompt: "Attached is one page", title: "Page" }] };
  state.historyLoaded = true;
  const md = "# Title\n\nSome **bold** text.\n\n$$\nE=mc^2\n$$\n\n![A chart](page_1_2_3_4.png)\n";
  state.pages = [{ name: "a.png", url: "data:image/png;base64,AA==", width: 64, height: 64 }];
  state.result = { text: md, pages: 1, tokens: 40, prompt_tokens: 900, seconds: 3, tok_s: 58, read_tok_s: 800 };
  state.history = [state.result];
  state.progress = { busy: true, reading: true, pages: 1, text: "", tokens: 0, seconds: 0 };
  state.showPrompt = true;
  const html = JSON.stringify(App());
  for (const w of ["split columns", "max tokens a page", "temperature", "seed", "Rendered beside the text", "Markdown", "the instruction", "figure", "E=mc^2", "Pages read"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the olmocr page lacks", w); process.exit(1); }
  }
  for (const w of ["tiles", "read inside pictures", "repetition guard", "each page on its own", "Boxes", "Your own"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the olmocr page shows", w); process.exit(1); }
  }
} else if (app === "paddleocr") {
  // PaddleOCR-VL's page: its six elements, the crop tool, a formula and a spotted reading; no tiles, figures or custom instruction
  state.info = { model: "paddleocr-vl-1.6", arch: "paddleocr-vl", reads: true, max_pages: 24, prompts: [
    { id: "ocr", prompt: "OCR:", title: "Text (the model's own)" }, { id: "table", prompt: "Table Recognition:", title: "A table" },
    { id: "formula", prompt: "Formula Recognition:", title: "A formula → LaTeX" }, { id: "chart", prompt: "Chart Recognition:", title: "A chart → its table" },
    { id: "seal", prompt: "Seal Recognition:", title: "A seal or stamp" }, { id: "spotting", prompt: "Spotting:", title: "Text with its place" }] };
  state.historyLoaded = true;
  state.pages = [{ name: "a.png", url: "data:image/png;base64,AA==", width: 64, height: 64 }];
  state.resultPages = state.pages;
  state.crop = { page: 0, x0: 0.1, y0: 0.1, x1: 0.5, y1: 0.5, drawing: false };
  state.result = { text: "<|det|>text [10, 10, 500, 60]<|/det|>hello\n<|det|>text [10, 80, 500, 120]<|/det|>world", prompt: "Spotting:", pages: 1, tokens: 40, prompt_tokens: 900, seconds: 1, tok_s: 200, read_tok_s: 2000 };
  state.view = "boxes";
  state.history = [state.result, { ...state.result, prompt: "Formula Recognition:", text: "x^2 + y^2 = z^2" }];
  state.progress = { busy: true, reading: true, pages: 1, text: "", tokens: 0, seconds: 0 };
  const html = JSON.stringify(App());
  for (const w of ["A table", "A formula", "A chart", "A seal", "Text with its place", "split columns", "repetition guard", "max tokens", "crop", "Drag a box around the element", "On the page", "Elements read"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the paddleocr page lacks", w); process.exit(1); }
  }
  state.result = { ...state.result, prompt: "Formula Recognition:", text: "x^2 + y^2 = z^2" };
  state.view = "doc";
  if (!JSON.stringify(App()).includes("copy LaTeX")) { console.log("RENDER FAIL: a formula has no copy LaTeX"); process.exit(1); }
  for (const w of ["tiles", "read inside pictures", "each page on its own", "Your own"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the paddleocr page shows", w); process.exit(1); }
  }
} else if (app === "unlimitedocr") {
  // Unlimited-OCR's page: every setting it takes, the phrase finder, boxes on the page
  state.info = { model: "unlimited-ocr-q8", arch: "unlimited-ocr", reads: true, max_pages: 24, prompts: [
    { id: "parse", prompt: "document parsing.", title: "Document → Markdown with boxes (the model's own)" }, { id: "free", prompt: "Free OCR.", title: "Plain text" } ] };
  state.historyLoaded = true;
  state.pages = [{ name: "a.png", url: "data:image/png;base64,AA==", width: 64, height: 64 }, { name: "b.png", url: "data:image/png;base64,AA==", width: 64, height: 64 }];
  state.resultPages = state.pages;
  state.form.preset = "locate";
  state.result = { text: "<|det|>text [10, 10, 500, 60]<|/det|>hello", prompt: "x", pages: 1, tokens: 40, prompt_tokens: 900, seconds: 1, tok_s: 120, read_tok_s: 800 };
  state.view = "boxes";
  state.history = [state.result];
  state.progress = { busy: true, reading: true, pages: 1, text: "", tokens: 0, seconds: 0 };
  const html = JSON.stringify(App());
  for (const w of ["tiles", "split columns", "read inside pictures", "repetition guard", "max tokens", "temperature", "seed", "Find a phrase", "the phrase to find", "Your own", "each page on its own", "as one document", "On the page", "Readings"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the unlimitedocr page lacks", w); process.exit(1); }
  }
} else if (app === "starvector" || app === "unlimitedsvg") {
  // the SVG pages: a drawing beside its picture with save / copy and its structure; each model's own settings, and none of the other's
  const star = app === "starvector";
  state.info = { model: star ? "starvector-1b-im2svg" : "unlimited-svg", arch: star ? "starvector" : "unlimited-svg", vectorize: true };
  state.picture = { name: "logo.png", url: "data:image/png;base64,AA==", width: 64, height: 64 };
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><g id="a"><path d="M0 0L10 10"/></g></svg>';
  state.drawn = [{ svg, closed: true, truncated: false, repaired: false, valid: true, parse_error: null, tokens: 120, max_length: 4096, prompt_tokens: 300, prompt_seconds: 1,
                   seconds: 3, tok_s: 40, pp_tok_s: 300, wh: 0.1, picture: state.picture.url, width: 64, height: 64 }];
  state.progress = { busy: true, phase: "tokens", tokens: 5, seconds: 1, text: "<svg xmlns=\"http://www.w3.org/2000/svg\"><g>" };
  state.view = "side";
  if (!JSON.stringify(App()).includes("the SVG so far")) { console.log("RENDER FAIL: the", app, "page does not draw the SVG while it is written"); process.exit(1); }
  state.busy = false;
  state.progress = { busy: false };
  const html = JSON.stringify(App());
  const want = star ? ["beams", "top_p", "repetition penalty", "max length", "the model's own (2 beams sampled)", "greedy", "sample"] : ["exact (0)", "diagram (0.3)", "photo (0.6)", "max tokens"];
  const not = star ? ["max tokens", "exact (0)", "photo (0.6)"] : ["beams", "top_p", "repetition penalty", "max length", "sample"];
  for (const w of [...want, "temperature", "seed", "Draw as SVG", "Side by side", "Save .svg", "Save .png", "copy SVG", "1 group", "the picture", "Drawings"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the", app, "page lacks", w); process.exit(1); }
  }
  for (const w of not) {
    if (html.includes(w)) { console.log("RENDER FAIL: the", app, "page shows", w); process.exit(1); }
  }
} else if (app === "qwen3vl") {
  // the describer's page: one picture, a question with chips, a system turn, an answer in the thread; no pages, PDFs, tiles or columns
  state.info = { model: "qwen3-vl-4b-instruct", arch: "qwen3vl-describe", reads: true, prompts: [{ id: "describe", prompt: "Describe this picture in detail.", title: "Describe the picture" }] };
  state.historyLoaded = true;
  state.picture = { name: "barn.png", url: "data:image/png;base64,AA==", width: 64, height: 64 };
  state.thread = [{ question: "What colour is the barn?", system: "Be brief.", picture: state.picture.url, text: "Red.", tokens: 3, prompt_tokens: 1100, seconds: 1, tok_s: 30, read_tok_s: 900 }];
  state.history = [{ prompt: "Describe this picture in detail.", text: "A red barn in a field.", tokens: 6, seconds: 2, tok_s: 30 }];
  state.showSystem = true;
  state.progress = { busy: true, reading: true, text: "A red", tokens: 2, seconds: 0.1 };
  const html = JSON.stringify(App());
  for (const w of ["Ask about a picture", "Describe", "Write a prompt", "Read the text", "system prompt", "max tokens", "temperature", "seed", "Take a photo", "What colour is the barn?", "Red.", "Earlier answers", "A red"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the qwen3vl page lacks", w); process.exit(1); }
  }
  for (const w of ["PDF", "tiles", "split columns", "pages", "Boxes", "repetition guard"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the qwen3vl page shows", w); process.exit(1); }
  }
} else if (app === "ideogram") {
  // a run whose magic prompt wrote a caption, and a history item without one: the caption, its two buttons, the toggle and its edit note
  state.progress = { busy: true, picture: 1, pictures: 1, at: 0, of: 12, seconds: 4.2 };
  const pic = { url: "/v1/images/files/x.png", prompt: "a poster", caption: '{"subject":"a poster"}', seed: 7, steps: 12, width: 1024, height: 1024, seconds: 40, wh: 2.1, created: 0 };
  state.results = [pic];
  state.history = [pic, { ...pic, caption: null }];
  const text2image = JSON.stringify(App());
  if (!text2image.includes("writing the caption")) { console.log("RENDER FAIL: the ideogram page does not say the magic prompt is running"); process.exit(1); }
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }];
  const html = JSON.stringify(App());
  for (const w of ["magic prompt", "use as prompt", "copy", "edits run the instruction as written", "Reference pictures"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the ideogram page lacks", w); process.exit(1); }
  }
  for (const w of ["sampler", "schedule", "LoRA", "guidance"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the ideogram page shows", w); process.exit(1); }
  }
} else if (OWN[app]) {
  await ownImageChecks(state);
} else if (app === "upscale") {
  // FlashVSR's card (a clip upscaler with request options) with a clip result, then waifu2x's (tiles, denoise levels) with a picture
  const flash = { model: "flashvsr", arch: "flashvsr", saves: true, clips: true, upscale: [{ variant: "flashvsr-v1.1", about: "real footage", scales: [2, 3, 4], noise: [] }],
                  options: [{ name: "sparse_ratio", value: "R", help: "top-k" }] };
  const waifu = { model: "waifu2x", arch: "waifu2x", saves: true, clips: false, options: [], upscale: [
    { variant: "models-cunet", about: "illustration", scales: [1, 2, 4], noise: [-1, 0, 1, 2, 3] }] };
  const A = await import(join(root, `${app}/src/actions.js`));
  const src = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 32, kind: "image" };
  const res = { kind: "image", url: "internal_api/files/x.png", before: src, width: 256, height: 128, variant: "models-cunet", scale: 4, noise: 1, seconds: 1.5, tiles: 4, tile: 400, created: 0 };
  const need = (html, words, what) => { for (const w of words) if (!html.includes(w)) { console.log("RENDER FAIL: the upscale page", what, "lacks", w); process.exit(1); } };
  const lack = (html, words, what) => { for (const w of words) if (html.includes(w)) { console.log("RENDER FAIL: the upscale page", what, "shows", w); process.exit(1); } };
  state.busy = false;
  state.info = waifu;
  state.form = { mode: "image", variant: "", scale: null, noise: null, tile: null, seed: null, crf: 16, options: {} };
  A.adoptDefaults();
  state.source = src;
  state.result = res;
  state.history = [{ kind: "upscale", url: "internal_api/files/x.png", prompt: "models-cunet 4x", width: 256, height: 128, seconds: 1.5, created: 0 }];
  state.historyLoaded = true;
  let html = JSON.stringify(App());
  need(html, ["models-cunet", "Denoise", "Tile (input pixels)", "before 64×32", "after 256×128", "Upscaled here", "save the upscaled picture", "tiles"], "waifu2x");
  lack(html, ["Seed", "sampler", "LoRA", "guidance", "prompt", "sparse_ratio", "Encode quality"], "waifu2x");
  state.info = flash;
  state.form = { mode: "image", variant: "", scale: null, noise: null, tile: null, seed: null, crf: 16, options: {} };
  state.source = null;
  A.adoptDefaults();
  state.source = { ...src, url: "data:video/mp4;base64,AA==", name: "a.mp4", kind: "video" };
  state.result = { ...res, kind: "video", url: "internal_api/files/x.mp4", variant: "flashvsr-v1.1", scale: 2, noise: null, tiles: undefined, tile: undefined, frames: 48, fps: "24/1" };
  html = JSON.stringify(App());
  need(html, ["flashvsr-v1.1", "Seed", "sparse_ratio", "Encode quality (crf)", "play both", "save the upscaled clip", "frames/s"], "flashvsr");
  lack(html, ["Denoise", "Tile (input pixels)", "sampler", "LoRA", "guidance"], "flashvsr");
  state.progress = { busy: true, at: 12, of: 48, phase: "frames", seconds: 8.4 };
  state.busy = true;
} else if (app === "cutout") {
  // a cutout result in each of its three views: the checkerboard, the mask, the slider; the downloads; nothing a drawing page has
  const src = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 32, kind: "image" };
  state.busy = false;
  state.info = { model: "birefnet", arch: "birefnet", remove_background: true, saves: true };
  state.source = src;
  state.result = { url: "internal_api/files/x.png", maskUrl: "internal_api/files/x-mask.png", before: src, width: 64, height: 32, hard: true, seconds: 0.7, created: 0 };
  state.history = [{ kind: "cutout", url: "internal_api/files/x.png", prompt: "background removed", width: 64, height: 32, seconds: 0.7, created: 0 }];
  state.historyLoaded = true;
  const need = (html, words, what) => { for (const w of words) if (!html.includes(w)) { console.log("RENDER FAIL: the cutout page", what, "lacks", w); process.exit(1); } };
  state.form.view = "cutout";
  let html = JSON.stringify(App());
  need(html, ["Remove the background", "hard mask", "checker", "Cutout", "Mask", "Before / after", "save the cutout (PNG with alpha)", "save the mask", "hard (post-processed)", "Cut out here"], "cutout view");
  state.form.view = "mask";
  need(JSON.stringify(App()), ["the mask"], "mask view");
  state.form.view = "compare";
  need(JSON.stringify(App()), ["cmprange", "cutout"], "compare view");
  html = JSON.stringify(App());
  for (const w of ["sampler", "LoRA", "guidance", "Seed", "prompt"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the cutout page shows", w); process.exit(1); }
  }
  state.progress = { busy: true, at: 0, of: 1, phase: "mask", seconds: 0.2 };
  state.busy = true;
} else if (app === "depth") {
  // a depth map in the grey and in a colour map (its coloured copy made), the slider, the range and the downloads; nothing a drawing page has
  const src = { url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 32, kind: "image" };
  state.busy = false;
  state.info = { model: "depth-anything-v2-small", arch: "depth-anything-v2", depth: true, saves: true };
  state.source = src;
  state.result = { url: "internal_api/files/x-depth.png", before: src, width: 64, height: 32, range: [0.12, 9.5], seconds: 0.3, created: 0 };
  state.history = [{ kind: "depth", url: "internal_api/files/x-depth.png", prompt: "depth map", width: 64, height: 32, seconds: 0.3, created: 0 }];
  state.historyLoaded = true;
  const need = (html, words, what) => { for (const w of words) if (!html.includes(w)) { console.log("RENDER FAIL: the depth page", what, "lacks", w); process.exit(1); } };
  state.form = { map: "gray", invert: false, view: "depth" };
  let html = JSON.stringify(App());
  need(html, ["Estimate the depth", "gray", "turbo", "viridis", "inferno", "magma", "far bright", "depth range", "0.12 to 9.50", "save the depth map (grey PNG, near bright)", "Depth maps here"], "grey view");
  state.form = { map: "turbo", invert: false, view: "depth" };
  state.colored = { key: "internal_api/files/x-depth.png|turbo|false", url: "data:image/png;base64,BB==" };
  need(JSON.stringify(App()), ["save the turbo map"], "coloured view");
  state.form.view = "compare";
  need(JSON.stringify(App()), ["cmprange", "Before / after"], "compare view");
  html = JSON.stringify(App());
  for (const w of ["sampler", "LoRA", "guidance", "Seed", "prompt", "Denoise", "hard mask"]) {
    if (html.includes(w)) { console.log("RENDER FAIL: the depth page shows", w); process.exit(1); }
  }
  state.progress = { busy: true, at: 0, of: 1, phase: "depth", seconds: 0.2 };
  state.busy = true;
} else if (app === "layers") {
  // a trail of two levels, the second with a made-up answer: the breadcrumb, caption, preview and layer list render
  const px = (r, g, b, a) => ({ width: 1, height: 1, data: new Uint8ClampedArray([r, g, b, a]) });
  const layer = (i, rgba) => ({ id: `${i}-x`, index: i, label: `layer ${i}`, url: "blob:x", blob: new Blob([]), raster: px(...rgba), width: 1, height: 1, visible: i !== 2 });
  const pic = { name: "barn.png", url: "data:image/png;base64,AA==", width: 1, height: 1 };
  state.trail.reset({ title: "picture", input: pic, result: null });
  state.trail.push({ title: "picture > layer 2", input: { ...pic, name: "layer 2.png" }, result: {
    layers: [layer(1, [0, 128, 0, 255]), layer(2, [255, 0, 0, 128]), layer(3, [0, 0, 255, 255])], readback: null, caption: "A red barn", captioned: true,
    width: 1, height: 1, seed: 7, steps: 50, seconds: 71.3, wh: 9.2, took: 75 } });
  state.progress = { busy: true, at: 12, of: 50, seconds: 8.4 };
  state.selected = "3-x";
  state.history = [{ id: "1-2-3-aaaa-m", caption: "A wolf howling", seed: 777, steps: 50, seconds: 168, created: 1797032381, width: 640, height: 640, layers: [{ index: 0, url: "/v1/images/files/1-2-3-aaaa-m-layer0.png" }, { index: 1, url: "/v1/images/files/1-2-3-aaaa-m-layer1.png" }] }];
  state.viewer = { run: state.history[0], layers: [layer(1, [0, 128, 0, 255]), layer(2, [255, 0, 0, 128])], at: 1, error: null };
  const html = JSON.stringify(App());
  for (const w of ["Working", "decompose again", "Download all (zip)", "A red barn", "written by the model", "denoising: step 12/50",
                   "History", "1 run of this model", "A wolf howling", "seed 777 · 50 steps", "internal_api/files/1-2-3-aaaa-m-layer0.png",
                   "Open in editor", "composite of the visible layers", "layer 2 (2/2)", "previous layer", "next layer", "show layer 1 in the composite"]) {
    if (!html.includes(w)) { console.log("RENDER FAIL: the layers page lacks", w); process.exit(1); }
  }
} else if (three) {
  // a 3D page: what one made here looks like (a mesh with its picture), the request running; each page's own words are checked below
  state.historyLoaded = true;
  state.progress = { busy: true, phase: "shape", at: 3, of: 12, seconds: 4.2 };
  state.busy = true;
  const made = { url: "internal_api/files/x.glb", picture: "internal_api/files/x.png", model: "m", seed: 7, triangles: 120000, textured: false, took: 41, wh: 2.1, created: 0, kind: "mesh" };
  state.history = [made, { ...made, url: "internal_api/files/y.glb", seed: 8 }];
  state.meshes = [made, { ...made, url: "internal_api/files/r.glb", rigged: 22 }];
  state.shown = made;
} else {
  state.progress = { busy: true, picture: 1, pictures: 2, at: 12, of: 40, seconds: 8.4 };
  state.form.loras = { [state.info.loras?.[0]?.id ?? "x"]: 1 };
  const pic = { url: "/v1/images/files/x.png", prompt: "a fox", seed: 7, steps: 40, width: 1024, height: 1024, loras: [], seconds: 17, wh: 1.3, created: 0 };
  state.results = [pic, { ...pic, seed: 8 }];
  state.history = [pic];
  state.zoom = pic;
  await describeChecks(state);
}
// the pages of one model each (user 2026-12-11): their controls present, the other models' absent
const modelPages = { qwenimage: modelCheckQwen, zimage: modelCheckZimage, hunyuanimage: modelCheckHunyuan, ...Object.fromEntries(THREED.map((a) => [a, modelCheck3d])) };
if (modelPages[app]) await modelPages[app](state);
let panels = 0, nodes = 0;
const walkTree = (n) => { nodes++; if (n.sel?.startsWith("section") && n.data?.class?.panel) panels++; for (const c of n.children ?? []) if (typeof c === "object" && c) walkTree(c); };
walkTree(App());
console.log(`${app}: rendered ${nodes} nodes, ${panels} panels`);
if (bad || panels < (app === "layers" || app === "cosyvoice3vc" || app === "seedvcsing" ? 2 : 3)) process.exit(1);

// the image page's Describe panel: its rules (describe.ts) and the panel rendered from a made-up answer
async function describeChecks(state) {
  const D = await import(join(root, `${app}/src/describe.js`));
  const eq = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) { console.log("DESCRIBE FAIL", what, JSON.stringify(a), "!=", JSON.stringify(b)); process.exit(1); } };
  const z = { model: "z-image-turbo", arch: "z-image", guidance: false, grid: 16 };
  const h3 = { model: "minimax-h3-image", arch: "minimax-h3-image", guidance: false, grid: 32 };
  const qi = { model: "qwen-image-2.1-q8", arch: "qwen-image-2.1", guidance: true, grid: 16 };
  eq(D.targetOf("", z), "z-image-turbo", "the page's model is the default target");
  eq(D.targetOf("tags", z), "tags", "a chosen family");
  eq([D.familyOf("z-image-turbo", z), D.familyOf("h3", z), D.familyOf("qwen-image-2.1-q8", qi), D.familyOf("some-other-model", z)], ["z-image", "h3", "qwen-image", "natural"], "families");
  eq([D.takesNegative("z-image-turbo", z), D.takesNegative("qwen-image-2.1-q8", qi), D.takesNegative("natural", z), D.takesNegative("h3", z), D.takesNegative("tags", z)],
     [false, true, true, false, true], "negative prompts");
  // the size is applied only for this page's model or family, on its grid
  eq(D.sizeToApply({ width: 1184, height: 880 }, "z-image-turbo", z), [1184, 880], "size on the grid");
  eq(D.sizeToApply({ width: 1184, height: 896 }, "h3", h3), [1184, 896], "size on the h3 grid (32)");
  eq(D.sizeToApply({ width: 1184, height: 880 }, "h3", h3), null, "off the h3 grid (32)");
  eq(D.sizeToApply({ width: 1024, height: 1024 }, "qwen-image", z), null, "another family's size is not ours");
  eq(D.sizeToApply(null, "z-image-turbo", z), null, "no suggestion");
  eq(D.errorText({ code: "conflict", message: "target h3: no model of the family is enabled here" }).includes("409"), true, "conflict explained");
  eq(D.errorText({ code: "invalid_params", message: "x", field: "describer" }), "invalid_params: x (field describer)", "refusal shape");
  eq(D.errorText({ code: "cancelled", message: "cancelled" }), "cancelled", "cancelled");
  eq(D.jobStage({ state: "queued", waiting_for: "2 jobs ahead" }, 1), "waiting: 2 jobs ahead", "queued");
  eq(D.jobStage({ state: "running", stage: "loading" }, 20).includes("45 s"), true, "cold note");
  // the panel itself, with an answer to show
  const d = state.describe;
  d.list = { default: "best", best: "qwen3.8-27b-q4-describe", describers: [{ id: "qwen3.8-27b-q4-describe", name: "q", kind: "chat", size_gb: 18, vram_gib: 20, image_models: [], downloaded: true, enabled: true, best: true }] };
  d.picture = { url: "data:image/png;base64,AA==", name: "barn.png", w: 1024, h: 768 };
  d.result = { prompt: "A red barn.", negative_prompt: null, target: "z-image", target_model: "z-image-turbo", describer: "best", describer_model: "q", model: "q", words: 3, width: 1024, height: 768,
               suggested_size: { width: 1184, height: 880, size: "1184x880" }, timings: { pp_tok_s: 797, tg_tok_s: 60, seconds: 3.2 }, finish: "stop", notes: [] };
  d.prompt = d.result.prompt;
  state.panels.describe = true;
  const A = await import(join(root, `${app}/src/actions.js`));
  state.info = { ...state.info, ...z };
  A.useDescription();
  eq([state.form.prompt, state.form.width, state.form.height], ["A red barn.", 1184, 880], "use as prompt fills the form");
  eq(Object.keys(A.describeBody()).sort(), ["detail", "image", "target"], "the request carries only what differs");
}

// A model's own image page (wfe/<app>, one a model family): its page renders with its controls and none of another model's
async function ownImageChecks(state) {
  const spec = OWN[app];
  const D = await import(join(root, `${app}/src/describe.js`));
  state.progress = { busy: true, picture: 1, pictures: 2, at: 3, of: 6, seconds: 4.2 };
  const pic = { url: "/v1/images/files/x.png", prompt: "a fox", seed: 7, steps: 6, width: 1024, height: 1024, seconds: 17, wh: 1.3, created: 0, ...(spec.loras ? { loras: [] } : {}) };
  state.results = [pic, { ...pic, seed: 8 }];
  state.history = [pic];
  if (spec.edit) state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }, { url: "data:image/png;base64,AA==", name: "b.png", w: 64, h: 64 }];
  if (spec.edit && spec.strength) state.form.strength = 0.5;
  state.panels.pictures = true; state.panels.loras = true; state.panels.describe = true;
  const d = state.describe;
  d.list = { default: "best", best: "qwen3.8-27b-q4-describe", describers: [{ id: "qwen3.8-27b-q4-describe", name: "q", kind: "chat", size_gb: 18, vram_gib: 20, image_models: [], downloaded: true, enabled: true, best: true }] };
  d.picture = { url: "data:image/png;base64,AA==", name: "barn.png", w: 1024, h: 768 };
  d.result = { prompt: "A red barn.", negative_prompt: null, target: spec.family, target_model: state.info.model, describer: "best", describer_model: "q", model: "q", words: 3, width: 1024, height: 768,
               suggested_size: null, timings: { pp_tok_s: 797, tg_tok_s: 60, seconds: 3.2 }, finish: "stop", notes: [] };
  d.prompt = d.result.prompt;
  const html = JSON.stringify(App());
  for (const w of [...spec.present, "Describe", "Use as prompt", "copy"]) {
    if (!html.includes(w)) { console.log(`RENDER FAIL: the ${app} page lacks`, w); process.exit(1); }
  }
  for (const w of spec.absent) {
    if (html.includes(w)) { console.log(`RENDER FAIL: the ${app} page shows`, w); process.exit(1); }
  }
  const native = html.includes("native (this model");
  if (native !== !!spec.native) { console.log(`RENDER FAIL: the ${app} page's native describer is ${native}`); process.exit(1); }
  if (D.targetOf(state.info) !== state.info.model) { console.log("DESCRIBE FAIL: the target is the page's model"); process.exit(1); }
  if (D.takesNegative() !== !!spec.negative) { console.log("DESCRIBE FAIL: negative prompt rule"); process.exit(1); }
  if (D.errorText({ code: "conflict", message: "x" }).includes("409") !== true) { console.log("DESCRIBE FAIL: conflict text"); process.exit(1); }
}
// Qwen-Image 2.1: the full card (guidance, negative prompt, edits with strength, LoRAs, transparency), and the turbo card (6 steps, none of the guidance)
async function modelCheckQwen(state) {
  const range = (min, max, d) => ({ min, max, default: d });
  const full = { version: 1, steps: range(20, 100, 40), cfg: range(1, 30, 1), negative: true, n: 8, loras: true, transparent: true,
                 edit: { images: 8, mask: false, strength: true, reference: true }, note: "Qwen-Image 2.1: 40 steps" };
  const turbo = { ...full, steps: range(6, 6, 6), cfg: null, negative: false, sampler: { values: ["euler"], default: "euler" }, note: "6-step distill" };
  const info = { model: "qwen-image-2.1-q8", arch: "qwen-image-2.1", edits: true, guidance: true, shift: true, transparent: true, grid: 16, max_pictures: 8,
                 samplers: ["euler"], schedules: ["shift"], loras: [{ id: "l1", title: "L1", loaded: null }], options: [],
                 defaults: { width: 1024, height: 1024, steps: 40, cfg: 1, sampler: "euler", schedule: "shift", shift: 3 } };
  const need = (html, words, what) => { for (const w of words) if (!html.includes(w)) { console.log(`RENDER FAIL: the ${what} lacks`, w); process.exit(1); } };
  const lack = (html, words, what) => { for (const w of words) if (html.includes(w)) { console.log(`RENDER FAIL: the ${what} shows`, w); process.exit(1); } };
  const { App } = await import(join(root, `${app}/src/components/App.js`));
  state.panels = { sampling: true, pictures: true, loras: true };
  state.info = info; state.controls = full;
  state.pictures = [{ url: "data:image/png;base64,AA==", name: "a.png", w: 64, h: 64 }];
  let html = JSON.stringify(App());
  need(html, ["negative prompt", "guidance (cfg)", "transparent (RGBA)", "strength", "pictures are references", "LoRAs (", "Pictures (", "Qwen-Image 2.1: 40 steps"], "Qwen-Image page");
  state.info = { ...info, model: "qwen-image-2.1-turbo-q8" }; state.controls = turbo;
  html = JSON.stringify(App());
  need(html, ["steps", "6-step distill", "No negative prompt", "strength"], "Qwen-Image turbo page");
  lack(html, ["guidance (cfg)", "magic prompt"], "Qwen-Image turbo page");
}

// Z-Image-Turbo: text to image only - its steps, size and shift, none of the guidance, negative prompt, edits, LoRAs or transparency
async function modelCheckZimage(state) {
  const { App } = await import(join(root, `${app}/src/components/App.js`));
  state.panels = { sampling: true };
  state.info = { model: "z-image-turbo", arch: "z-image", edits: false, guidance: false, shift: true, transparent: false, grid: 16, samplers: ["euler"], schedules: ["shift"], loras: [], options: [],
                 defaults: { width: 1024, height: 1024, steps: 8, cfg: 1, sampler: "euler", schedule: "shift", shift: 3 } };
  state.controls = { version: 1, steps: { min: 4, max: 16, default: 8 }, cfg: null, negative: false, n: 8, loras: false, edit: null, transparent: false,
                     sampler: { values: ["euler"], default: "euler" }, shift: { min: 0.1, max: 20, default: 3 }, note: "8 steps without guidance" };
  const html = JSON.stringify(App());
  for (const w of ["steps", "shift", "sampler", "schedule", "8 steps without guidance"]) if (!html.includes(w)) { console.log("RENDER FAIL: the Z-Image page lacks", w); process.exit(1); }
  for (const w of ["negative prompt", "guidance (cfg)", "transparent", "LoRA", "Pictures (", "strength"]) if (html.includes(w)) { console.log("RENDER FAIL: the Z-Image page shows", w); process.exit(1); }
}

// HunyuanImage 2.1: the base card (negative prompt, guidance, its guidance mode) and the distilled card (embedded guidance, no negative prompt, no mode); no edits, LoRAs or transparency
async function modelCheckHunyuan(state) {
  const { App } = await import(join(root, `${app}/src/components/App.js`));
  const size = { min_side: 1024, max_side: 3072, multiple: 32, max_pixels: 4194304, default: "2048x2048", presets: { ratios: ["1:1", "16:9"], pixels: [1048576, 4194304] } };
  const base = { version: 1, steps: { min: 30, max: 100, default: 50 }, cfg: { min: 1, max: 10, default: 3.5 }, negative: true, n: 8, loras: false, edit: null, transparent: false, size,
                 sampler: { values: ["euler", "dpmpp_2m", "uni_pc"], default: "euler" }, options: [{ name: "guidance", type: "text", default: "apg" }], note: "50 steps with guidance" };
  const info = { model: "hunyuanimage-2.1-q8", arch: "hunyuanimage-2.1", edits: false, guidance: true, shift: true, transparent: true, grid: 32, samplers: ["euler"], schedules: ["shift"], loras: [],
                 options: [{ name: "guidance", value: "apg|cfg", help: "mode" }], defaults: { width: 2048, height: 2048, steps: 50, cfg: 3.5, sampler: "euler", schedule: "shift", shift: 5 } };
  state.panels = { sampling: true };
  state.info = info; state.controls = base;
  let html = JSON.stringify(App());
  for (const w of ["negative prompt", "guidance (cfg)", "guidance", "50 steps with guidance", "shift"]) if (!html.includes(w)) { console.log("RENDER FAIL: the HunyuanImage base page lacks", w); process.exit(1); }
  for (const w of ["transparent", "LoRA", "Pictures (", "strength", "magic prompt"]) if (html.includes(w)) { console.log("RENDER FAIL: the HunyuanImage page shows", w); process.exit(1); }
  state.info = { ...info, model: "hunyuanimage-2.1-distilled-q8" };
  state.controls = { ...base, steps: { min: 8, max: 16, default: 8 }, cfg: { min: 2.5, max: 4, default: 3.25 }, negative: false, options: undefined, note: "8 steps, embedded guidance" };
  html = JSON.stringify(App());
  for (const w of ["No negative prompt", "guidance (cfg)", "8 steps, embedded guidance"]) if (!html.includes(w)) { console.log("RENDER FAIL: the HunyuanImage distilled page lacks", w); process.exit(1); }
  if (html.includes("apg|cfg") || html.includes("int8")) { console.log("RENDER FAIL: the distilled page shows the base card's guidance mode"); process.exit(1); }
}

// The 3D pages (one a model, user 2026-12-11): each shows its model's controls and none of the other models'. A case is a made-up
// info (what /internal_api/info says), the form's changes, and the words that must / must not be on the page.
async function modelCheck3d(state) {
  const ab = (o) => ({ generate: true, texture: false, views: 1, rig: false, animate: false, splats: false, refine: false, ...o });
  const dflt = (o) => ({ steps: 0, cfg: 0, resolution: 0, faces: 0, texture_size: 0, frames: 0, fps: 0, ...o });
  const opts = (...n) => n.map((name) => ({ name, value: "", help: `${name} help` }));
  const tr = (arch, res, o = []) => ({ model: arch, arch, abilities: ab({ texture: true }), defaults: dflt({ steps: 12, cfg: 7.5, resolution: res, faces: 300000, texture_size: 2048 }),
                                        options: opts("max-tokens", "remesh", "bake-push", ...o) });
  const hy21 = { model: "hunyuan3d-2.1", arch: "hunyuan3d-2.1", abilities: ab({ texture: true }), defaults: dflt({ steps: 50, cfg: 5, resolution: 384, faces: 40000, texture_size: 2048 }),
                 options: opts("tokens", "decode", "chunk", "paint-steps") };
  const hymini = { ...hy21, model: "hunyuan3d-2mini-turbo", arch: "hunyuan3d-2mini", abilities: ab(), defaults: dflt({ steps: 5, cfg: 5, resolution: 380, faces: 40000, texture_size: 2048 }), options: opts("tokens", "decode", "chunk") };
  const rig = (arch, o) => ({ model: arch, arch, abilities: ab({ generate: false, rig: true, views: 0 }), defaults: dflt(), options: opts(...o) });
  const anim = (arch, d, o) => ({ model: arch, arch, abilities: ab({ generate: false, animate: true, views: 0 }), defaults: dflt(d), options: opts(...o) });
  const hi = (res) => ({ model: "hi3d-1.0", arch: "hi3d", abilities: ab({ generate: false, refine: true }), defaults: dflt({ steps: 25, resolution: res, faces: 1000000 }), options: opts("euler") });
  const direct = { model: "direct3d-v3-1.1", arch: "direct3d-v3", abilities: ab({ texture: true, refine: true, views: 3 }),
    defaults: dflt({ resolution: 1024, faces: 2000000, texture_size: 2048 }),
    options: opts("mode", "max-tokens", "steps-512", "steps-1024", "cfg-1536", "texture-steps", "no-simplify") };
  const b3 = (steps, cfg) => ({ model: "budget3d-idol", arch: "budget3d-idol", abilities: ab({ splats: true }), defaults: dflt({ steps, cfg }), options: opts("budget", "gaussians", "mode", "crop-margin") });
  const cases = {
    trellis2: [[tr("trellis2", 1024), {}, ["Make", "textured", "cut out the background", "shape resolution", "triangles", "texture size", "guidance (cfg)", "token budget", "remesh before decimating", "bake push", "seed"],
                ["field of view", "paint a mesh", "the mesh to", "the motion", "Gaussians", "Rig"]],
               [tr("trellis2", 512), {}, ["shape resolution"], ['"value":"1024"']]],
    pixal3d: [[tr("pixal3d", 1024, ["fov"]), {}, ["Make", "picture field of view", "textured", "shape resolution", "bake push"], ["paint a mesh", "the mesh to", "the motion", "Gaussians"]]],
    hunyuan3d: [[hy21, {}, ["make from a picture", "paint a mesh", "textured", "latent tokens", "grid decode", "points a query", "paint steps", "grid resolution", "guidance (cfg)", "texture size", "Make"],
                 ["the mesh to paint", "token budget", "the motion"]],
                [hymini, {}, ["latent tokens", "grid decode", "grid resolution"], ["textured", "paint a mesh", "paint steps", "texture size"]],
                [hy21, { mode: "paint" }, ["the mesh to paint", "what to paint it like", "paint steps", "texture size", "Paint"], ["latent tokens", "grid decode", "grid resolution", "guidance (cfg)", "cut out the background"]]],
    hunyuan3dpaint: [[{ model: "hunyuan3d-2.1-paint", arch: "hunyuan3d-2.1-paint", abilities: ab({ generate: false, texture: true }), defaults: dflt({ steps: 15, faces: 40000, texture_size: 2048 }),
                        options: opts("tokens", "decode", "chunk", "paint-steps") }, {},
                      ["the mesh to paint", "what to paint it like", "texture size", "triangles", "paint steps", "Paint"],
                      ["guidance (cfg)", "grid resolution", "cut out the background", "textured", "latent tokens", "grid decode", "shape resolution"]]],
    budget3d: [[b3(50, 3), {}, ["Make splats", "token budget", "Gaussians", "picture is", "crop margin", "guidance (cfg)", "steps"], ["triangles", "texture size", "textured", "grid resolution", "shape resolution"]],
               [b3(5, 0), {}, ["token budget", "unguided"], ["guidance (cfg)", "triangles", "texture size"]]],
    hi3d: [[hi(1024), {}, ["the coarse mesh", "a picture of the same object", "resolution", "steps a pass", "triangles", "Euler", "Refine"], ["guidance", "textured", "texture size", "the motion"]],
           [hi(512), {}, ["steps a pass"], ['"value":"1024"', '"value":"1536"']]],
    direct3d: [[direct, {}, ["Original RGB image", "Normal map or clay", "Aligned coarse mesh", "VecShape", "512 steps", "1024 steps", "token budget", "Bake albedo"], ["1536 guidance", "Texture size", "albedo steps", "Albedo reference"]],
               [direct, { mode: "single", resolution: 1536, texture: true }, ["1536 guidance", "Texture size", "albedo steps", "Albedo reference"], ["512 steps", "1024 steps"]],
               [direct, { mode: "texture" }, ["Final mesh", "Texture size", "albedo steps", "Bake albedo"], ["Triangle budget", "Normal map or clay", "Steps per stage", "Final resolution"]]],
    rignet: [[rig("rignet", ["faces", "bandwidth", "threshold"]), {}, ["the mesh to rig", "triangles before rigging", "joint bandwidth", "joint density threshold", "Rig"],
              ["decoder beams", "the motion", "a picture of", "steps", "guidance"]]],
    unirig: [[rig("unirig", ["beams"]), {}, ["the mesh to rig", "decoder beams", "Rig"], ["skin tokens end", "joint bandwidth", "the motion", "steps"]]],
    skintokens: [[rig("skintokens", ["beams", "skin-end"]), {}, ["the mesh to rig", "decoder beams", "skin tokens end", "Rig"], ["joint bandwidth", "the motion", "steps"]]],
    animateanymesh: [[anim("animateanymesh", { steps: 63, cfg: 3, frames: 16, fps: 10 }, ["traj"]), {}, ["the mesh", "the motion", "frames", "fps", "steps", "guidance (cfg)", "trajectory tokens", "Animate"],
                      ["the rig faces", "joint names", "a picture of", "triangles"]]],
    unimate: [[anim("unimate", { cfg: 3, frames: 60, fps: 30 }, ["facing", "names"]), {}, ["the rigged mesh", "the motion", "frames", "fps", "guidance (cfg)", "the rig faces", "joint names", "Animate"],
               ["steps", "trajectory tokens", "a picture of", "triangles"]]],
  };
  const { App } = await import(join(root, `${app}/src/components/App.js`));
  state.panels = { advanced: true };
  // idle (so the Go button says its word), the progress bar still shows a request from elsewhere
  state.busy = false;
  const keep = state.form;
  for (const [info, form, present, absent] of cases[app]) {
    state.info = info;
    state.form = { ...keep, ...form };
    const html = JSON.stringify(App());
    for (const w of ["Made by", "newest first", "View", ...present]) if (!html.includes(w)) { console.log("RENDER FAIL: the", app, info.model, "page lacks", w); process.exit(1); }
    for (const w of absent) if (html.includes(w)) { console.log("RENDER FAIL: the", app, info.model, "page shows", w); process.exit(1); }
  }
  state.form = keep;
}
