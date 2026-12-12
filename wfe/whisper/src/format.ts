/** A transcript as files: plain text, SubRip (.srt), WebVTT (.vtt), JSON - pure, tested by test/request.test.mjs. */
import type { Timed, Transcript } from "../../kit/types.js";

const pad = (n: number, w: number): string => String(n).padStart(w, "0");

/** 1:02.5 or 1:02:03.5 - a time on the page */
export function clock(t: number): string {
  const ms = Math.round(Math.max(0, t) * 10) / 10;
  const h = Math.floor(ms / 3600);
  const m = Math.floor((ms % 3600) / 60);
  const s = ms % 60;
  const sec = `${pad(Math.floor(s), 2)}.${Math.round((s % 1) * 10)}`;
  return h ? `${h}:${pad(m, 2)}:${sec}` : `${m}:${sec}`;
}

/** 00:01:02,500 (srt) or 00:01:02.500 (vtt) */
export function stamp(t: number, sep: "," | "."): string {
  const total = Math.max(0, Math.round(t * 1000));
  const h = Math.floor(total / 3_600_000);
  const m = Math.floor((total % 3_600_000) / 60_000);
  const s = Math.floor((total % 60_000) / 1000);
  return `${pad(h, 2)}:${pad(m, 2)}:${pad(s, 2)}${sep}${pad(total % 1000, 3)}`;
}

export function srt(segments: Timed[]): string {
  return segments.map((s, i) => `${i + 1}\n${stamp(s.start, ",")} --> ${stamp(s.end, ",")}\n${s.text.trim()}\n`).join("\n");
}

export function vtt(segments: Timed[]): string {
  return `WEBVTT\n\n${segments.map((s) => `${stamp(s.start, ".")} --> ${stamp(s.end, ".")}\n${s.text.trim()}\n`).join("\n")}`;
}

/** The words the model was unsure of (its probability under `below`), for marking them */
export function unsure(words: Timed[], below: number): Timed[] {
  return words.filter((w) => w.probability != null && w.probability < below);
}

export type Kind = "txt" | "srt" | "vtt" | "json";

/** A transcript in one of the file forms (the subtitle forms need its segments) */
export function asFile(t: Transcript, kind: Kind): { name: string; type: string; text: string } {
  switch (kind) {
    case "srt": return { name: "transcript.srt", type: "application/x-subrip", text: srt(t.segments) };
    case "vtt": return { name: "transcript.vtt", type: "text/vtt", text: vtt(t.segments) };
    case "json": return { name: "transcript.json", type: "application/json", text: JSON.stringify(t, null, 2) };
    default: return { name: "transcript.txt", type: "text/plain", text: `${t.text.trim()}\n` };
  }
}
