/** The model lists' order and filter: each kind's own sort (as listed, by family, by release day - newest first -, or
 *  by measured speed - the fastest first, from its run statistics), the functionality tags every list is filtered by
 *  (a model shows when it has all the chosen ones), and the line above a model's name: the day its original model was
 *  published and its measured speed (pp / tg for a chat model). Family, release day and tags come from the model
 *  cards (system.models rows: family, released, tags); speed from statistics.db (speed). */
import { jsx } from "../jsx.js";
import { setSort, toggleTag, ui } from "../main.js";
import type { SortBy } from "../main.js";
import type { Speed } from "../types.js";

/** What a list row needs to be sorted and filtered: a registered model's row or one not downloaded */
interface Sortable { id: string; title?: string | null; family?: string | null; released?: string | null; tags?: string[]; speed?: Speed[] | null }

const SORTS: { by: SortBy; label: string; title: string }[] = [
  { by: "listed", label: "as listed", title: "the registry's order" },
  { by: "family", label: "family", title: "by family (DeepSeek, Qwen, H3 ...), then by name" },
  { by: "released", label: "release date", title: "the newest original model first (its Hugging Face date); unknown last" },
  { by: "speed", label: "speed", title: "the fastest first, from its kept runs: chat tg, images seconds a megapixel, video seconds a frame, speech the real-time factor, 3D seconds a run; no runs last" },
];

const name = (m: Sortable) => (m.title ?? m.id).toLowerCase();

/** A speed's sort key: its tier (the kind's own figure first), then the faster first (higher or lower better) */
const speedKey = (m: Sortable): [number, number] | null => {
  const f = m.speed?.[0];
  return f ? [f.tier, f.better === "higher" ? -f.value : f.value] : null;
};

/** A kind's rows in its chosen order (stable: equals keep the registry's order) */
export function sorted<T extends Sortable>(kind: string, list: T[]): T[] {
  const by = ui.sort[kind] ?? "listed";
  if (by === "listed") return list;
  const idx = new Map(list.map((m, i) => [m.id, i]));
  const tie = (a: T, b: T) => name(a).localeCompare(name(b)) || (idx.get(a.id) ?? 0) - (idx.get(b.id) ?? 0);
  return [...list].sort((a, b) => {
    if (by === "family") {
      const fa = a.family ?? "", fb = b.family ?? "";
      return (+!fa - +!fb) || fa.localeCompare(fb, undefined, { sensitivity: "base" }) || tie(a, b);
    }
    if (by === "released") {
      const ra = a.released ?? "", rb = b.released ?? "";
      return (+!ra - +!rb) || rb.localeCompare(ra) || (a.family ?? "").localeCompare(b.family ?? "") || tie(a, b);
    }
    const sa = speedKey(a), sb = speedKey(b);
    if (!sa || !sb) return (+!sa - +!sb) || tie(a, b);
    return sa[0] - sb[0] || sa[1] - sb[1] || tie(a, b);
  });
}

/** Whether a row has every chosen tag */
export const passes = (m: Sortable) => ui.tags.every((t) => (m.tags ?? []).includes(t));

/** A kind's sort control */
export function SortPick(kind: string) {
  const by = ui.sort[kind] ?? "listed";
  return (
    <label class="sortpick" attrs={{ title: "sort this list" }}>
      <span class="hint">sort</span>
      <select attrs={{ "aria-label": `sort the ${kind} models` }} props={{ value: by }}
        on={{ change: (e: Event) => setSort(kind, (e.target as HTMLSelectElement).value as SortBy) }}>
        {SORTS.map((s) => <option attrs={{ value: s.by, title: s.title }} props={{ selected: s.by === by }}>{s.label}</option>)}
      </select>
    </label>
  );
}

/** "tg 45.2 tok/s · pp 812 tok/s", "4.1 s/MP", "5.3x real time" */
export function speedText(sp: Speed[] | null | undefined): string {
  const num = (v: number) => v >= 100 ? String(Math.round(v)) : v >= 10 ? v.toFixed(1) : String(+v.toFixed(2));
  return (sp ?? []).map((f) => f.key === "realtime" ? `${num(f.value)}x real time`
    : f.unit === "tok/s" ? `${f.label} ${num(f.value)} tok/s`
    : f.key === "took_s" || f.key === "seconds" ? `${num(f.value)} s a run`
    : `${num(f.value)} ${f.unit}`).join(" · ");
}

/** The line above a model's name: its release day and its measured speed (nothing when neither is known) */
export function Above(m: Sortable) {
  const sp = speedText(m.speed);
  if (!m.released && !sp) return null;
  const runs = m.speed?.[0]?.runs ?? 0;
  return (
    <div class="above">
      {m.released
        ? <span class="rel" attrs={{ title: `released ${m.released}${m.family ? ` (${m.family})` : ""}: the day its original model was published on Hugging Face (its model card)` }}>{m.released}</span>
        : null}
      {sp ? <span class="spd" attrs={{ title: `median of its last ${runs} run${runs === 1 ? "" : "s"} (statistics.db)` }}>{sp}</span> : null}
    </div>
  );
}

/** The functionality tags of every listed model as chips, the most common first; a chosen one filters every list */
export function TagBar(rows: Sortable[]) {
  const count = new Map<string, number>();
  for (const m of rows) for (const t of m.tags ?? []) count.set(t, (count.get(t) ?? 0) + 1);
  // a chosen tag stays even when no row has it now
  for (const t of ui.tags) if (!count.has(t)) count.set(t, 0);
  if (!count.size) return null;
  const tags = [...count.entries()].sort((a, b) => +ui.tags.includes(b[0]) - +ui.tags.includes(a[0]) || b[1] - a[1] || a[0].localeCompare(b[0]));
  const shown = rows.filter(passes).length;
  return (
    <div class="tagbar" attrs={{ role: "group", "aria-label": "filter the models by what they do" }}>
      {ui.tags.length
        ? <button class="chip clear" attrs={{ title: "show every model again" }} on={{ click: () => toggleTag(null) }}>&times; {shown} of {rows.length}</button>
        : <span class="hint filterlbl">filter</span>}
      {tags.map(([t, n]) => {
        const on = ui.tags.includes(t);
        return (
          <button class={{ chip: true, on }} attrs={{ "aria-pressed": String(on), title: on ? "take it off the filter" : `only the models that have it (${n})` }}
            on={{ click: () => toggleTag(t) }}>{t}<span class="n">{n}</span></button>
        );
      })}
    </div>
  );
}
