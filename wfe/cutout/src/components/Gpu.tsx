/** The GPU pill: card, power, memory, temperature. */
import { jsx } from "../jsx.js";
import { state } from "../state.js";

export function GpuPill() {
  const g = state.gpu;
  if (!g) return <div class="pill"><span class="dot off" /><span>GPU telemetry…</span></div>;
  const used = Math.round((g.vram_used_mb / Math.max(g.vram_total_mb, 1)) * 100);
  const busy = !!state.progress?.busy;
  const chip = (k: string, v: string) => <span class="gc"><span class="gk">{k}</span> <b>{v}</b></span>;
  const parts = [
    chip("GPU", g.name.replace("Intel(R) Arc(TM) ", "").replace(" Graphics", "")),
    g.power_w != null ? chip("power", `${Math.round(g.power_w)} W`) : null,
    chip("VRAM", `${(g.vram_used_mb / 1024).toFixed(1)}/${(g.vram_total_mb / 1024).toFixed(0)} GB (${used}%)`),
    g.temp_pkg != null ? chip("temp", `${Math.round(g.temp_pkg)}°C` + (g.temp_vram != null ? ` · mem ${Math.round(g.temp_vram)}°C` : "")) : null,
  ].filter((x) => x != null);
  return (
    <div class="pill gpu" attrs={{ title: g.name }}>
      <span class={{ dot: true, busy }} />
      {parts.flatMap((c, i) => (i ? [<span class="sep">|</span>, c] : [c]))}
    </div>
  );
}
