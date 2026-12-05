//! The Looped DeepSeek-V4.1-Flash adapter (sliderforthewin/Looped-DeepSeek-V4.1-Flash, MIT; docs/ports/looped-deepseek41.md):
//! layers 0..23 once, the core layers 24..35 T times - each extra pass entered through the workspace entry (anchor = the
//! streams after layer 23, the previous pass's output) with the core LoRAs on and its own window of raw keys - LoopCD-Hidden
//! on the last pass's output, then layers 36..39 once with the coda LoRAs (36, 37) on. Opt-in: `NS_DS41_LOOP` = T >= 2 with
//! `NS_DS41_LOOP_DIR` (the adapter's folder: loop.json, entry.safetensors, core/ and coda/); T = 1 or unset is the stock
//! model (nothing of this is loaded).
//!
//! Here: the settings, loop.json, the host-side layout (A transposed, tanh of the gates) and the upload. The pass schedule is
//! the engine's (`Ds41::run_layers`), the row-wise steps the silo's (`silo/loop.cpp`). The math is the vLLM plugin's
//! (`vllm_loop/dsv41_loop/math_ops.py`: entry_apply, loop_cd, lora_delta) in float32.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_llm::{Error, Result};

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// Which pass output LoopCD extrapolates away from: the one before the last (`prev`, the plugin's default) or pass 0's
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CdRef {
    Prev,
    First,
}

/// The loop's settings (the engine's options)
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// T: the core layers' passes in all (2..=8)
    pub passes: usize,
    /// the adapter's folder (loop.json beside entry.safetensors, core/, coda/)
    pub dir: PathBuf,
    /// LoopCD-Hidden's weight (0: off; the plugin's default 0, its README's T = 3 recipe 0.3)
    pub omega: f32,
    pub cd_ref: CdRef,
    /// the LoRAs left off (NS_DS41_LOOP_NO_LORA=1: the plugin's DSV41_LOOP_DISABLE_LORA ablation)
    pub no_lora: bool,
}

/// The loop's settings from the environment: None when `NS_DS41_LOOP` is unset or 1 (the stock model)
pub fn settings() -> Result<Option<Settings>> {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    parse_settings(get("NS_DS41_LOOP").as_deref(), get("NS_DS41_LOOP_DIR").as_deref(), get("NS_DS41_LOOP_OMEGA").as_deref(),
                   get("NS_DS41_LOOP_CD_REF").as_deref(), get("NS_DS41_LOOP_NO_LORA").as_deref())
}

pub fn parse_settings(t: Option<&str>, dir: Option<&str>, omega: Option<&str>, cd_ref: Option<&str>, no_lora: Option<&str>) -> Result<Option<Settings>> {
    let passes: usize = match t {
        None => return Ok(None),
        Some(v) => v.trim().parse().map_err(|_| e(format!("NS_DS41_LOOP={v}: the passes, 1 to 8")))?,
    };
    if !(1..=8).contains(&passes) {
        return Err(e(format!("NS_DS41_LOOP={passes}: the passes, 1 to 8")));
    }
    if passes == 1 {
        return Ok(None);
    }
    let dir = dir.ok_or_else(|| e("NS_DS41_LOOP > 1 needs NS_DS41_LOOP_DIR (the adapter's folder, with loop.json)"))?;
    let omega = match omega {
        None => 0.0,
        Some(v) => {
            let w: f32 = v.trim().parse().map_err(|_| e(format!("NS_DS41_LOOP_OMEGA={v}: a number")))?;
            if !w.is_finite() {
                return Err(e(format!("NS_DS41_LOOP_OMEGA={v}: a finite number")));
            }
            w
        }
    };
    let cd_ref = match cd_ref.map(str::trim) {
        None | Some("prev") => CdRef::Prev,
        Some("first") => CdRef::First,
        Some(v) => return Err(e(format!("NS_DS41_LOOP_CD_REF={v}: prev or first"))),
    };
    // the folder, or a file in it (a card names its loop.json: `{loop_json}`)
    let mut dir = PathBuf::from(dir);
    if dir.extension().is_some_and(|x| x == "json") {
        dir = dir.parent().map(Path::to_path_buf).unwrap_or_default();
    }
    Ok(Some(Settings { passes, dir, omega, cd_ref, no_lora: no_lora.is_some_and(|v| v.trim() == "1") }))
}

/// loop.json (`sushi-dsv41-loop-v1`)
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    /// the core layers [start, end)
    pub core: (u64, u64),
    /// the passes it was trained for: entries 1..passes-1 (a deeper loop reuses the last)
    pub passes: usize,
    pub hidden: usize,
    pub hc: usize,
    pub entry_rank: usize,
    pub lora_rank: usize,
    pub lora_scale: f32,
    /// the LoRAs on at T = 1 too (a "control" checkpoint: not the stock model at T = 1)
    pub control: bool,
    pub delta_rms_match: bool,
}

impl Meta {
    pub fn parse(text: &str) -> Result<Meta> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|x| e(format!("loop.json: {x}")))?;
        let fmt = v.get("format").and_then(|x| x.as_str()).unwrap_or("");
        if !fmt.contains("dsv41-loop") {
            return Err(e(format!("loop.json: format {fmt:?}, not a DeepSeek-V4.1 loop export")));
        }
        let core = v.get("core").and_then(|x| x.as_array()).filter(|a| a.len() == 2).ok_or_else(|| e("loop.json: no core [start, end]"))?;
        let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| e(format!("loop.json: no {k}")));
        let m = Meta {
            core: (core[0].as_u64().unwrap_or(0), core[1].as_u64().unwrap_or(0)),
            passes: u("passes")?,
            hidden: u("hidden")?,
            hc: u("hc_mult")?,
            entry_rank: u("entry_rank")?,
            lora_rank: u("lora_rank")?,
            lora_scale: v.get("lora_scale").and_then(|x| x.as_f64()).unwrap_or(2.0) as f32,
            control: v.get("control").and_then(|x| x.as_bool()).unwrap_or(false),
            delta_rms_match: v.get("delta_rms_match").and_then(|x| x.as_bool()).unwrap_or(false),
        };
        if m.core.0 >= m.core.1 || m.passes < 2 {
            return Err(e(format!("loop.json: core {:?}, passes {}", m.core, m.passes)));
        }
        Ok(m)
    }
}

/// The pass schedule of layers [first, end) of a run: (layer, pass) - the core layers T times, everything else once
pub fn schedule(first: u64, end: u64, core: (u64, u64), passes: usize) -> Vec<(u64, usize)> {
    let mut v = Vec::new();
    let mut l = first;
    while l < end {
        if l == core.0 && core.1 <= end {
            for p in 0..passes {
                v.extend((core.0..core.1).map(|c| (c, p)));
            }
            l = core.1;
        } else {
            v.push((l, 0));
            l += 1;
        }
    }
    v
}

/// The entry slot of extra pass p (1..): the trained slots clamped (the plugin's `entry_for_pass`)
pub fn entry_slot(pass: usize, trained: usize) -> usize {
    pass.min(trained - 1)
}

/// A row-major [rows][cols] matrix transposed
pub fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0f32; a.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = a[r * cols + c];
        }
    }
    t
}

/// The projections a layer's LoRAs add to (the plugin's sites)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    QA,
    Kv,
    QB,
    OA,
    OB,
    ShGate,
    ShUp,
    ShDown,
}

const SITES: [(Site, &str); 7] = [(Site::QA, "attn.linears.wq_a"), (Site::Kv, "attn.linears.wkv"), (Site::QB, "attn.linears.wq_b"), (Site::OB, "attn.linears.wo_b"),
                                  (Site::ShGate, "ffn.shared_experts.w1"), (Site::ShUp, "ffn.shared_experts.w3"), (Site::ShDown, "ffn.shared_experts.w2")];

/// One LoRA on the GPU: A transposed ([groups][r][inp]), B ([groups][r][out]); y += scale (x . A) . B, per group
pub struct Lora {
    pub at: DevBuf,
    pub b: DevBuf,
    pub inp: usize,
    pub out: usize,
    pub r: usize,
    pub groups: usize,
    pub scale: f32,
}

/// A workspace entry slot on the GPU: A transposed [r][2d], B [r][d], tanh(gs) [hc][d], gm [hc][d] (tanh(gm) with delta_rms_match)
pub struct Entry {
    pub at: DevBuf,
    pub b: DevBuf,
    pub tgs: DevBuf,
    pub gm: DevBuf,
    pub r: usize,
    /// gs and gm all zero: the pass enters with the anchor
    pub zero: bool,
}

/// The adapter on the GPUs
pub struct Looped {
    pub set: Settings,
    pub meta: Meta,
    /// (layer, site) -> its LoRA, on the layer's GPU
    pub loras: HashMap<(u64, Site), Lora>,
    /// entry slots 1..meta.passes (index slot - 1), on the core's GPU
    pub entries: Vec<Entry>,
    /// the coda layers with LoRAs
    pub coda: Vec<u64>,
}

fn upload(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    let b = DevBuf::f32(gpu, v.len())?;
    b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(b)
}

fn st(p: &Path) -> Result<SafeTensors> {
    SafeTensors::open(p).map_err(|x| e(x.0))
}

/// A part's adapter LoRAs (core/ or coda/): layer -> its sites' (A [inp][r], B [r][out]) host tensors, groups stacked for o_a
#[allow(clippy::type_complexity)]
fn read_part(dir: &Path) -> Result<Vec<(u64, Site, Vec<f32>, Vec<f32>, usize, usize, usize, usize)>> {
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("adapter_config.json")).map_err(|x| e(format!("{}: {x}", dir.display())))?)
        .map_err(|x| e(format!("{}/adapter_config.json: {x}", dir.display())))?;
    let layers: Vec<u64> = cfg.get("adapter_layers").and_then(|x| x.as_array()).ok_or_else(|| e("adapter_config.json: no adapter_layers"))?
        .iter().filter_map(|x| x.as_u64()).collect();
    let groups = cfg.get("wo_a_groups").and_then(|x| x.as_u64()).unwrap_or(8) as usize;
    let f = st(&dir.join("adapter.safetensors"))?;
    let shape = |n: &str| -> Result<Vec<usize>> { Ok(f.tensor(n).ok_or_else(|| e(format!("{}: no {n}", dir.display())))?.shape.iter().map(|x| *x as usize).collect()) };
    let mut out = Vec::new();
    for l in layers {
        for (site, name) in SITES {
            let (ka, kb) = (format!("blocks.{l}.{name}.lora_a"), format!("blocks.{l}.{name}.lora_b"));
            let (sa, sb) = (shape(&ka)?, shape(&kb)?);
            if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[0] {
                return Err(e(format!("{ka}: shapes {sa:?} / {sb:?}")));
            }
            out.push((l, site, f.f32(&ka).map_err(|x| e(x.0))?, f.f32(&kb).map_err(|x| e(x.0))?, sa[0], sb[1], sa[1], 1));
        }
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let (mut inp, mut o, mut r) = (0, 0, 0);
        for gi in 0..groups {
            let (ka, kb) = (format!("blocks.{l}.attn.linears.wo_a.g{gi}.lora_a"), format!("blocks.{l}.attn.linears.wo_a.g{gi}.lora_b"));
            let (sa, sb) = (shape(&ka)?, shape(&kb)?);
            (inp, o, r) = (sa[0], sb[1], sa[1]);
            a.extend(f.f32(&ka).map_err(|x| e(x.0))?);
            b.extend(f.f32(&kb).map_err(|x| e(x.0))?);
        }
        out.push((l, Site::OA, a, b, inp, o, r, groups));
    }
    Ok(out)
}

/// The adapter read and put on the GPUs: each layer's LoRAs on `gpu_of(layer)`, the entries on the core's
pub fn load(set: Settings, gpu_of: &dyn Fn(u64) -> Arc<Gpu>, hidden: usize, log: &mut dyn FnMut(String)) -> Result<Looped> {
    let meta = Meta::parse(&std::fs::read_to_string(set.dir.join("loop.json")).map_err(|x| e(format!("{}/loop.json: {x}", set.dir.display())))?)?;
    if meta.hidden != hidden {
        return Err(e(format!("the adapter is for hidden {}, the model has {hidden}", meta.hidden)));
    }
    if meta.control {
        return Err(e("a control adapter (LoRAs on at T = 1) is not supported"));
    }
    let core_gpu = gpu_of(meta.core.0);
    let ef = st(&set.dir.join("entry.safetensors"))?;
    let (d, hc) = (meta.hidden, meta.hc);
    let mut entries = Vec::new();
    for q in 1..meta.passes {
        let a = ef.f32(&format!("entry.p{q}.a")).map_err(|x| e(x.0))?;
        let b = ef.f32(&format!("entry.p{q}.b")).map_err(|x| e(x.0))?;
        let gs = ef.f32(&format!("entry.p{q}.gs")).map_err(|x| e(x.0))?;
        let gm = ef.f32(&format!("entry.p{q}.gm")).map_err(|x| e(x.0))?;
        let r = meta.entry_rank;
        if a.len() != 2 * d * r || b.len() != r * d || gs.len() != hc * d || gm.len() != hc * d {
            return Err(e(format!("entry.p{q}: sizes {} {} {} {}", a.len(), b.len(), gs.len(), gm.len())));
        }
        let zero = gs.iter().all(|x| *x == 0.0) && gm.iter().all(|x| *x == 0.0);
        let tgs: Vec<f32> = gs.iter().map(|x| x.tanh()).collect();
        let gm: Vec<f32> = if meta.delta_rms_match { gm.iter().map(|x| x.tanh()).collect() } else { gm };
        entries.push(Entry { at: upload(&core_gpu, &transpose(&a, 2 * d, r))?, b: upload(&core_gpu, &b)?, tgs: upload(&core_gpu, &tgs)?,
                             gm: upload(&core_gpu, &gm)?, r, zero });
    }
    let mut loras = HashMap::new();
    let mut coda = Vec::new();
    let mut bytes = 0usize;
    if !set.no_lora {
        for part in ["core", "coda"] {
            let dir = set.dir.join(part);
            if !dir.join("adapter_config.json").is_file() {
                continue;
            }
            for (l, site, a, b, inp, out, r, groups) in read_part(&dir)? {
                if part == "core" && !(meta.core.0..meta.core.1).contains(&l) || part == "coda" && l < meta.core.1 {
                    return Err(e(format!("{part}: layer {l} outside its place (core {:?})", meta.core)));
                }
                if part == "coda" && !coda.contains(&l) {
                    coda.push(l);
                }
                let gpu = gpu_of(l);
                // A per group [inp][r] -> [r][inp]
                let at: Vec<f32> = (0..groups).flat_map(|gi| transpose(&a[gi * inp * r..(gi + 1) * inp * r], inp, r)).collect();
                bytes += (at.len() + b.len()) * 4;
                loras.insert((l, site), Lora { at: upload(&gpu, &at)?, b: upload(&gpu, &b)?, inp, out, r, groups, scale: meta.lora_scale });
            }
        }
    }
    log(format!("the Looped adapter {}: T = {}, core layers {}..{}, {} entry slot(s){}, {} LoRAs ({:.1} MiB){}, LoopCD omega {} ({:?})", set.dir.display(), set.passes,
                meta.core.0, meta.core.1, entries.len(), if meta.delta_rms_match { " (delta rms-matched)" } else { "" }, loras.len(), bytes as f64 / (1 << 20) as f64,
                if coda.is_empty() { String::new() } else { format!(", coda LoRAs on {coda:?}") }, set.omega, set.cd_ref));
    Ok(Looped { set, meta, loras, entries, coda })
}

impl Looped {
    /// Layer l's LoRAs are on in pass `pass`: a core layer's in the extra passes, a coda layer's always (T > 1 here)
    pub fn lora_on(&self, l: u64, pass: usize) -> bool {
        if (self.meta.core.0..self.meta.core.1).contains(&l) { pass >= 1 } else { self.coda.contains(&l) }
    }
    pub fn lora(&self, l: u64, pass: usize, site: Site) -> Option<&Lora> {
        if self.lora_on(l, pass) { self.loras.get(&(l, site)) } else { None }
    }
    /// The cache fingerprint's part: a checkpoint made under one loop is never mounted under another
    pub fn fingerprint(&self) -> String {
        format!(" loop={} dir={} omega={} ref={:?} lora={}", self.set.passes, self.set.dir.display(), self.set.omega, self.set.cd_ref, !self.set.no_lora)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_t1_or_unset_is_the_stock_model() {
        assert_eq!(parse_settings(None, Some("/x"), None, None, None).unwrap(), None);
        assert_eq!(parse_settings(Some("1"), None, None, None, None).unwrap(), None);
        assert!(parse_settings(Some("2"), None, None, None, None).is_err());
        assert!(parse_settings(Some("9"), Some("/x"), None, None, None).is_err());
        let s = parse_settings(Some("3"), Some("/x"), Some("0.3"), Some("first"), None).unwrap().unwrap();
        assert_eq!((s.passes, s.omega, s.cd_ref, s.no_lora), (3, 0.3, CdRef::First, false));
        assert!(parse_settings(Some("2"), Some("/x"), None, Some("last"), None).is_err());
        assert_eq!(parse_settings(Some("2"), Some("/m/loop/loop.json"), None, None, None).unwrap().unwrap().dir, PathBuf::from("/m/loop"));
    }

    #[test]
    fn loop_json_of_the_published_root_checkpoint() {
        let j = r#"{"format": "sushi-dsv41-loop-v1", "core": [24, 36], "coda": [36, 37], "passes": 3, "entry_rank": 128, "hidden": 5120,
                    "hc_mult": 4, "lora_rank": 16, "lora_scale": 2.0, "control": false, "delta_rms_match": false}"#;
        let m = Meta::parse(j).unwrap();
        assert_eq!((m.core, m.passes, m.hidden, m.hc, m.entry_rank, m.lora_rank, m.lora_scale, m.control, m.delta_rms_match),
                   ((24, 36), 3, 5120, 4, 128, 16, 2.0, false, false));
        assert!(Meta::parse(r#"{"format": "other"}"#).is_err());
    }

    #[test]
    fn the_schedule_repeats_the_core_and_nothing_else() {
        let s = schedule(20, 40, (24, 36), 2);
        assert_eq!(s.len(), 4 + 12 * 2 + 4);
        assert_eq!(&s[..5], &[(20, 0), (21, 0), (22, 0), (23, 0), (24, 0)]);
        assert_eq!(s[16], (24, 1));
        assert_eq!(s[27], (35, 1));
        assert_eq!(s[28], (36, 0));
        // a run without the whole core (it never is: the engine refuses a split inside it) runs its layers once
        assert_eq!(schedule(0, 20, (24, 36), 3), (0..20).map(|l| (l, 0)).collect::<Vec<_>>());
        assert_eq!(schedule(0, 40, (24, 36), 1), (0..40).map(|l| (l, 0)).collect::<Vec<_>>());
    }

    #[test]
    fn entry_slots_clamp_to_the_trained_passes() {
        assert_eq!((entry_slot(1, 3), entry_slot(2, 3), entry_slot(5, 3)), (1, 2, 2));
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let a = [1., 2., 3., 4., 5., 6.];
        assert_eq!(transpose(&a, 2, 3), vec![1., 4., 2., 5., 3., 6.]);
    }
}
