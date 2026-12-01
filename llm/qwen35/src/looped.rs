//! The Looped Qwen3.8-27B adapter (sliderforthewin/Looped-Qwen3.8-27B, MIT; docs/ports/looped-qwen38.md): the frozen
//! model's layers 24..39 run T times, the extra passes with a workspace entry, a cross-pass mixer before each layer, pass-
//! gated rank-16 LoRAs and their own caches; the first coda layers carry their own LoRAs; LoopCD-Hidden extrapolates the
//! last pass's output before the coda. Opt-in (`NS_Q35_LOOP` = T >= 2 with `NS_Q35_LOOP_ADAPTER`); T = 1 is the stock model.
//!
//! Here: the settings, the checkpoint's metadata, the gates folded per pass (as the vLLM plugin's `PreFolded*` modules
//! and `fold_lora_pair` do at load), the DeltaNet value heads put in the GGUF's order, the upload. The forward pass is the
//! engine's (`Qwen35::pass_eager_or_graphed`), the row-wise steps the silo's (`silo/loop.cpp`).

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
    /// the adapter checkpoint (ckpt_*.safetensors; its .json beside it)
    pub adapter: PathBuf,
    /// LoopCD-Hidden's weight when set (else the checkpoint's, else 0.15 at T >= 3 and 0 below)
    pub omega: Option<f32>,
    pub cd_ref: CdRef,
}

/// The loop's settings from the environment: None when `NS_Q35_LOOP` is unset or 1 (the stock model)
pub fn settings() -> Result<Option<Settings>> {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    parse_settings(get("NS_Q35_LOOP").as_deref(), get("NS_Q35_LOOP_ADAPTER").as_deref(), get("NS_Q35_LOOP_OMEGA").as_deref(),
                   get("NS_Q35_LOOP_CD_REF").as_deref())
}

pub fn parse_settings(t: Option<&str>, adapter: Option<&str>, omega: Option<&str>, cd_ref: Option<&str>) -> Result<Option<Settings>> {
    let passes: usize = match t {
        None => return Ok(None),
        Some(v) => v.trim().parse().map_err(|_| e(format!("NS_Q35_LOOP={v}: the passes, 1 to 8")))?,
    };
    if !(1..=8).contains(&passes) {
        return Err(e(format!("NS_Q35_LOOP={passes}: the passes, 1 to 8")));
    }
    if passes == 1 {
        return Ok(None);
    }
    let adapter = adapter.ok_or_else(|| e("NS_Q35_LOOP > 1 needs NS_Q35_LOOP_ADAPTER (the loop's ckpt_*.safetensors)"))?;
    let omega = match omega {
        None => None,
        Some(v) => {
            let w: f32 = v.trim().parse().map_err(|_| e(format!("NS_Q35_LOOP_OMEGA={v}: a number")))?;
            if !w.is_finite() {
                return Err(e(format!("NS_Q35_LOOP_OMEGA={v}: a finite number")));
            }
            Some(w)
        }
    };
    let cd_ref = match cd_ref.map(str::trim) {
        None | Some("prev") => CdRef::Prev,
        Some("first") => CdRef::First,
        Some(v) => return Err(e(format!("NS_Q35_LOOP_CD_REF={v}: prev or first"))),
    };
    Ok(Some(Settings { passes, adapter: PathBuf::from(adapter), omega, cd_ref }))
}

/// The checkpoint's loop_config (its .json; the plugin's `resolve_loop_config` defaults where a field is missing)
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub core_start: usize,
    pub core_end: usize,
    pub lora_alpha: f32,
    pub per_pass: bool,
    pub coda_layers: usize,
    pub t_max: Option<usize>,
    pub omega: Option<f32>,
}

impl Meta {
    pub fn parse(text: &str) -> Result<Meta> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|x| e(format!("the adapter's json: {x}")))?;
        let lc = v.get("loop_config").unwrap_or(&v);
        let u = |k: &str, d: usize| lc.get(k).and_then(|x| x.as_u64()).map_or(d, |x| x as usize);
        let mode = lc.get("mode").and_then(|x| x.as_str()).unwrap_or("gated_workspace");
        if mode != "gated_workspace" {
            return Err(e(format!("the adapter's mode {mode}: only gated_workspace is ported")));
        }
        let t_max = v.get("T_max").or_else(|| lc.get("T_max")).or_else(|| lc.get("t_max")).and_then(|x| x.as_u64()).map(|x| x as usize);
        let omega = v.get("loop_cd_omega").or_else(|| lc.get("loop_cd_omega")).and_then(|x| x.as_f64()).map(|x| x as f32);
        let m = Meta {
            core_start: u("core_start", 24),
            core_end: u("core_end", 40),
            lora_alpha: lc.get("lora_alpha").and_then(|x| x.as_f64()).unwrap_or(32.0) as f32,
            per_pass: lc.get("per_pass_conditioning").and_then(|x| x.as_bool()).unwrap_or(true),
            coda_layers: u("coda_lora_layers", 12),
            t_max,
            omega,
        };
        if m.core_start >= m.core_end {
            return Err(e(format!("the adapter's core layers {}..{}", m.core_start, m.core_end)));
        }
        Ok(m)
    }

    /// The highest pass-gate slot used (the plugin's `_effective_max_slot`: T_max - 2 when the checkpoint names T_max)
    pub fn max_slot(&self) -> Option<usize> {
        self.t_max.filter(|t| *t >= 2).map(|t| t - 2)
    }
}

/// LoopCD-Hidden's weight: the setting, else the checkpoint's, else 0.15 from three passes on (the plugin's default)
pub fn omega_for(passes: usize, set: Option<f32>, meta: Option<f32>) -> f32 {
    set.or(meta).unwrap_or(if passes >= 3 { 0.15 } else { 0.0 })
}

/// A pass gate's slot: `idx` clamped to the slots there are and to `max_slot` (`_clamp_slot`)
pub fn slot(idx: usize, n_slots: usize, max_slot: Option<usize>) -> usize {
    let mut cap = n_slots.saturating_sub(1);
    if let Some(m) = max_slot {
        cap = cap.min(m);
    }
    idx.min(cap)
}

/// Pass p's (1..T) slots: (p - 1, T - 1 - p), each clamped
pub fn pass_slots(p: usize, passes: usize, n_slots: usize, max_slot: Option<usize>) -> (usize, usize) {
    (slot(p - 1, n_slots, max_slot), slot(passes - 1 - p, n_slots, max_slot))
}

/// The DeltaNet value heads' order: GGUF position -> Hugging Face position, for `k_heads` key heads with `per_k` value
/// heads each, heads of `hd` (llama.cpp's `_reorder_v_heads`: HF groups the value heads by key head, the GGUF tiles them;
/// GGUF head j * k_heads + k is HF head k * per_k + j)
pub fn v_perm(k_heads: usize, per_k: usize, hd: usize) -> Vec<usize> {
    let mut p = Vec::with_capacity(k_heads * per_k * hd);
    for j in 0..per_k {
        for k in 0..k_heads {
            for d in 0..hd {
                p.push((k * per_k + j) * hd + d);
            }
        }
    }
    p
}

/// A LoRA pair folded for one pass: A [rank, in] as it is, B_eff [out, rank] = B * (gate * scale) (`fold_lora_pair`;
/// gate 1 + pass_delta[pi] + rem_delta[ri], or 1)
pub fn fold_b(b: &[f32], rank: usize, gate: Option<(&[f32], &[f32])>, scale: f32) -> Vec<f32> {
    let g: Vec<f32> = (0..rank).map(|j| match gate {
        Some((pd, rd)) => 1.0 + pd[j] + rd[j],
        None => 1.0,
    } * scale).collect();
    b.chunks_exact(rank).flat_map(|row| row.iter().zip(&g).map(|(v, s)| v * s).collect::<Vec<_>>()).collect()
}

/// A [rows, w] matrix with column c scaled by norm[c]: (x / rms(x) * norm) . A^T = (x / rms(x)) . (A * norm)^T
pub fn fold_norm_cols(a: &[f32], norm: &[f32]) -> Vec<f32> {
    a.chunks_exact(norm.len()).flat_map(|row| row.iter().zip(norm).map(|(v, w)| v * w).collect::<Vec<_>>()).collect()
}

/// The rows of a [rows, w] matrix taken in the order `order` (row i of the result = row order[i])
pub fn rows_in(m: &[f32], w: usize, order: &[usize]) -> Vec<f32> {
    order.iter().flat_map(|&r| m[r * w..(r + 1) * w].iter().copied()).collect()
}

/// The columns of a [rows, w] matrix taken in the order `order`
pub fn cols_in(m: &[f32], w: usize, order: &[usize]) -> Vec<f32> {
    m.chunks_exact(w).flat_map(|row| order.iter().map(|&c| row[c]).collect::<Vec<_>>()).collect()
}

/// A projection's LoRA on the GPU: A [rank, inp] (shared by the passes), B_eff [out, rank] (this pass's gates folded in)
pub struct Lora {
    pub a: Arc<DevBuf>,
    pub b: DevBuf,
    pub rank: usize,
    pub inp: usize,
    pub out: usize,
}

/// A layer's LoRAs, by the engine's matrices (DeltaNet qkv / beta / alpha / out, attention q / k / v / o, FFN gate / up /
/// down; the FFN gate's only from an adapter set by `Qwen35::set_lora`)
#[derive(Default)]
pub struct LayerLoras {
    pub qkv: Option<Lora>,
    pub beta: Option<Lora>,
    pub alpha: Option<Lora>,
    pub out: Option<Lora>,
    pub q: Option<Lora>,
    pub k: Option<Lora>,
    pub v: Option<Lora>,
    pub o: Option<Lora>,
    pub gate: Option<Lora>,
    pub up: Option<Lora>,
    pub down: Option<Lora>,
}

/// A core layer's cross-pass mixer: its mix_b [H, rank] (its mix_a, its norm's weight folded in, is a slice of
/// `Looped::mix_a_all`; the gates are the pass's)
pub struct Mixer {
    pub b: DevBuf,
}

/// One extra pass's folded gates and LoRAs
pub struct PassSet {
    /// the entry's tanh(g_state) and g_mix [H]
    pub gs: DevBuf,
    pub gm: DevBuf,
    /// per core layer the mixer's gamma and delta_kappa [H]
    pub mg: Vec<DevBuf>,
    pub mdk: Vec<DevBuf>,
    /// per core layer its LoRAs
    pub loras: Vec<LayerLoras>,
}

pub struct Looped {
    pub set: Settings,
    pub meta: Meta,
    /// LoopCD-Hidden's weight (0: off)
    pub omega: f32,
    pub cs: usize,
    pub ce: usize,
    /// the entry's and the mixers' rank (128)
    pub rank: usize,
    pub entry_norm_s: DevBuf,
    pub entry_norm_a: DevBuf,
    /// entry_a's columns for ns and for na ([rank, H] each), entry_b [H, rank]
    pub entry_as: DevBuf,
    pub entry_aa: DevBuf,
    pub entry_b: DevBuf,
    pub mixers: Vec<Mixer>,
    /// every core layer's mix_a with its norm's weight folded into the columns, stacked: [layers x rank, H]. The 16
    /// mixers of a pass read the same m_prev: one RMS (no weight) and one product a pass, not 16 of each
    pub mix_a_all: DevBuf,
    pub passes: Vec<PassSet>,
    /// layers ce.. : their LoRAs (T > 1)
    pub coda: Vec<LayerLoras>,
    pub bytes: u64,
}

/// The model's shapes the adapter must fit
pub struct Shape<'a> {
    pub layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub full: &'a dyn Fn(usize) -> bool,
    /// DeltaNet: key heads, value heads, head size (128); attention: q rows (with the gate), kv rows, o's input
    pub k_heads: usize,
    pub v_heads: usize,
    pub state: usize,
    pub q_rows: usize,
    pub kv_rows: usize,
    pub att: usize,
}

/// A safetensors checkpoint's GPU bytes for T passes (float32: every tensor once, the LoRA B's once a pass)
pub fn gpu_bytes(path: &Path, passes: usize) -> Result<u64> {
    let st = SafeTensors::open(path).map_err(|x| e(x.0))?;
    let mut b = 0u64;
    for t in &st.tensors {
        let n = t.elements() * 4;
        if t.name.ends_with("_pass") || t.name.ends_with("_rem") || t.name.ends_with("pass_delta") || t.name.ends_with("rem_delta") {
            continue;
        }
        // a LoRA's B and a mixer's gates once a pass
        let per_pass = t.name.ends_with(".lora_b") || t.name.ends_with("mixer.gamma") || t.name.ends_with("mixer.delta_kappa");
        if t.name.starts_with("core_steps.") && per_pass {
            b += n * (passes - 1) as u64;
        } else {
            b += n;
        }
    }
    // the entry's folded gates, a pair a pass
    let ne = st.tensor("workspace_entry.g_state_base").map_or(0, |t| t.elements());
    Ok(b + 2 * ne * 4 * (passes - 1) as u64)
}

pub(crate) fn up(gpu: &Arc<Gpu>, v: &[f32], bytes: &mut u64) -> Result<DevBuf> {
    let b = DevBuf::f32(gpu, v.len().max(1))?;
    b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    *bytes += (v.len() * 4) as u64;
    Ok(b)
}

/// What a projection is in the checkpoint: its key, the engine's matrix, its (in, out), and how its heads move
#[derive(Clone, Copy)]
enum Fix {
    None,
    /// the value rows of qkv (after 2 x key dim) in heads of 128
    QkvRows,
    /// rows in heads of 1 (beta, alpha)
    HeadRows,
    /// out_proj's columns in heads of 128
    OutCols,
}

impl Looped {
    pub fn load(set: Settings, shape: &Shape, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Looped> {
        let jp = set.adapter.with_extension("json");
        let meta = match std::fs::read_to_string(&jp) {
            Ok(t) => Meta::parse(&t)?,
            Err(_) => {
                log(format!("qwen35: no {} beside the adapter: the plugin's defaults", jp.display()));
                Meta::parse("{}")?
            }
        };
        let (cs, ce) = (meta.core_start, meta.core_end);
        if ce > shape.layers || (shape.full)(cs) || !(shape.full)(ce - 1) {
            return Err(e(format!("the adapter's core layers {cs}..{ce} do not fit the model's {} layers (whole blocks of four)", shape.layers)));
        }
        let st = SafeTensors::open(&set.adapter).map_err(|x| e(x.0))?;
        let f = |n: &str| st.f32(n).map_err(|x| e(x.0));
        let ne = shape.n_embd;
        let t = set.passes;
        let omega = omega_for(t, set.omega, meta.omega);
        let max_slot = meta.max_slot();
        let mut bytes = 0u64;
        // the entry: its two norms, entry_a split into its ns and na columns, entry_b
        let ea = f("workspace_entry.entry_a")?;
        let rank = ea.len() / (2 * ne);
        if rank == 0 || ea.len() != rank * 2 * ne {
            return Err(e(format!("workspace_entry.entry_a: {} values, not [rank, {}]", ea.len(), 2 * ne)));
        }
        let (mut a_s, mut a_a) = (Vec::with_capacity(rank * ne), Vec::with_capacity(rank * ne));
        for row in ea.chunks_exact(2 * ne) {
            a_s.extend_from_slice(&row[..ne]);
            a_a.extend_from_slice(&row[ne..]);
        }
        let entry_as = up(gpu, &a_s, &mut bytes)?;
        let entry_aa = up(gpu, &a_a, &mut bytes)?;
        let entry_b = up(gpu, &f("workspace_entry.entry_b")?, &mut bytes)?;
        let entry_norm_s = up(gpu, &f("workspace_entry.norm_s.weight")?, &mut bytes)?;
        let entry_norm_a = up(gpu, &f("workspace_entry.norm_a.weight")?, &mut bytes)?;
        let vec_at = |name: &str, i: usize| -> Result<Vec<f32>> {
            let all = f(name)?;
            Ok(all[i * ne..(i + 1) * ne].to_vec())
        };
        let gates = |base: &str, pass: &str, rem: &str, pi: usize, ri: usize| -> Result<Vec<f32>> {
            let mut g = f(base)?;
            if meta.per_pass && st.tensor(pass).is_some() {
                let (p, r) = (vec_at(pass, pi)?, vec_at(rem, ri)?);
                for ((x, a), b) in g.iter_mut().zip(&p).zip(&r) {
                    *x = *x + a + b;
                }
            }
            Ok(g)
        };
        let n_slots = |name: &str| st.tensor(name).map_or(1, |x| x.shape.first().copied().unwrap_or(1) as usize);
        // the mixers (shared by the passes)
        let mut mixers = Vec::with_capacity(ce - cs);
        let mut a_all = Vec::new();
        for i in 0..ce - cs {
            let p = format!("core_steps.{i}.mixer.");
            let (w, a) = (f(&format!("{p}norm.weight"))?, f(&format!("{p}mix_a"))?);
            if a.len() != rank * ne || w.len() != ne {
                return Err(e(format!("{p}mix_a / norm: {} and {} values, not [{rank}, {ne}] and [{ne}]", a.len(), w.len())));
            }
            a_all.extend(fold_norm_cols(&a, &w));
            mixers.push(Mixer { b: up(gpu, &f(&format!("{p}mix_b"))?, &mut bytes)? });
        }
        let mix_a_all = up(gpu, &a_all, &mut bytes)?;
        // a layer's LoRA targets: (checkpoint key, slot in LayerLoras, in, out, fix)
        let per_k = shape.v_heads / shape.k_heads;
        let qkv_perm: Vec<usize> = {
            let qk = 2 * shape.k_heads * shape.state;
            (0..qk).chain(v_perm(shape.k_heads, per_k, shape.state).into_iter().map(|i| qk + i)).collect()
        };
        let head_perm = v_perm(shape.k_heads, per_k, 1);
        let out_perm = v_perm(shape.k_heads, per_k, shape.state);
        let targets = |full: bool| -> Vec<(&'static str, usize, usize, usize, Fix)> {
            let mut v = if full {
                vec![("self_attn.q_proj", 4, ne, shape.q_rows, Fix::None), ("self_attn.k_proj", 5, ne, shape.kv_rows, Fix::None),
                     ("self_attn.v_proj", 6, ne, shape.kv_rows, Fix::None), ("self_attn.o_proj", 7, shape.att, ne, Fix::None)]
            } else {
                vec![("linear_attn.in_proj_qkv", 0, ne, 2 * shape.k_heads * shape.state + shape.v_heads * shape.state, Fix::QkvRows),
                     ("linear_attn.in_proj_b", 1, ne, shape.v_heads, Fix::HeadRows), ("linear_attn.in_proj_a", 2, ne, shape.v_heads, Fix::HeadRows),
                     ("linear_attn.out_proj", 3, shape.v_heads * shape.state, ne, Fix::OutCols)]
            };
            v.push(("mlp.up_proj", 8, ne, shape.n_ff, Fix::None));
            v.push(("mlp.down_proj", 9, shape.n_ff, ne, Fix::None));
            v
        };
        let scale_of = |rank: usize| if rank > 0 && meta.lora_alpha > 0.0 { meta.lora_alpha / rank as f32 } else { 1.0 };
        // one layer's LoRAs: A read once (shared), B folded for each gate given
        let layer_loras = |prefix: &str, full: bool, gates: &[Option<(usize, usize)>], bytes: &mut u64| -> Result<Vec<LayerLoras>> {
            let mut out: Vec<LayerLoras> = (0..gates.len()).map(|_| LayerLoras::default()).collect();
            for (key, slot, inp, outd, fix) in targets(full) {
                let (ka, kb) = (format!("{prefix}.{key}.lora_a"), format!("{prefix}.{key}.lora_b"));
                if st.tensor(&ka).is_none() || st.tensor(&kb).is_none() {
                    continue;
                }
                let (a, b) = (f(&ka)?, f(&kb)?);
                let r = a.len() / inp.max(1);
                if r == 0 || a.len() != r * inp || b.len() != outd * r {
                    return Err(e(format!("{ka} / {kb}: {} and {} values, not [r, {inp}] and [{outd}, r]", a.len(), b.len())));
                }
                let a = match fix {
                    Fix::OutCols => cols_in(&a, inp, &out_perm),
                    _ => a,
                };
                let b = match fix {
                    Fix::QkvRows => rows_in(&b, r, &qkv_perm),
                    Fix::HeadRows => rows_in(&b, r, &head_perm),
                    _ => b,
                };
                let a = Arc::new(up(gpu, &a, bytes)?);
                let (kp, kr) = (format!("{prefix}.{key}.pass_delta"), format!("{prefix}.{key}.rem_delta"));
                let have = meta.per_pass && st.tensor(&kp).is_some() && st.tensor(&kr).is_some();
                let (pd, rd) = if have { (f(&kp)?, f(&kr)?) } else { (Vec::new(), Vec::new()) };
                let ns = n_slots(&kp);
                for (j, g) in gates.iter().enumerate() {
                    let gate = match (g, have) {
                        (Some((p, t)), true) => {
                            let (pi, ri) = pass_slots(*p, *t, ns, max_slot);
                            Some((&pd[pi * r..(pi + 1) * r], &rd[ri * r..(ri + 1) * r]))
                        }
                        _ => None,
                    };
                    let be = fold_b(&b, r, gate, scale_of(r));
                    let l = Lora { a: a.clone(), b: up(gpu, &be, bytes)?, rank: r, inp, out: outd };
                    let ll = &mut out[j];
                    match slot {
                        0 => ll.qkv = Some(l),
                        1 => ll.beta = Some(l),
                        2 => ll.alpha = Some(l),
                        3 => ll.out = Some(l),
                        4 => ll.q = Some(l),
                        5 => ll.k = Some(l),
                        6 => ll.v = Some(l),
                        7 => ll.o = Some(l),
                        8 => ll.up = Some(l),
                        _ => ll.down = Some(l),
                    }
                }
            }
            Ok(out)
        };
        // the core layers' LoRAs, one set a pass
        let pass_gates: Vec<Option<(usize, usize)>> = (1..t).map(|p| Some((p, t))).collect();
        let mut by_layer: Vec<Vec<LayerLoras>> = Vec::with_capacity(ce - cs);
        for i in 0..ce - cs {
            by_layer.push(layer_loras(&format!("core_steps.{i}.layer"), (shape.full)(cs + i), &pass_gates, &mut bytes)?);
        }
        let mut passes = Vec::with_capacity(t - 1);
        for p in 1..t {
            let ns = n_slots("workspace_entry.g_state_pass");
            let (pi, ri) = pass_slots(p, t, ns, max_slot);
            let gs: Vec<f32> = gates("workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", pi, ri)?
                .into_iter().map(f32::tanh).collect();
            let gm = gates("workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", pi, ri)?;
            let (mut mg, mut mdk) = (Vec::new(), Vec::new());
            for i in 0..ce - cs {
                let pf = format!("core_steps.{i}.mixer.");
                let ns = n_slots(&format!("{pf}gamma_pass"));
                let (pi, ri) = pass_slots(p, t, ns, max_slot);
                mg.push(up(gpu, &gates(&format!("{pf}gamma"), &format!("{pf}gamma_pass"), &format!("{pf}gamma_rem"), pi, ri)?, &mut bytes)?);
                mdk.push(up(gpu, &gates(&format!("{pf}delta_kappa"), &format!("{pf}dkappa_pass"), &format!("{pf}dkappa_rem"), pi, ri)?, &mut bytes)?);
            }
            let loras = by_layer.iter_mut().map(|v| std::mem::take(&mut v[p - 1])).collect();
            passes.push(PassSet { gs: up(gpu, &gs, &mut bytes)?, gm: up(gpu, &gm, &mut bytes)?, mg, mdk, loras });
        }
        // the coda's LoRAs (no pass gates)
        let n_coda = meta.coda_layers.min(shape.layers - ce);
        let mut coda = Vec::with_capacity(n_coda);
        for j in 0..n_coda {
            coda.push(layer_loras(&format!("coda.{j}"), (shape.full)(ce + j), &[None], &mut bytes)?.pop().unwrap_or_default());
        }
        let n_loras = passes.iter().flat_map(|p| &p.loras).chain(&coda).map(|l| {
            [&l.qkv, &l.beta, &l.alpha, &l.out, &l.q, &l.k, &l.v, &l.o, &l.up, &l.down].iter().filter(|x| x.is_some()).count()
        }).sum::<usize>();
        log(format!("qwen35: looped - layers {cs}-{} run {t} times ({}), LoopCD omega {omega}{}, {n_loras} LoRAs folded, {:.2} GiB of adapter",
                    ce - 1, set.adapter.display(), if set.cd_ref == CdRef::First { " (ref: pass 0)" } else { "" }, bytes as f64 / (1u64 << 30) as f64));
        Ok(Looped { set, meta, omega, cs, ce, rank, entry_norm_s, entry_norm_a, entry_as, entry_aa, entry_b, mixers, mix_a_all, passes, coda, bytes })
    }

    pub fn passes(&self) -> usize {
        self.set.passes
    }

    /// The order a pass runs the layers in: (layer, pass) - 0..ce, then cs..ce for each extra pass, then ce..
    pub fn schedule(&self, layers: usize) -> Vec<(usize, usize)> {
        schedule(layers, self.cs, self.ce, self.set.passes)
    }

    /// The LoRAs of layer `l` in pass `p` (the coda's in pass 0 past the core)
    pub fn loras(&self, l: usize, p: usize) -> Option<&LayerLoras> {
        if p > 0 {
            return self.passes.get(p - 1).and_then(|s| s.loras.get(l - self.cs));
        }
        if l >= self.ce {
            return self.coda.get(l - self.ce);
        }
        None
    }

    /// For the cache fingerprint: what changes a checkpoint's contents
    pub fn fingerprint(&self) -> String {
        fingerprint(&self.set, self.omega)
    }
}

/// What a looped engine's checkpoints depend on beyond the stock model's (the cache fingerprint's loop part): the passes,
/// the adapter file, LoopCD's weight and reference - a prompt cache made under one setting is never mounted under another
pub fn fingerprint(set: &Settings, omega: f32) -> String {
    let name = set.adapter.file_name().map_or(String::new(), |n| n.to_string_lossy().to_string());
    let parent = set.adapter.parent().and_then(|p| p.file_name()).map_or(String::new(), |n| n.to_string_lossy().to_string());
    format!("loop{} {parent}/{name} cd{}{}", set.passes, omega, if set.cd_ref == CdRef::First { " first" } else { "" })
}

/// `Looped::schedule` as a function of the layer counts
pub fn schedule(layers: usize, cs: usize, ce: usize, passes: usize) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..ce).map(|l| (l, 0)).collect();
    for p in 1..passes {
        v.extend((cs..ce).map(|l| (l, p)));
    }
    v.extend((ce..layers).map(|l| (l, 0)));
    v
}

/// NS_Q35_LOOP_MTP: the calibrated MTP head's safetensors (model-mtp.safetensors: 15 bfloat16 tensors, `mtp.*`)
pub fn mtp_path() -> Option<PathBuf> {
    std::env::var("NS_Q35_LOOP_MTP").ok().filter(|v| !v.trim().is_empty()).map(PathBuf::from)
}

/// An MLX-convention norm weight: the stored values when their mean is at least 0.5, else 1 + them (speculative.py's
/// `_fixup_mtp_rmsnorm_offsets`: Hugging Face keeps Qwen3.5's norms as offsets from 1)
pub fn norm_fixup(w: &mut [f32]) {
    let mean = w.iter().map(|v| *v as f64).sum::<f64>() / w.len().max(1) as f64;
    if mean < 0.5 {
        for v in w.iter_mut() {
            *v += 1.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_off_unless_two_or_more_passes() {
        assert_eq!(parse_settings(None, None, None, None).unwrap(), None);
        assert_eq!(parse_settings(Some("1"), Some("/a.safetensors"), None, None).unwrap(), None);
        assert!(parse_settings(Some("3"), None, None, None).is_err());
        assert!(parse_settings(Some("9"), Some("/a"), None, None).is_err());
        assert!(parse_settings(Some("x"), Some("/a"), None, None).is_err());
        assert!(parse_settings(Some("3"), Some("/a"), Some("nan"), None).is_err());
        assert!(parse_settings(Some("3"), Some("/a"), None, Some("last")).is_err());
        let s = parse_settings(Some("3"), Some("/m/ckpt.safetensors"), Some("0.25"), Some("first")).unwrap().unwrap();
        assert_eq!((s.passes, s.omega, s.cd_ref), (3, Some(0.25), CdRef::First));
    }

    #[test]
    fn omega_defaults_as_the_plugin() {
        assert_eq!(omega_for(2, None, None), 0.0);
        assert_eq!(omega_for(3, None, None), 0.15);
        assert_eq!(omega_for(4, None, Some(0.2)), 0.2);
        assert_eq!(omega_for(3, Some(0.0), Some(0.2)), 0.0);
    }

    #[test]
    fn the_checkpoints_json() {
        let v31 = r#"{"version": 2, "loop_config": {"core_start": 24, "core_end": 40, "num_passes": 4, "mode": "gated_workspace",
            "lora_alpha": 32.0, "coda_lora_layers": 12, "per_pass_conditioning": true, "max_passes": 8}, "step": 200, "T_max": 4}"#;
        let m = Meta::parse(v31).unwrap();
        assert_eq!((m.core_start, m.core_end, m.coda_layers, m.t_max, m.max_slot()), (24, 40, 12, Some(4), Some(2)));
        let v3 = r#"{"loop_config": {"core_start": 24, "core_end": 40, "mode": "gated_workspace"}, "step": 250}"#;
        assert_eq!(Meta::parse(v3).unwrap().max_slot(), None);
        assert!(Meta::parse(r#"{"loop_config": {"mode": "residual"}}"#).is_err());
    }

    #[test]
    fn pass_slots_clamp() {
        // T = 3, 7 slots: pass 1 (0, 1), pass 2 (1, 0)
        assert_eq!(pass_slots(1, 3, 7, None), (0, 1));
        assert_eq!(pass_slots(2, 3, 7, None), (1, 0));
        // T = 6 with T_max 4 (cap 2): pass 5 -> (2, 0), pass 1 -> (0, 2)
        assert_eq!(pass_slots(5, 6, 7, Some(2)), (2, 0));
        assert_eq!(pass_slots(1, 6, 7, Some(2)), (0, 2));
        assert_eq!(slot(9, 7, None), 6);
    }

    #[test]
    fn value_heads_tiled_as_llama_cpp() {
        // 2 key heads with 3 value heads each: HF [k0v0 k0v1 k0v2 k1v0 k1v1 k1v2] -> GGUF [k0v0 k1v0 k0v1 k1v1 k0v2 k1v2]
        assert_eq!(v_perm(2, 3, 1), vec![0, 3, 1, 4, 2, 5]);
        // heads of 2 values: each head's values stay together
        assert_eq!(v_perm(2, 2, 2), vec![0, 1, 4, 5, 2, 3, 6, 7]);
        // a permutation
        let mut p = v_perm(16, 3, 128);
        p.sort();
        assert_eq!(p, (0..16 * 3 * 128).collect::<Vec<_>>());
    }

    #[test]
    fn lora_folding() {
        // B [2, 2], gate (1 + 0.5 + 0.25, 1 + 0 - 1), scale 2
        let b = [1.0, 1.0, 2.0, 3.0];
        let f = fold_b(&b, 2, Some((&[0.5, 0.0], &[0.25, -1.0])), 2.0);
        assert_eq!(f, vec![3.5, 0.0, 7.0, 0.0]);
        assert_eq!(fold_b(&b, 2, None, 2.0), vec![2.0, 2.0, 4.0, 6.0]);
        assert_eq!(rows_in(&[1.0, 2.0, 3.0, 4.0], 2, &[1, 0]), vec![3.0, 4.0, 1.0, 2.0]);
        assert_eq!(cols_in(&[1.0, 2.0, 3.0, 4.0], 2, &[1, 0]), vec![2.0, 1.0, 4.0, 3.0]);
        // the mixer's norm weight folded into mix_a's columns
        assert_eq!(fold_norm_cols(&[1.0, 2.0, 3.0, 4.0], &[2.0, 0.5]), vec![2.0, 1.0, 6.0, 2.0]);
    }

    #[test]
    fn schedule_runs_the_core_again() {
        assert_eq!(schedule(6, 2, 4, 1), vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]);
        assert_eq!(schedule(6, 2, 4, 3), vec![(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0), (5, 0)]);
        // the 27B at T = 3: 64 + 2 x 16 layers
        assert_eq!(schedule(64, 24, 40, 3).len(), 96);
    }

    #[test]
    fn prompt_caches_name_the_loop() {
        // CONTRIBUTING rule 1: checkpoints of one loop setting are never mounted under another
        let s = |t: &str, a: &str, r: Option<&str>| parse_settings(Some(t), Some(a), None, r).unwrap().unwrap();
        let v31 = "/m/looped/v3.1/ckpt_200.safetensors";
        let base = fingerprint(&s("3", v31, None), 0.15);
        assert_eq!(base, "loop3 v3.1/ckpt_200.safetensors cd0.15");
        assert_ne!(base, fingerprint(&s("2", v31, None), 0.15));
        assert_ne!(base, fingerprint(&s("3", "/m/looped/ckpt_final.safetensors", None), 0.15));
        assert_ne!(base, fingerprint(&s("3", v31, None), 0.0));
        assert_ne!(base, fingerprint(&s("3", v31, Some("first")), 0.15));
    }

    #[test]
    fn mtp_norm_offsets() {
        let mut a = vec![0.1f32, -0.1, 0.2];
        norm_fixup(&mut a);
        assert!(a.iter().zip([1.1f32, 0.9, 1.2]).all(|(x, y)| (x - y).abs() < 1e-6));
        let mut b = vec![1.0f32, 0.9];
        norm_fixup(&mut b);
        assert_eq!(b, vec![1.0, 0.9]);
    }
}
