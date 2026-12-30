//! Ling-3.3's pictures on the cards (`vision.rs` has the host half): the vision tower over a picture's patches, its rows
//! into the trunk's input, the pictures' spans in a session and the M-RoPE rotations of their cells.
//!
//! **Memory.** The tower runs on the first card in the prompt arena, which a prompt pass has anyway (3.0 GiB at 4,096-row
//! chunks; the tower's scratch for a 1,024-position picture is ~0.4 GiB): its weights go into the arena a layer at a time
//! and the patches through the blocks there, so it adds no VRAM to the card's peak - the trunk's tiers keep theirs. Its
//! weights are held between pictures in pinned host memory (0.84 GiB: half matrices, float32 vectors, the two temporal
//! patch kernels summed), loaded by the first picture and given back after `NS_L3_VISION_IDLE_S` with none (default 300;
//! 0: never held - each picture reads them from the file), held only while MemAvailable keeps `NS_L3_VISION_RAM_GIB` (9)
//! beside them (the prompt cache's checkpoints share the host). A picture's rows (float32 [span][4096], 16 MB at 1,024
//! positions) are kept with the picture, so a later pass over the same ids - a follow-up turn the prompt cache does not
//! hold - writes them over the embedding rows without the tower.
//!
//! **Positions.** A session keeps its pictures' spans; a pass's rows take `vision::RopeAt`: text rows at consecutive
//! positions keep the text kernels (deepseek2's rotation at the shifted start), rows with a picture's cells the picture
//! kernels (`kernels/llm/ling3/l3v.h`): each rotated pair by one of the row's (t, h, w). The latent cache's rows and the
//! indexer's pooled keys likewise (a pool rotated at its first cell's position, as llama.cpp-xylo's kpool inputs).

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_gguf::Gguf;

use super::{e, Card, Ling, Result, Session};
use crate::ffi;
use crate::vision::{self, Img, RopeAt, Span, Vision};

type G = *mut c_void;

/// The kernels the pictures take, bound by name from the language kind's library: the vision tower's (qwen35's
/// `ns_q35_vit_*`, the glm5next engine's batched products and conversions - Qwen3-VL's tower, as Qwen4's vision runs it)
/// and this engine's own M-RoPE rotations (l3v.h)
pub(super) struct Api {
    to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    vit_ln: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    vit_bias_act: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, c_int) -> c_int,
    vit_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    vit_heads: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    #[allow(clippy::type_complexity)]
    gemm_batch: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    gemm_batch_nn: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    softmax_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    #[allow(clippy::type_complexity)]
    pub(super) rope3: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, i64, *const i32, i64, f32, *mut f32, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub(super) kv_store3: unsafe extern "C" fn(G, *const f32, *const f32, f32, *mut u16, i64, i64, i64, i64, *const i32, i64, f32) -> c_int,
    #[allow(clippy::type_complexity)]
    pub(super) pool_keys3: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64, i64, i64, f32, f32, *const i32, i64) -> c_int,
}

pub(super) fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|x| x.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuild it: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in q35.h / glm.h / l3v.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            to_f16: sym!("ns_to_f16"),
            gemm_f16: sym!("ns_gemm_f16"),
            add: sym!("ns_add"),
            vit_ln: sym!("ns_q35_vit_ln"),
            vit_bias_act: sym!("ns_q35_vit_bias_act"),
            vit_rope: sym!("ns_q35_vit_rope"),
            vit_heads: sym!("ns_q35_vit_heads"),
            gemm_batch: sym!("ns_gemm_batch"),
            gemm_batch_nn: sym!("ns_gemm_batch_nn"),
            softmax_rows: sym!("ns_q35_softmax_rows"),
            rope3: sym!("ns_llm_ling3_rope3"),
            kv_store3: sym!("ns_llm_ling3_kv_store3"),
            pool_keys3: sym!("ns_llm_ling3_pool_keys3"),
        })
    })
    .as_ref()
    .map_err(|x| nextsycl_core::Error(x.clone()))
}

/// The tower's work memory: what a layer's weights and the blocks take, and what each patch adds (its rows of 1152 through
/// the block: x, the normed rows, q / k / v, the turned keys, the attention's output, their half copies)
pub(super) const VIT_FIXED: usize = 192 << 20;
pub(super) const VIT_PER_PATCH: usize = 1152 * 4 * 8;

/// NS_L3_VISION_IDLE_S: the seconds the tower's weights stay in pinned host memory with no picture (default 300; 0: not
/// held, each picture reads them from the file)
pub(super) fn idle() -> Duration {
    Duration::from_secs_f64(std::env::var("NS_L3_VISION_IDLE_S").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(300.0))
}

/// NS_L3_VISION_RAM_GIB: the MemAvailable the held weights leave the box (default 9 GiB): they are held only when that much
/// stays available beside them, and given back when it falls below (the prompt cache's checkpoints grow, another job runs)
pub(super) fn ram_floor() -> usize {
    (std::env::var("NS_L3_VISION_RAM_GIB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(9.0) * (1u64 << 30) as f64) as usize
}

/// The tower's weights held between pictures: one pinned block on the first card's context, a tensor's bytes by name
struct Held {
    buf: HostBuf,
    at: HashMap<String, (usize, usize)>,
    last: Instant,
}

/// The pictures' state in the engine: the tower's file and settings, its held weights, and a watcher that gives them back
pub(super) struct Pics {
    pub vis: Vision,
    held: Arc<Mutex<Option<Held>>>,
}

/// The patch kernel the tower uses: both temporal kernels summed (a still picture is the same frame twice)
const PATCH: &str = "v.patch_embd.sum";

/// The tower's tensors by name: (name, half matrix)
fn names(layers: usize) -> Vec<(String, bool)> {
    let mut v = Vec::new();
    for l in 0..layers {
        for (s, h) in [("ln1.weight", false), ("ln1.bias", false), ("ln2.weight", false), ("ln2.bias", false), ("attn_qkv.weight", true), ("attn_qkv.bias", false),
                       ("attn_out.weight", true), ("attn_out.bias", false), ("ffn_up.weight", true), ("ffn_up.bias", false), ("ffn_down.weight", true), ("ffn_down.bias", false)] {
            v.push((format!("v.blk.{l}.{s}"), h));
        }
    }
    for (s, h) in [("mm.input_norm.weight", false), ("mm.input_norm.bias", false), ("mm.0.weight", true), ("mm.0.bias", false), ("mm.2.weight", true), ("mm.2.bias", false),
                   ("v.patch_embd.bias", false)] {
        v.push((s.to_string(), h));
    }
    v
}

fn gib(n: usize) -> f64 {
    n as f64 / (1u64 << 30) as f64
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A tensor's bytes as the tower takes them: half for matrices, float32 for vectors; the summed patch kernel half
fn tensor_bytes(vis: &Vision, name: &str, half: bool) -> Result<Vec<u8>> {
    if name == PATCH {
        let mut w = vision::floats(&vis.file, "v.patch_embd.weight")?;
        if vis.file.tensor("v.patch_embd.weight.1").is_some() {
            for (p, q) in w.iter_mut().zip(vision::floats(&vis.file, "v.patch_embd.weight.1")?) {
                *p += q;
            }
        }
        return Ok(w.iter().flat_map(|v| vision::f32_to_f16(*v).to_le_bytes()).collect());
    }
    Ok(if half { vision::halves(&vis.file, name)? } else { f32_bytes(&vision::floats(&vis.file, name)?) })
}

impl Pics {
    /// The pictures for `f` when it is a VL file (rope sections) with an mmproj beside it (NS_L3_VISION); `arena` the
    /// first card's prompt arena, which bounds a picture's patches
    pub(super) fn open(f: &Gguf, n_embd: usize, n_rot: usize, arena: usize, log: &mut dyn FnMut(String)) -> Option<Box<Pics>> {
        let sec_hw = vision::sections_hw(f, n_rot)?;
        let path = vision::sidecar(&f.paths[0])?;
        let room = arena.saturating_sub(VIT_FIXED) / VIT_PER_PATCH / 4;
        let most = vision::max_tokens().min(room);
        match Vision::open(&path, f, n_embd, most, sec_hw) {
            Ok(vis) => {
                log(format!("the vision tower {} ({} blocks of {}; pictures of up to {most} positions; weights held {:.0} s after a picture)", path.display(), vis.cfg.layers,
                            vis.cfg.dim, idle().as_secs_f64()));
                let held: Arc<Mutex<Option<Held>>> = Arc::new(Mutex::new(None));
                Self::watch(Arc::downgrade(&held));
                Some(Box::new(Pics { vis, held }))
            }
            Err(x) => {
                log(format!("the vision file {} is not read ({}): no pictures", path.display(), x.0));
                None
            }
        }
    }

    /// The watcher: gives the held weights back after `idle()` with no picture, or when MemAvailable falls below
    /// `ram_floor()` (until the engine is dropped)
    fn watch(held: Weak<Mutex<Option<Held>>>) {
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(2));
            let Some(h) = held.upgrade() else { return };
            let mut g = h.lock().unwrap();
            let why = match g.as_ref() {
                Some(w) if w.last.elapsed() >= idle() => Some(format!("idle {:.0} s", idle().as_secs_f64())),
                Some(_) if crate::store::mem_available() < ram_floor() => {
                    Some(format!("MemAvailable {:.1} GiB, under {:.1}", gib(crate::store::mem_available()), gib(ram_floor())))
                }
                _ => None,
            };
            if let Some(why) = why {
                let n = g.take().map_or(0, |w| w.buf.len);
                eprintln!("[the vision tower's weights given back ({why}): {:.2} GiB of pinned host memory]", gib(n));
            }
        });
    }

    /// The tensors the weights hold and the bytes of each (from the file's table: halves for matrices, float32 vectors)
    fn held_layout(&self) -> Result<Vec<(String, bool, usize)>> {
        names(self.vis.cfg.layers).into_iter().chain(std::iter::once((PATCH.to_string(), true))).map(|(name, h)| {
            let t = self.vis.file.tensor(if name == PATCH { "v.patch_embd.weight" } else { &name }).ok_or_else(|| e(format!("the vision file has no {name}")))?;
            Ok((name, h, t.elements() as usize * if h { 2 } else { 4 }))
        }).collect()
    }

    /// The weights into pinned host memory on `gpu`'s context, a tensor at a time (nothing but the block and one tensor in
    /// host memory at once)
    fn hold(&self, gpu: &Arc<Gpu>, layout: &[(String, bool, usize)]) -> Result<Held> {
        let t0 = Instant::now();
        let total = layout.iter().fold(0usize, |t, (_, _, n)| t.next_multiple_of(256) + n);
        let mut buf = HostBuf::new(gpu, total)?;
        let mut at = HashMap::new();
        let mut off = 0usize;
        {
            let dst = buf.as_mut_slice();
            for (name, h, n) in layout {
                let b = tensor_bytes(&self.vis, name, *h)?;
                if b.len() != *n {
                    return Err(e(format!("{name}: {} bytes, {n} expected", b.len())));
                }
                off = off.next_multiple_of(256);
                dst[off..off + b.len()].copy_from_slice(&b);
                at.insert(name.clone(), (off, b.len()));
                off += b.len();
            }
        }
        eprintln!("[the vision tower's weights held: {:.2} GiB of pinned host memory in {:.2} s; given back after {:.0} s with no picture, or under MemAvailable {:.1} GiB]",
                  gib(total), t0.elapsed().as_secs_f64(), idle().as_secs_f64(), gib(ram_floor()));
        Ok(Held { buf, at, last: Instant::now() })
    }

    /// A picture's rows [span][out]: the vision tower over its patches on `gpu`, in the arena `a` (reset first: the caller
    /// has nothing in it), kept with the picture once made
    pub(super) fn encode(&self, gpu: &Arc<Gpu>, a: &Arena, img: &Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let k = api()?;
        let vis = &self.vis;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let t0 = Instant::now();
        let (c, pl, raw) = (&vis.cfg, img.plan, gpu.raw());
        let (n, dim, nh, ff) = (pl.n(), c.dim, c.heads, c.ff);
        let hd = dim / nh;
        let kp = 3 * c.patch * c.patch;
        a.reset();
        if a.len() < VIT_FIXED + n * VIT_PER_PATCH {
            return Err(e(format!("a picture of {n} patches past the prompt arena ({} MiB): NS_L3_IMAGE_TOKENS", a.len() >> 20)));
        }
        let mut held = self.held.lock().unwrap();
        if held.is_none() && !idle().is_zero() {
            // held when MemAvailable keeps its floor beside them; else read from the file for this picture
            let layout = self.held_layout()?;
            let need = layout.iter().map(|x| x.2).sum::<usize>() + ram_floor();
            let avail = crate::store::mem_available();
            if avail >= need {
                *held = Some(self.hold(gpu, &layout)?);
            } else {
                eprintln!("[the vision tower's weights read from the file for this picture: MemAvailable {:.1} GiB, {:.1} needed to hold them]", gib(avail), gib(need));
            }
        }
        let t_hold = t0.elapsed().as_secs_f64();
        // a tensor's bytes in the arena: from the held block (a copy on the card's queue), else from the file
        let get = |name: &str, half: bool, len: usize| -> Result<DevBuf> {
            let bytes = len * if half { 2 } else { 4 };
            let d = a.bytes(bytes)?;
            match held.as_ref().and_then(|h| h.at.get(name).map(|p| (h, *p))) {
                Some((h, (off, n))) => {
                    if n != bytes {
                        return Err(e(format!("{name}: {n} bytes held, {bytes} expected")));
                    }
                    d.copy_within(0, &h.buf.device_view(off, n)?, 0, n)?;
                }
                None => {
                    let b = tensor_bytes(vis, name, half)?;
                    if b.len() != bytes {
                        return Err(e(format!("{name}: {} bytes, {bytes} expected", b.len())));
                    }
                    d.write(0, &b)?;
                }
            }
            Ok(d)
        };
        let half = |name: &str, len: usize| get(name, true, len);
        let float = |name: &str, len: usize| get(name, false, len);
        // y [rows, nn] = x [rows, kk] . w^T (+ bias, then act): x to half, the half product
        let lin = |x: &DevBuf, rows: usize, kk: usize, w: &DevBuf, nn: usize, b: Option<&DevBuf>, act: i32, y: &DevBuf| -> Result<()> {
            let m = a.mark();
            let xh = a.bytes(rows * kk * 2)?;
            // SAFETY: x [rows, kk] float32 -> half; y [rows, nn] = xh . w^T (w [nn, kk] half); then y's bias and act.
            unsafe {
                ffi::check((k.to_f16)(raw, x.fp(), xh.ptr().cast(), (rows * kk) as i64), "vit to half")?;
                ffi::check((k.gemm_f16)(raw, rows as i64, nn as i64, kk as i64, xh.ptr().cast(), kk as i64, w.ptr().cast(), y.fp(), nn as i64, 0), "vit gemm")?;
                ffi::check((k.vit_bias_act)(raw, y.fp(), b.map_or(std::ptr::null(), |b| b.fp()), rows as i64, nn as i64, act), "vit bias")?;
            }
            a.rewind(m);
            Ok(())
        };
        let ln = |x: &DevBuf, w: &DevBuf, b: &DevBuf, y: &DevBuf, rows: usize, cc: usize| -> Result<()> {
            // SAFETY: rows of cc floats each.
            ffi::check(unsafe { (k.vit_ln)(raw, x.fp(), w.fp(), b.fp(), y.fp(), rows as i64, cc as i64, c.eps) }, "vit norm")
        };
        let add = |y: &DevBuf, x: &DevBuf, len: usize| -> Result<()> {
            // SAFETY: len floats each.
            ffi::check(unsafe { (k.add)(raw, y.fp(), x.fp(), len as i64) }, "vit add")
        };
        // NS_L3_VISION_DUMP=PREFIX: the patches, the stream after the embedding and some blocks, and the rows as raw float32
        let dump = std::env::var("NS_L3_VISION_DUMP").ok();
        let tap = |name: &str, v: &[f32]| -> Result<()> {
            if let Some(pre) = &dump {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(v)).map_err(|x| e(format!("NS_L3_VISION_DUMP: {x}")))?;
            }
            Ok(())
        };
        tap("patches", &px)?;
        // the patches: one product with both frames' kernels summed, the bias, the learned positions
        let x = a.f32(n * dim)?;
        {
            let m = a.mark();
            let pw = half(PATCH, dim * kp)?;
            let xin = a.f32(n * kp)?;
            xin.write(0, &f32_bytes(&px))?;
            let pb = float("v.patch_embd.bias", dim)?;
            lin(&xin, n, kp, &pw, dim, Some(&pb), 0, &x)?;
            let pe = a.f32(n * dim)?;
            pe.write(0, &f32_bytes(&vision::positions(&vis.table, &pl, c)))?;
            add(&x, &pe, n * dim)?;
            a.rewind(m);
        }
        if dump.is_some() {
            tap("embed", &x.to_f32()?)?;
        }
        let cs = a.f32(n * hd)?;
        cs.write(0, &f32_bytes(&vision::rotary(&pl, c)))?;
        let h = a.f32(n * dim)?;
        let qkv = a.f32(n * 3 * dim)?;
        let kh = a.f32(n * dim)?;
        let att = a.f32(n * dim)?;
        let lm = a.mark();
        let wbytes = 2 * (3 * dim * dim + dim * dim + 2 * dim * ff) + 4 * (3 * dim + 2 * dim + ff + 4 * dim);
        // what is left for the blocks of rows: the attention's scores (heads x rows x n) and the MLP's (rows x ff, and its
        // half copy)
        let left = a.len().saturating_sub(lm + wbytes + (8 << 20));
        let rb = (left / (4 * nh * n + 4 * dim)).clamp(1, n);
        let mb = (left / (6 * ff + 2 * dim)).clamp(1, n);
        let scale = 1.0 / (hd as f32).sqrt();
        for l in 0..c.layers {
            a.rewind(lm);
            let p = |s: &str| format!("v.blk.{l}.{s}");
            let (n1w, n1b) = (float(&p("ln1.weight"), dim)?, float(&p("ln1.bias"), dim)?);
            let (n2w, n2b) = (float(&p("ln2.weight"), dim)?, float(&p("ln2.bias"), dim)?);
            let (wqkv, bqkv) = (half(&p("attn_qkv.weight"), 3 * dim * dim)?, float(&p("attn_qkv.bias"), 3 * dim)?);
            let (wo, bo) = (half(&p("attn_out.weight"), dim * dim)?, float(&p("attn_out.bias"), dim)?);
            let (wu, bu) = (half(&p("ffn_up.weight"), ff * dim)?, float(&p("ffn_up.bias"), ff)?);
            let (wd, bd) = (half(&p("ffn_down.weight"), dim * ff)?, float(&p("ffn_down.bias"), dim)?);
            ln(&x, &n1w, &n1b, &h, n, dim)?;
            lin(&h, n, dim, &wqkv, 3 * dim, Some(&bqkv), 0, &qkv)?;
            // SAFETY: qkv [n][3 dim], cs [n][hd / 2][2], kh [nh][n][hd].
            ffi::check(unsafe { (k.vit_rope)(raw, qkv.fp(), n as i64, nh as i64, hd as i64, cs.fp(), kh.fp()) }, "vit rope")?;
            let bm = a.mark();
            let sc = a.f32(nh * rb * n)?;
            let ob = a.f32(rb * dim)?;
            for r0 in (0..n).step_by(rb) {
                let r = rb.min(n - r0);
                // per head: s = q k^T (q a head's columns of qkv's rows, k its [n][hd]), softmax, then s v (v in qkv's rows)
                // into the head's columns of att
                // SAFETY: the batch products over the views named; the scores [nh][r][n].
                unsafe {
                    ffi::check((k.gemm_batch)(raw, nh as i64, r as i64, n as i64, hd as i64, qkv.fp().add(r0 * 3 * dim), (3 * dim) as i64, hd as i64,
                                              kh.fp(), (n * hd) as i64, sc.fp(), n as i64, (r * n) as i64, 0), "vit scores")?;
                    ffi::check((k.softmax_rows)(raw, sc.fp(), (nh * r) as i64, n as i64, scale), "vit softmax")?;
                    ffi::check((k.gemm_batch_nn)(raw, nh as i64, r as i64, hd as i64, n as i64, sc.fp(), n as i64, (r * n) as i64,
                                                 qkv.fp().add(2 * dim), (3 * dim) as i64, hd as i64, ob.fp(), hd as i64, (r * hd) as i64, 0), "vit values")?;
                    // (oneMKL takes no interleaved outputs: each head's [r][hd] apart, then into att's rows)
                    ffi::check((k.vit_heads)(raw, ob.fp(), nh as i64, r as i64, hd as i64, att.fp().add(r0 * dim)), "vit heads")?;
                }
            }
            a.rewind(bm);
            lin(&att, n, dim, &wo, dim, Some(&bo), 0, &h)?;
            add(&x, &h, n * dim)?;
            ln(&x, &n2w, &n2b, &h, n, dim)?;
            let mid = a.f32(mb * ff)?;
            for r0 in (0..n).step_by(mb) {
                let r = mb.min(n - r0);
                lin(&h.view(r0 * dim * 4, r * dim * 4)?, r, dim, &wu, ff, Some(&bu), 1, &mid)?;
                lin(&mid, r, ff, &wd, dim, Some(&bd), 0, &att.view(r0 * dim * 4, r * dim * 4)?)?;
            }
            add(&x, &att, n * dim)?;
            if dump.is_some() && (l == 0 || l == c.layers / 2 || l + 1 == c.layers) {
                tap(&format!("blk{l}"), &x.to_f32()?)?;
            }
        }
        a.rewind(lm);
        // the merger: the norm of each patch, a unit's 4 patches (4 rows in a row) as one row, mm.0 with GELU (erf), mm.2
        let (nw, nb) = (float("mm.input_norm.weight", dim)?, float("mm.input_norm.bias", dim)?);
        ln(&x, &nw, &nb, &h, n, dim)?;
        if dump.is_some() {
            tap("merger_norm", &h.to_f32()?)?;
        }
        let (u, ku, out) = (n / 4, 4 * dim, c.out);
        let m0 = vis.file.tensor("mm.0.weight").map_or(0, |t| t.shape.first().copied().unwrap_or(0) as usize);
        if m0 == 0 || u * m0 > n * 3 * dim || u * out > n * dim {
            return Err(e(format!("mm.0: {m0} rows, rows of {out}: past the tower's scratch")));
        }
        let (w0, b0) = (half("mm.0.weight", m0 * ku)?, float("mm.0.bias", m0)?);
        // in q / k / v's memory (n x 3 dim): the units' rows of mm.0, then the rows
        let mid = qkv.view(0, u * m0 * 4)?;
        lin(&h, u, ku, &w0, m0, Some(&b0), 2, &mid)?;
        let (w2, b2) = (half("mm.2.weight", out * m0)?, float("mm.2.bias", out)?);
        let rows = att.view(0, u * out * 4)?;
        lin(&mid, u, m0, &w2, out, Some(&b2), 0, &rows)?;
        let rows = Arc::new(rows.to_f32()?);
        a.reset();
        if let Some(w) = held.as_mut() {
            w.last = Instant::now();
        }
        drop(held);
        tap("rows", &rows)?;
        eprintln!("[a picture of {} x {} pixels: {} x {} patches -> {} x {} positions in {:.3} s (the weights held in {:.3} s of it)]", pl.w, pl.h, pl.gh, pl.gw, pl.lh, pl.lw,
                  t0.elapsed().as_secs_f64(), t_hold);
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}

impl Ling<'_> {
    /// The vision tower's file and the pictures handed in, when the model has one beside it
    pub fn vision(&self) -> Option<&Vision> {
        self.pics.as_ref().map(|p| &p.vis)
    }

    /// The rows of every picture among `tokens` made (`Pics::encode`), on the first card in its arena (a pass's first
    /// work: nothing in the arena yet)
    pub(super) fn image_rows_for(&self, tokens: &[u32]) -> Result<()> {
        let p = self.pics.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_L3_VISION: the model's mmproj file)"))?;
        let cd = &self.cards[0];
        let mut seen = Vec::new();
        for &t in tokens.iter().filter(|t| vision::is_image(**t)) {
            let key = vision::key_of(t);
            if !seen.contains(&key) {
                seen.push(key);
                p.encode(&cd.gpu, cd.ar(), &*p.vis.image(t)?)?;
            }
        }
        Ok(())
    }

    /// Whether `tokens` hold a picture's cells (a session with pictures takes their spans; the pass its tower first)
    pub(super) fn has_pictures(&self, tokens: &[u32]) -> bool {
        self.pics.is_some() && tokens.iter().any(|t| vision::is_image(*t))
    }

    /// The pictures' spans of the cells `tokens` take from p0 on: each picture's first cell opens its span (a pass that
    /// begins inside one finds it among the session's)
    pub(super) fn add_spans(&self, s: &mut Session, p0: usize, tokens: &[u32]) -> Result<()> {
        let p = self.pics.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_L3_VISION: the model's mmproj file)"))?;
        for (i, &t) in tokens.iter().enumerate() {
            if !vision::is_image(t) {
                continue;
            }
            let k = vision::pos_of(t);
            if k == 0 {
                let sp = Span::of(p0 + i, &p.vis.image(t)?.plan);
                if !s.spans.contains(&sp) {
                    s.spans.retain(|x| x.start < sp.start);
                    s.spans.push(sp);
                }
            } else if !s.spans.iter().any(|x| x.start + k == p0 + i && k < x.len) {
                return Err(e(format!("a picture's cell {k} at {} without its first cell before it", p0 + i)));
            }
        }
        Ok(())
    }

    /// The pictures' rows written over the embedding rows `x` ([t][n_embd]) at their cells among `tokens`
    pub(super) fn put_images(&self, tokens: &[u32], x: &DevBuf) -> Result<()> {
        let p = self.pics.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_L3_VISION: the model's mmproj file)"))?;
        let ne = self.g.n_embd as usize;
        let mut i = 0;
        while i < tokens.len() {
            if !vision::is_image(tokens[i]) {
                i += 1;
                continue;
            }
            // a run of one picture's cells, one after another in its span
            let (key, k0) = (vision::key_of(tokens[i]), vision::pos_of(tokens[i]));
            let mut j = i + 1;
            while j < tokens.len() && vision::is_image(tokens[j]) && vision::key_of(tokens[j]) == key && vision::pos_of(tokens[j]) == k0 + (j - i) {
                j += 1;
            }
            let rows = p.vis.image(tokens[i])?.rows.lock().unwrap().clone().ok_or_else(|| e("a picture's rows not made"))?;
            let (a, b) = (k0 * ne, (k0 + j - i) * ne);
            if b > rows.len() {
                return Err(e(format!("an image position {} past its span of {}", k0 + j - i - 1, rows.len() / ne)));
            }
            x.write(i * ne * 4, &f32_bytes(&rows[a..b]))?;
            i = j;
        }
        Ok(())
    }

    /// `[t][3]` positions on the card (the arena)
    fn rows_dev(cd: &Card, v: &[i32]) -> Result<DevBuf> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let d = cd.ar().bytes(b.len().max(4))?;
        d.write_async(0, &b)?;
        Ok(d)
    }

    /// The rows' positions as a [t][3] table (a text start expanded)
    fn table(ra: &RopeAt, t: usize) -> Vec<i32> {
        match ra {
            RopeAt::At(p) => (0..t as i64).flat_map(|i| [(p + i) as i32; 3]).collect(),
            RopeAt::Rows(v) => v.clone(),
        }
    }

    /// x's rotated part (t rows of `heads` heads, `head` floats apart, rows `row` apart, from `off`) at the rows' picture
    /// positions; `out` as ns_ds2_rope's
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_pictures(&self, cd: &Card, x: &DevBuf, t: usize, heads: usize, row: usize, head: usize, off: usize, ra: &RopeAt, out: Option<(&DevBuf, usize, usize)>) -> Result<()> {
        let (k, p) = (api()?, self.pics.as_ref().ok_or_else(|| e("picture positions without a vision tower"))?);
        let pos = Self::rows_dev(cd, &Self::table(ra, t))?;
        let (o, orow, ohead) = out.map_or((std::ptr::null_mut(), 0, 0), |(b, r, h)| (b.fp(), r as i64, h as i64));
        // SAFETY: x t rows as described; pos t x 3 positions; out (when given) as wide.
        ffi::check(unsafe { (k.rope3)(cd.gpu.raw(), x.fp(), t as i64, heads as i64, row as i64, head as i64, off as i64, self.g.n_rot as i64, pos.ptr().cast::<i32>().cast_const(),
                                      p.vis.sec_hw as i64, self.g.rope_base as f32, o, orow, ohead) }, "rope3")
    }

    /// The latent cache's rows p0 .. p0 + t from kv [t][lat + rope], the rotated part at the rows' picture positions
    #[allow(clippy::too_many_arguments)]
    pub(super) fn kv_store_pictures(&self, cd: &Card, kv: &DevBuf, norm: &DevBuf, cache: &DevBuf, t: usize, p0: usize, ra: &RopeAt) -> Result<()> {
        let (k, p) = (api()?, self.pics.as_ref().ok_or_else(|| e("picture positions without a vision tower"))?);
        let (lat, rd) = (self.g.kv_lora as usize, self.g.n_rot as usize);
        cache.bounds((p0 + t) * (lat + rd) * 2 - (lat + rd) * 2, (lat + rd) * 2)?;
        let pos = Self::rows_dev(cd, &Self::table(ra, t))?;
        // SAFETY: kv t rows of lat + rd floats; the cache's rows p0..p0 + t inside it (checked); pos t x 3.
        ffi::check(unsafe { (k.kv_store3)(cd.gpu.raw(), kv.fp(), norm.fp(), self.g.rms_eps as f32, cache.ptr().cast::<u16>(), t as i64, lat as i64, rd as i64, p0 as i64,
                                          pos.ptr().cast::<i32>().cast_const(), p.vis.sec_hw as i64, self.g.rope_base as f32) }, "kv_store3")
    }

    /// The indexer's pooled keys j0 .. j1 (pooled [pools][d]) LayerNormed and rotated at their first cells' positions
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pool_keys_pictures(&self, cd: &Card, pooled: &DevBuf, w: &DevBuf, b: &DevBuf, j0: usize, j1: usize, d: usize, kpool: usize, eps: f32, spans: &[Span]) -> Result<()> {
        let (k, p) = (api()?, self.pics.as_ref().ok_or_else(|| e("picture positions without a vision tower"))?);
        let pos = Self::rows_dev(cd, &vision::pool_rows(spans, j0, j1, kpool))?;
        // SAFETY: pooled holds rows j0..j1 of d floats; w, b d floats; pos (j1 - j0) x 3.
        ffi::check(unsafe { (k.pool_keys3)(cd.gpu.raw(), pooled.fp(), w.fp(), b.fp(), j0 as i64, (j1 - j0) as i64, d as i64, self.g.n_rot as i64, eps, self.g.rope_base as f32,
                                           pos.ptr().cast::<i32>().cast_const(), p.vis.sec_hw as i64) }, "pool_keys3")
    }
}

/// ling3's kernel test (`nextsycl llm kernels <shard 1> --gpu N`): the vision path on one card, no trunk loaded.
/// NS_L3_TOWER_CHECK=DIR: every DIR/*.png through the tower (its rows to DIR/<name>.rows.f32, with the plan and the time;
/// against DIR/<name>.ref.f32 when there: each row's cosine, the lowest and the mean); then the picture kernels against
/// the text kernels at text positions (bit for bit) and against a host rotation at picture positions
pub fn kernels(model: &std::path::Path, gpu: usize) -> std::result::Result<(), String> {
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let g = crate::model::Geometry::from_gguf(&f).map_err(|x| x.0)?;
    let gp = Gpu::open(gpu).map_err(|x| x.0)?;
    let arena = Arena::new(&gp, 3 << 30).map_err(|x| x.0)?;
    let mut log = |l: String| println!("[{l}]");
    let pics = Pics::open(&f, g.n_embd as usize, g.n_rot as usize, arena.len(), &mut log).ok_or("no vision tower beside the model (or not a VL file)")?;
    if let Ok(dir) = std::env::var("NS_L3_TOWER_CHECK") {
        let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(&dir).map_err(|x| format!("{dir}: {x}"))?.flatten().map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
        names.sort();
        for path in names {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("x").to_string();
            let bytes = std::fs::read(&path).map_err(|x| format!("{}: {x}", path.display()))?;
            let pic = nextsycl_diffusion::Picture::decode(&bytes)?;
            let ids = pics.vis.tokens(&bytes).map_err(|x| x.0)?;
            let img = pics.vis.image(ids[1]).map_err(|x| x.0)?;
            let pl = img.plan;
            let t0 = Instant::now();
            let rows = pics.encode(&gp, &arena, &img).map_err(|x| x.0)?;
            let first = t0.elapsed().as_secs_f64();
            // again, the weights held (a fresh picture of the same bytes: its rows not kept)
            *img.rows.lock().unwrap() = None;
            *img.patches.lock().unwrap() = Some(Arc::new(vision::patches(&pic, &pl, &pics.vis.cfg)));
            let t1 = Instant::now();
            let again = pics.encode(&gp, &arena, &img).map_err(|x| x.0)?;
            let held = t1.elapsed().as_secs_f64();
            let same = rows.iter().zip(again.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
            std::fs::write(format!("{dir}/{stem}.rows.f32"), f32_bytes(&rows)).map_err(|x| x.to_string())?;
            print!("{stem}: {} x {} -> {} x {} pixels, {} x {} positions; encode {first:.3} s (first), {held:.3} s (weights held), the two {}", pic.width, pic.height, pl.w, pl.h,
                   pl.lh, pl.lw, if same { "bit for bit the same" } else { "DIFFER" });
            let refp = format!("{dir}/{stem}.ref.f32");
            if let Ok(raw) = std::fs::read(&refp) {
                let theirs: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if theirs.len() != rows.len() {
                    println!("; the reference holds {} values, mine {}", theirs.len(), rows.len());
                    continue;
                }
                let d = pics.vis.cfg.out;
                let cos = |a: &[f32], b: &[f32]| {
                    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                    for (x, y) in a.iter().zip(b) {
                        ab += *x as f64 * *y as f64;
                        aa += *x as f64 * *x as f64;
                        bb += *y as f64 * *y as f64;
                    }
                    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
                };
                let per: Vec<f64> = rows.chunks(d).zip(theirs.chunks(d)).map(|(a, b)| cos(a, b)).collect();
                let (lo, at) = per.iter().enumerate().fold((1f64, 0usize), |m, (i, c)| if *c < m.0 { (*c, i) } else { m });
                println!("; against the reference: all rows {:.7}, per row mean {:.7}, lowest {lo:.7} (row {at})", cos(&rows, &theirs), per.iter().sum::<f64>() / per.len() as f64);
            } else {
                println!();
            }
        }
    }
    picture_kernels(&gp, &arena, &g, pics.vis.sec_hw)
}

/// The picture kernels against the text ones (rows with t = h = w: the same bits) and a host rotation (picture positions)
fn picture_kernels(gp: &Arc<Gpu>, a: &Arena, g: &crate::model::Geometry, sec_hw: usize) -> std::result::Result<(), String> {
    let s = |x: nextsycl_core::Error| x.0;
    let (k, k3) = (ffi::api().map_err(s)?, api().map_err(s)?);
    let raw = gp.raw();
    let (t, hh, d, rd, lat) = (7usize, 3usize, 192usize, g.n_rot as usize, g.kv_lora as usize);
    let base = g.rope_base as f32;
    let mut seed = 0x1234_5678u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    };
    let xs: Vec<f32> = (0..t * hh * d).map(|_| rnd()).collect();
    let p0 = 1000usize;
    // text positions: rope3 against ns_ds2_rope, kv_store3 against ns_ds2_kv_store, pool_keys3 against pool_keys
    let text: Vec<i32> = (0..t).flat_map(|i| [(p0 + i) as i32; 3]).collect();
    let up = |v: &[f32]| -> std::result::Result<DevBuf, String> {
        let b = a.f32(v.len()).map_err(s)?;
        b.write(0, &f32_bytes(v)).map_err(s)?;
        Ok(b)
    };
    let upi = |v: &[i32]| -> std::result::Result<DevBuf, String> {
        let b = a.bytes(v.len() * 4).map_err(s)?;
        b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(s)?;
        Ok(b)
    };
    let (x1, x2, pt) = (up(&xs)?, up(&xs)?, upi(&text)?);
    // SAFETY: x1 / x2 t rows of hh heads of d floats, the rotated part at 128 (as the MLA's q); pt t x 3 positions.
    unsafe {
        ffi::check((k.rope)(raw, x1.fp(), t as i64, hh as i64, (hh * d) as i64, d as i64, 128, rd as i64, p0 as i64, base, 1.0, 0.0, 1.0, 0.0, 0.0, std::ptr::null_mut(), 0, 0), "rope").map_err(s)?;
        ffi::check((k3.rope3)(raw, x2.fp(), t as i64, hh as i64, (hh * d) as i64, d as i64, 128, rd as i64, pt.ptr().cast::<i32>().cast_const(), sec_hw as i64, base, std::ptr::null_mut(), 0, 0),
                   "rope3").map_err(s)?;
    }
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let (r1, r2) = (x1.to_f32().map_err(s)?, x2.to_f32().map_err(s)?);
    println!("rope3 at text positions against ns_ds2_rope: {} of {} values differ", same(&r1, &r2), r1.len());
    // picture positions against a host rotation (float64)
    let pics: Vec<i32> = (0..t).flat_map(|i| [5, -3 + i as i32, 11 - 2 * i as i32]).collect();
    let (x3, pp) = (up(&xs)?, upi(&pics)?);
    // SAFETY: as above.
    ffi::check(unsafe { (k3.rope3)(raw, x3.fp(), t as i64, hh as i64, (hh * d) as i64, d as i64, 128, rd as i64, pp.ptr().cast::<i32>().cast_const(), sec_hw as i64, base, std::ptr::null_mut(), 0, 0) },
               "rope3").map_err(s)?;
    let r3 = x3.to_f32().map_err(s)?;
    let mut worst = 0f64;
    for r in 0..t {
        for h in 0..hh {
            for i in 0..rd / 2 {
                let pos = pics[3 * r + vision::pair_section(i, sec_hw)] as f64;
                let th = pos * (base as f64).powf(-2.0 * i as f64 / rd as f64);
                let o = r * hh * d + h * d + 128 + 2 * i;
                let (x0, y0) = (xs[o] as f64, xs[o + 1] as f64);
                worst = worst.max((r3[o] as f64 - (x0 * th.cos() - y0 * th.sin())).abs()).max((r3[o + 1] as f64 - (x0 * th.sin() + y0 * th.cos())).abs());
            }
        }
    }
    println!("rope3 at picture positions against a float64 host rotation: largest difference {worst:.2e}");
    // the cache rows: kv_store3 at text positions against ns_ds2_kv_store
    let kvs: Vec<f32> = (0..t * (lat + rd)).map(|_| rnd()).collect();
    let (kv, nw) = (up(&kvs)?, up(&vec![1.0f32; lat])?);
    let c1 = a.bytes((p0 + t) * (lat + rd) * 2).map_err(s)?;
    let c2 = a.bytes((p0 + t) * (lat + rd) * 2).map_err(s)?;
    // SAFETY: kv t rows of lat + rd; the caches p0 + t rows of halves; pt t x 3.
    unsafe {
        ffi::check((k.kv_store)(raw, kv.fp(), nw.fp(), 1e-6, c1.ptr().cast::<u16>(), t as i64, lat as i64, rd as i64, p0 as i64, base, 1.0, 0.0, 1.0, 0.0, 0.0), "kv_store").map_err(s)?;
        ffi::check((k3.kv_store3)(raw, kv.fp(), nw.fp(), 1e-6, c2.ptr().cast::<u16>(), t as i64, lat as i64, rd as i64, p0 as i64, pt.ptr().cast::<i32>().cast_const(), sec_hw as i64, base),
                   "kv_store3").map_err(s)?;
    }
    let rows = |c: &DevBuf| -> std::result::Result<Vec<u8>, String> {
        let mut h = vec![0u8; t * (lat + rd) * 2];
        c.read(p0 * (lat + rd) * 2, &mut h).map_err(s)?;
        Ok(h)
    };
    println!("kv_store3 at text positions against ns_ds2_kv_store: {}", if rows(&c1)? == rows(&c2)? { "the same bytes" } else { "DIFFERENT" });
    // the pooled keys: pool_keys3 at (4j, 4j, 4j) against pool_keys
    let (j0, n, dk) = (250usize, 3usize, 128usize);
    let pk: Vec<f32> = (0..(j0 + n) * dk).map(|_| rnd()).collect();
    let (pk1, pk2, kw, kb) = (up(&pk)?, up(&pk)?, up(&vec![0.9f32; dk])?, up(&vec![0.1f32; dk])?);
    let ppos = upi(&(j0..j0 + n).flat_map(|j| [4 * j as i32; 3]).collect::<Vec<i32>>())?;
    // SAFETY: pooled (j0 + n) rows of dk; w, b dk; ppos n x 3.
    unsafe {
        ffi::check((k.pool_keys)(raw, pk1.fp(), kw.fp(), kb.fp(), j0 as i64, n as i64, dk as i64, rd as i64, 4, 1e-6, base), "pool_keys").map_err(s)?;
        ffi::check((k3.pool_keys3)(raw, pk2.fp(), kw.fp(), kb.fp(), j0 as i64, n as i64, dk as i64, rd as i64, 1e-6, base, ppos.ptr().cast::<i32>().cast_const(), sec_hw as i64), "pool_keys3")
            .map_err(s)?;
    }
    let (q1, q2) = (pk1.to_f32().map_err(s)?, pk2.to_f32().map_err(s)?);
    println!("pool_keys3 at text positions against pool_keys: {} of {} values differ", same(&q1, &q2), q1.len());
    Ok(())
}
