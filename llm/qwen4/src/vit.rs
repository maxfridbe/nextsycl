//! The vision tower on the card (the model's mmproj file: Qwen3-VL's ViT, 27 blocks of 1152, a merger to the trunk's 2,048;
//! `vision.rs` has the host half and the layout). Its weights are read from the file a layer at a time into the prompt
//! arena (half; the biases and norms float32) and the picture's patches go through the blocks there: nothing stays on
//! the card between pictures, so the tower costs no VRAM beyond the arena the prompt passes already have. The products are
//! the engine's half GEMMs (oneMKL), the attention the batched products with a softmax (a block of rows at a time), the
//! rest small float32 kernels; the picture's rows come back to the host (float32, [span][2048]) and are kept with the
//! picture, so a later pass over the same ids writes them over the embedding rows without running the tower again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nextsycl_core::{DevBuf, Result};

use super::{e, ffi, Qwen4};
use crate::vision;

/// The tower's work memory: what a layer's weights and the blocks take, and what each patch adds (its rows of 1152
/// through the block: x, the normed rows, q / k / v, the turned keys, the attention's output, their half copies)
pub(super) const VIT_FIXED: usize = 192 << 20;
pub(super) const VIT_PER_PATCH: usize = 1152 * 4 * 8;

/// The tower's weights on the card between pictures (`NS_Q4_VISION_IDLE_S`): loaded by the first picture, dropped after that
/// long with no picture (0: right after each picture's encode: nothing stays), and at once when a session needs the room
#[derive(Default)]
pub(super) struct VitRes {
    pub w: Mutex<Option<Resident>>,
    pub stop: AtomicBool,
}

pub(super) struct Resident {
    map: HashMap<String, DevBuf>,
    last: Instant,
    bytes: usize,
}

/// The tower's tensors by name: (name, half matrix)
fn names(layers: usize) -> Vec<(String, bool)> {
    let mut v = Vec::new();
    for l in 0..layers {
        for (s, h) in [("ln1.weight", false), ("ln1.bias", false), ("ln2.weight", false), ("ln2.bias", false), ("attn_qkv.weight", true), ("attn_qkv.bias", false),
                       ("attn_out.weight", true), ("attn_out.bias", false), ("ffn_up.weight", true), ("ffn_up.bias", false), ("ffn_down.weight", true), ("ffn_down.bias", false)] {
            v.push((format!("v.blk.{l}.{s}"), h));
        }
    }
    for (s, h) in [("v.post_ln.weight", false), ("v.post_ln.bias", false), ("mm.0.weight", true), ("mm.0.bias", false), ("mm.2.weight", true), ("mm.2.bias", false), ("v.patch_embd.bias", false)] {
        v.push((s.to_string(), h));
    }
    v
}

/// The free VRAM a card keeps (1.5 GiB): the tower is not loaded into it and leaves it when it is reached
const FLOOR: u64 = 3 << 29;

/// The idle seconds before the tower's weights leave the card (NS_Q4_VISION_IDLE_S, default 300; 0: after each picture)
pub(super) fn idle() -> Duration {
    Duration::from_secs_f64(std::env::var("NS_Q4_VISION_IDLE_S").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(300.0))
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Qwen4<'_> {
    /// The tower's weights on the card (half matrices, float32 vectors), when it has room for them beside the floor
    fn vit_load(&self, vis: &vision::Vision) -> Result<Resident> {
        let t0 = Instant::now();
        let mut items = Vec::new();
        let mut bytes = 0usize;
        for (name, h) in names(vis.cfg.layers) {
            let b: Vec<u8> = if h { vision::halves(&vis.file, &name)? } else { f32_bytes(&vision::floats(&vis.file, &name)?) };
            bytes += b.len();
            items.push((name, b));
        }
        let (total, free) = self.gpu.memory()?;
        if free.is_some_and(|f| f < bytes as u64 + FLOOR) {
            return Err(e(format!("{:.2} GiB of the card are free, the tower's {:.2} GiB and the 1.5 GiB floor do not fit", free.unwrap_or(0) as f64 / (1u64 << 30) as f64, bytes as f64 / (1u64 << 30) as f64)));
        }
        let mut map = HashMap::new();
        for (name, b) in items {
            let d = DevBuf::new(&self.gpu, b.len())?;
            d.write(0, &b)?;
            map.insert(name, d);
        }
        self.committed.fetch_add(bytes, Relaxed);
        let (_, after) = self.gpu.memory()?;
        eprintln!("[the vision tower on the card: {:.2} GiB in {:.2} s (card {:.2} GiB free before, {:.2} after, of {:.1}); dropped after {:.0} s with no picture]",
                  bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64(), free.unwrap_or(0) as f64 / (1u64 << 30) as f64, after.unwrap_or(0) as f64 / (1u64 << 30) as f64,
                  total as f64 / (1u64 << 30) as f64, idle().as_secs_f64());
        Ok(Resident { map, last: Instant::now(), bytes })
    }

    /// The weights off the card (a session needs the room, or the idle time is up); whether they were there
    pub(super) fn vit_unload(&self, why: &str) -> bool {
        let mut g = self.vit_res.w.lock().unwrap();
        match g.take() {
            Some(r) => {
                self.committed.fetch_sub(r.bytes, Relaxed);
                let n = r.bytes;
                drop(r);
                let (_, free) = self.gpu.memory().unwrap_or((0, None));
                eprintln!("[the vision tower off the card ({why}): {:.2} GiB given back, {:.2} GiB free now]", n as f64 / (1u64 << 30) as f64, free.unwrap_or(0) as f64 / (1u64 << 30) as f64);
                true
            }
            None => false,
        }
    }

    /// The idle watcher: drops the weights after `idle()` with no picture (until the engine is dropped)
    pub(super) fn vit_watch(res: Arc<VitRes>, gpu: Arc<nextsycl_core::Gpu>, committed: Arc<std::sync::atomic::AtomicUsize>) {
        std::thread::spawn(move || {
            while !res.stop.load(Relaxed) {
                std::thread::sleep(Duration::from_secs(2));
                let mut g = res.w.lock().unwrap();
                // the weights go when the idle time is up, or when the card is under the floor (another process needs the room)
                let why = match g.as_ref() {
                    Some(r) if r.last.elapsed() >= idle() => Some("idle"),
                    Some(_) if gpu.memory().is_ok_and(|(_, f)| f.is_some_and(|f| f < FLOOR)) => Some("the card is under its 1.5 GiB floor"),
                    _ => None,
                };
                if let (Some(why), Some(r)) = (why, g.take()) {
                    committed.fetch_sub(r.bytes, Relaxed);
                    let n = r.bytes;
                    drop(r);
                    let (_, free) = gpu.memory().unwrap_or((0, None));
                    eprintln!("[the vision tower off the card ({why}): {:.2} GiB given back, {:.2} GiB free now]", n as f64 / (1u64 << 30) as f64, free.unwrap_or(0) as f64 / (1u64 << 30) as f64);
                }
            }
        });
    }

    /// The rows of every picture among `tokens` made (`image_rows`)
    pub(super) fn image_rows_for(&self, tokens: &[u32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_Q4_VISION: the model's mmproj file)"))?;
        let mut seen = Vec::new();
        for &t in tokens.iter().filter(|t| vision::is_image(**t)) {
            let key = vision::key_of(t);
            if !seen.contains(&key) {
                seen.push(key);
                self.image_rows(&*vis.image(t)?)?;
            }
        }
        Ok(())
    }

    /// A picture's input rows [span][n_embd]: the vision tower over its patches, kept with the picture once made. Runs in the
    /// prompt arena (reset first: the caller holds the work lock and has nothing in it)
    pub(super) fn image_rows(&self, img: &vision::Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_Q4_VISION: the model's mmproj file)"))?;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let t0 = Instant::now();
        let (c, pl, k, raw) = (&vis.cfg, img.plan, self.k, self.raw());
        let (n, dim, nh, ff) = (pl.n(), c.dim, c.heads, c.ff);
        let hd = dim / nh;
        let kp = 3 * c.patch * c.patch;
        let a = self.ar();
        a.reset();
        // the weights on the card between pictures: made by the first picture when the card has room beside the 1.5 GiB floor
        let mut res = self.vit_res.w.lock().unwrap();
        let keep = idle();
        if res.is_none() && !keep.is_zero() {
            match self.vit_load(vis) {
                Ok(r) => *res = Some(r),
                Err(x) => eprintln!("[the vision tower stays on the file ({}): its weights go through the arena a layer at a time]", x.0),
            }
        }
        let resident = res.as_ref().map(|r| &r.map);
        if a.len() < VIT_FIXED + n * VIT_PER_PATCH {
            return Err(e(format!("a picture of {n} patches past the prompt arena ({} MiB): NS_Q4_IMAGE_TOKENS", a.len() >> 20)));
        }
        let half = |name: &str, len: usize| -> Result<DevBuf> {
            if let Some(b) = resident.and_then(|m| m.get(name)) {
                return b.view(0, 2 * len);
            }
            let b = vision::halves(&vis.file, name)?;
            if b.len() != 2 * len {
                return Err(e(format!("{name}: {} values, {len} expected", b.len() / 2)));
            }
            let d = a.bytes(b.len())?;
            d.write(0, &b)?;
            Ok(d)
        };
        let float = |name: &str, len: usize| -> Result<DevBuf> {
            if let Some(b) = resident.and_then(|m| m.get(name)) {
                return b.view(0, 4 * len);
            }
            let v = vision::floats(&vis.file, name)?;
            if v.len() != len {
                return Err(e(format!("{name}: {} values, {len} expected", v.len())));
            }
            let d = a.f32(len)?;
            d.write(0, &f32_bytes(&v))?;
            Ok(d)
        };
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
        // NS_Q4_VISION_DUMP=PREFIX: the patches, the stream after the embedding and some blocks, and the rows as raw float32
        // (a check against the reference's)
        let dump = std::env::var("NS_Q4_VISION_DUMP").ok();
        let tap = |name: &str, v: &[f32]| -> Result<()> {
            if let Some(pre) = &dump {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(v)).map_err(|x| e(format!("NS_Q4_VISION_DUMP: {x}")))?;
            }
            Ok(())
        };
        tap("patches", &px)?;
        // the patches: one product with both frames' kernels summed (the same picture in both), the bias, the learned
        // positions
        let x = a.f32(n * dim)?;
        {
            let m = a.mark();
            let mut w = vision::floats(&vis.file, "v.patch_embd.weight")?;
            if vis.file.tensor("v.patch_embd.weight.1").is_some() {
                for (p, q) in w.iter_mut().zip(vision::floats(&vis.file, "v.patch_embd.weight.1")?) {
                    *p += q;
                }
            }
            if w.len() != dim * kp {
                return Err(e(format!("v.patch_embd.weight: {} values, {} expected", w.len(), dim * kp)));
            }
            let wb: Vec<u8> = w.iter().flat_map(|v| vision::f32_to_f16(*v).to_le_bytes()).collect();
            let pw = a.bytes(wb.len())?;
            pw.write(0, &wb)?;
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
        // what is left for the blocks of rows: the attention's scores (heads x rows x n) and the MLP's (rows x ff, and
        // its half copy)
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
                // per head: s = q k^T (q a head's columns of qkv's rows, k its [n][hd]), softmax, then s v (v in qkv's
                // rows) into the head's columns of att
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
        // the merger: the last norm, a unit's 4 patches (4 rows in a row) as one row, two products with GELU between
        let (pw, pb) = (float("v.post_ln.weight", dim)?, float("v.post_ln.bias", dim)?);
        ln(&x, &pw, &pb, &h, n, dim)?;
        let (u, ku, out) = (n / 4, 4 * dim, c.out);
        let (w0, b0) = (half("mm.0.weight", ku * ku)?, float("mm.0.bias", ku)?);
        // in q / k / v's memory (n x 3 dim: the unit rows n x dim, then the rows n / 4 x out)
        let mid = qkv.view(0, u * ku * 4)?;
        lin(&h, u, ku, &w0, ku, Some(&b0), 2, &mid)?;
        let (w2, b2) = (half("mm.2.weight", out * ku)?, float("mm.2.bias", out)?);
        let rows = qkv.view(u * ku * 4, u * out * 4)?;
        lin(&mid, u, ku, &w2, out, Some(&b2), 0, &rows)?;
        let rows = Arc::new(rows.to_f32()?);
        a.reset();
        // (idle 0: the weights go now; else the clock starts from this picture)
        if keep.is_zero() {
            *res = None;
        } else if let Some(r) = res.as_mut() {
            r.last = Instant::now();
        }
        tap("rows", &rows)?;
        if dump.is_some() {
            eprintln!("[the picture's patches [{n}][{kp}] and rows [{u}][{out}] in {}.*.f32 (patch grid {} x {}, {} x {} pixels)]", dump.as_deref().unwrap_or(""), pl.gh, pl.gw, pl.w, pl.h);
        }
        eprintln!("[a picture of {} x {} patches -> {} x {} positions in {:.2} s]", pl.gh, pl.gw, pl.lh, pl.lw, t0.elapsed().as_secs_f64());
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tower's resident tensors are the mmproj's 334 less the patch kernels and positions the host reads (3)
    #[test]
    fn resident_names_are_the_blocks_and_merger() {
        let v = names(27);
        assert_eq!(v.len(), 27 * 12 + 7);
        assert!(v.iter().filter(|(_, h)| *h).count() == 27 * 4 + 2);
        assert!(v.iter().any(|(n, _)| n == "v.blk.26.ffn_down.weight"));
    }

    /// NS_Q4_VISION_IDLE_S: 300 s unset or malformed, 0 frees after each picture
    #[test]
    fn idle_seconds_parse() {
        std::env::remove_var("NS_Q4_VISION_IDLE_S");
        assert_eq!(idle(), Duration::from_secs(300));
        std::env::set_var("NS_Q4_VISION_IDLE_S", "0");
        assert!(idle().is_zero());
        std::env::set_var("NS_Q4_VISION_IDLE_S", "12.5");
        assert_eq!(idle(), Duration::from_millis(12500));
        std::env::set_var("NS_Q4_VISION_IDLE_S", "-3");
        assert_eq!(idle(), Duration::from_secs(300));
        std::env::remove_var("NS_Q4_VISION_IDLE_S");
    }
}
