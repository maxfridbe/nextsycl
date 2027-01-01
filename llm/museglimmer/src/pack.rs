//! Muse Glimmer 1.5 from Basalt's NVFP4 pack (a `.basalt` file, read by `nextsycl_gguf::basalt`; docs/ports/muse-glimmer-1.5-nvfp4.md):
//! the loader and the products of its one form, the rest of the engine as for the GGUF. The pack holds Meta's own NVFP4 release:
//! every projection, the head and the token embedding NVFP4 with a float32 scale a matrix (q, gate, k and v of a layer stacked as
//! one), the norms BF16.
//!
//! Two paths. The silo (`kernels/llm/museglimmernvfp4/silo`): every matrix repacked value for value into the matrix unit's operand
//! order at load, a few rows' products straight from the codes, a prompt's through int8 (NS_MGN_A8, the default) or half. The plain
//! path (NS_MGN=0, or no silo): the matrices as NVFP4 blocks, expanded a slice at a time to half (each value exact) into the shared
//! GEMM - what the silo is checked against.

use super::*;
use nextsycl_gguf::basalt::planes;

#[path = "pack_check.rs"]
pub(crate) mod check;

/// A pack's matrix: its float32 scale, and whether the silo has repacked it (else ggml's NVFP4 blocks)
#[derive(Clone, Copy)]
pub struct Nv {
    pub scale: f32,
    pub tiled: bool,
}

/// The pack's silo and how its prompt products run
#[derive(Clone, Copy)]
pub(super) struct Pack {
    pub p: &'static ffi::PackFns,
    /// a prompt pass's products W8A8 (else exact half weights and half activations)
    pub a8: bool,
    /// a prompt pass's attention by this silo (else the museglimmer silo's)
    pub attn: bool,
}

impl Pack {
    /// The form a pass of t rows takes its activations in
    pub fn form(&self, t: usize) -> c_int {
        if t <= ffi::FEW {
            ffi::TILES
        } else if self.a8 {
            ffi::INT8
        } else {
            ffi::HALF
        }
    }
}

/// The token embedding of a pack: its rows' codes stay in the file, their scales (a 1 / 9 of it) here, a row's side by side
pub(super) struct Embd {
    scales: Vec<u8>,
    scale: f32,
}

/// Whether the file is a pack of this model
pub fn is_pack(f: &Gguf) -> bool {
    f.tensor("blk.0.attn_qgkv.weight").is_some_and(|t| t.ty == GType::Nvfp4Planes)
}

/// The pack's silo unless NS_MGN=0 asks for the plain path (NS_SILO=0 has no silo); the silo's rows, caches and trees need the
/// museglimmer silo beside it
pub(super) fn silo_on(other: bool, log: &mut dyn FnMut(String)) -> Result<Option<Pack>> {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    if var("NS_MGN").is_some_and(|v| v == "0") {
        log("museglimmer: NS_MGN=0 - the pack's plain path (its matrices expanded to half, the shared GEMM), slow".into());
        return Ok(None);
    }
    let a8 = var("NS_MGN_A8").is_none_or(|v| v != "0");
    let p = ffi::pack_silo()?.filter(|_| other);
    log(match p {
        Some(p) => format!("museglimmer: a Basalt NVFP4 pack, its products from {} (prompts {})", p.path.display(), if a8 { "W8A8" } else { "in half: NS_MGN_A8=0" }),
        None => "museglimmer: a Basalt NVFP4 pack without its silo (libnextsycl-museglimmernvfp4.so not there, NS_SILO=0, or NS_SILO_NAME naming another \
                 library in its place): the plain path, slow".into(),
    });
    Ok(p.map(|p| Pack { p, a8, attn: var("NS_MGN_ATTN").is_none_or(|v| v != "0") }))
}

fn tensor<'f>(f: &'f Gguf, name: &str) -> Result<&'f Tensor> {
    f.tensor(name).ok_or_else(|| e(format!("no {name}")))
}

/// A tensor of BF16 or float32 values
fn floats(f: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = tensor(f, name)?;
    if t.elements() as usize != n {
        return Err(e(format!("{name}: {} values, {n} expected", t.elements())));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let v: Vec<f32> = match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
        other => return Err(e(format!("{name}: {} where floats are expected", other.name()))),
    };
    if v.iter().any(|x| !x.is_finite()) {
        return Err(e(format!("{name}: a value that is not finite")));
    }
    Ok(v)
}

/// A matrix's own scale (`STEM.scale`)
fn scale(f: &Gguf, stem: &str) -> Result<f32> {
    Ok(floats(f, &format!("{stem}.scale"), 1)?[0])
}

fn put_f32(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    let b = DevBuf::f32(gpu, v.len())?;
    b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(b)
}

/// The matrices named (planes of `cols` inputs) as one: row r of it row `map[r]` of theirs stacked, repacked by the silo, or as
/// ggml's NVFP4 blocks. They share one scale
#[allow(clippy::too_many_arguments)]
fn matrix(f: &Gguf, gpu: &Arc<Gpu>, pk: Option<Pack>, stems: &[String], map: Option<&[i32]>, rows: usize, cols: usize, loaded: &mut u64) -> Result<Mat> {
    let what = stems.join(" | ");
    let sc = scale(f, &stems[0])?;
    let mut total = 0;
    for s in stems {
        let t = tensor(f, &format!("{s}.weight"))?;
        if t.ty != GType::Nvfp4Planes || t.shape.len() != 2 || t.shape[1] as usize != cols {
            return Err(e(format!("{s}: {} {:?} (NVFP4 planes of {cols} inputs expected)", t.ty.name(), t.shape)));
        }
        if scale(f, s)?.to_bits() != sc.to_bits() {
            return Err(e(format!("{what}: matrices of different scales")));
        }
        total += t.shape[0] as usize;
    }
    if map.map_or(rows > total, |m| m.len() != rows || m.iter().any(|r| *r < 0 || *r as usize >= total)) {
        return Err(e(format!("{what}: {rows} rows of {total}")));
    }
    // SAFETY: arithmetic only.
    let pk = pk.filter(|p| unsafe { (p.p.supported)(rows as i64, cols as i64) } != 0);
    let row_b = cols / 64 * 36;
    // SAFETY: arithmetic only.
    let own = DevBuf::new(gpu, pk.map_or(rows * row_b, |p| unsafe { (p.p.bytes)(rows as i64, cols as i64) }))?;
    let mut at = 0;
    for s in stems {
        let t = tensor(f, &format!("{s}.weight"))?;
        let src_rows = t.shape[0] as usize;
        let raw = f.read(t).map_err(|x| e(x.0))?;
        *loaded += raw.len() as u64;
        // (several matrices: whole ones in their order, no map)
        let n = if stems.len() == 1 { rows } else { src_rows };
        match pk {
            Some(p) => {
                let src = DevBuf::new(gpu, raw.len())?;
                src.write(0, &raw)?;
                let mb = match map {
                    Some(m) => {
                        let b = DevBuf::new(gpu, m.len() * 4)?;
                        b.write(0, &m.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                        Some(b)
                    }
                    None => None,
                };
                let dst = own.view(at / 16 * (cols / 64 * 576), n / 16 * (cols / 64 * 576))?;
                let mp = mb.as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const i32);
                // SAFETY: src the matrix's planes, the map n of its rows, dst n repacked rows.
                ffi::check(unsafe { (p.p.pack)(gpu.raw(), src.ptr(), src_rows as i64, cols as i64, mp, n as i64, dst.ptr(), cols as i64, 0) }, &what)?;
                gpu.sync()?;
            }
            None => own.write(at * row_b, &blocks(&raw, src_rows, cols, map, n))?,
        }
        at += n;
    }
    Ok(Mat { buf: own, ty: if pk.is_some() { GType::Nvfp4Planes } else { GType::NVFP4 }, rows, cols, scales: None, kr: false, nv: Some(Nv { scale: sc, tiled: pk.is_some() }) })
}

/// A matrix of the pack's own drafter (`basalt::drafter`): NVFP4 repacked by the silo
pub(super) fn draft_matrix(f: &Gguf, gpu: &Arc<Gpu>, pk: Pack, stem: &str, loaded: &mut u64) -> Result<Mat> {
    let t = tensor(f, &format!("{stem}.weight"))?;
    matrix(f, gpu, Some(pk), &[stem.to_string()], None, t.shape[0] as usize, t.shape[1] as usize, loaded)
}

/// The drafter's fc, which its file holds as blocks of columns (`fc.0` .. , one a target layer) of one scale: put together
pub(super) fn draft_fc(f: &Gguf, gpu: &Arc<Gpu>, pk: Pack, parts: usize, loaded: &mut u64) -> Result<Mat> {
    let t = tensor(f, "fc.0.weight")?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let sc = scale(f, "fc.0")?;
    let all = parts * cols;
    // SAFETY: arithmetic only.
    let own = DevBuf::new(gpu, unsafe { (pk.p.bytes)(rows as i64, all as i64) })?;
    for i in 0..parts {
        let name = format!("fc.{i}");
        let t = tensor(f, &format!("{name}.weight"))?;
        if t.ty != GType::Nvfp4Planes || t.shape != [rows as u64, cols as u64] || scale(f, &name)?.to_bits() != sc.to_bits() {
            return Err(e(format!("the drafter's {name}: {} {:?}, or of another scale than fc.0", t.ty.name(), t.shape)));
        }
        let raw = f.read(t).map_err(|x| e(x.0))?;
        *loaded += raw.len() as u64;
        let src = DevBuf::new(gpu, raw.len())?;
        src.write(0, &raw)?;
        // SAFETY: src the block's planes; its columns i cols.. of the matrix's repacked rows.
        ffi::check(unsafe { (pk.p.pack)(gpu.raw(), src.ptr(), rows as i64, cols as i64, std::ptr::null(), rows as i64, own.ptr(), all as i64, (i * cols) as i64) }, &name)?;
        gpu.sync()?;
    }
    Ok(Mat { buf: own, ty: GType::Nvfp4Planes, rows, cols: all, scales: None, kr: false, nv: Some(Nv { scale: sc, tiled: true }) })
}

/// Rows of a planes matrix as ggml's NVFP4 blocks (row r of them its row map[r])
pub(super) fn blocks(raw: &[u8], src_rows: usize, cols: usize, map: Option<&[i32]>, rows: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * (cols / 64 * 36)];
    let (codes, scales) = raw.split_at(planes::scales_at(src_rows, cols));
    for (r, o) in out.chunks_exact_mut(cols / 64 * 36).enumerate() {
        let s = map.map_or(r, |m| m[r] as usize);
        planes::row_blocks(&codes[s * cols / 2..(s + 1) * cols / 2], |g| scales[planes::scale_index(s, g, cols)], o);
    }
    out
}

/// Rows [r0, r0 + n) of a pack's matrix (whole groups of 16)
fn part(m: &Mat, r0: usize, n: usize) -> Result<Mat> {
    let nv = m.nv.ok_or_else(|| e("not a pack's matrix"))?;
    let rb = m.cols / 64 * 36;
    Ok(Mat { buf: m.buf.view(r0 * rb, n * rb)?, ty: m.ty, rows: n, cols: m.cols, scales: None, kr: false, nv: Some(nv) })
}

/// The stacked q | gate | k | v rows of the pack in the engine's order, q | k | v | gate, the rows of q's and k's heads as the engine's
/// rotation wants them: Meta's turns features i and i + 64 of a head of 128 by one angle, the GGUF's (llama.cpp's NORM) its 2 i and
/// 2 i + 1 - the same products, their outputs in another order (its converter permutes the matrices the same way)
pub(super) fn qkvg_map(heads: usize, heads_kv: usize, d: usize) -> Vec<i32> {
    let (qd, kd) = (heads * d, heads_kv * d);
    let rot = |at: usize, h: usize| (0..h * d).map(move |r| (at + r / d * d + (r % d) / 2 + (r % 2) * (d / 2)) as i32);
    rot(0, heads).chain(rot(2 * qd, heads_kv)).chain((0..kd).map(|r| (2 * qd + kd + r) as i32)).chain((0..qd).map(|r| (qd + r) as i32)).collect()
}

/// Layer `l`'s weights
pub(super) fn load_layer(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, l: usize, pk: Option<Pack>, loaded: &mut u64) -> Result<Layer> {
    let (qd, kd) = (g.heads * g.head, g.heads_kv * g.head);
    let n = |s: &str| format!("blk.{l}.{s}");
    let qkvg = matrix(f, gpu, pk, &[n("attn_qgkv")], Some(&qkvg_map(g.heads, g.heads_kv, g.head)), 2 * qd + 2 * kd, g.n_embd, loaded)?;
    let gu = matrix(f, gpu, pk, &[n("ffn_gate"), n("ffn_up")], None, 2 * g.n_ff, g.n_embd, loaded)?;
    // the four norms of a layer are stored centred: their weight is 1 + w
    let norm = |s: &str| -> Result<DevBuf> { put_f32(gpu, &floats(f, &n(&format!("{s}.weight")), g.n_embd)?.iter().map(|w| 1.0 + w).collect::<Vec<f32>>()) };
    let q_scale = f.arch_meta("attention.q_scale").and_then(|v| v.as_f64()).ok_or_else(|| e("no attention.q_scale"))? as f32;
    let layer = Layer {
        attn_norm: norm("attn_norm")?,
        q: part(&qkvg, 0, qd)?,
        k: part(&qkvg, qd, kd)?,
        v: part(&qkvg, qd + kd, kd)?,
        gate: part(&qkvg, qd + 2 * kd, qd)?,
        o: matrix(f, gpu, pk, &[n("attn_output")], None, g.n_embd, qd, loaded)?,
        // (the queries' norm is one learned number, the keys' none)
        q_norm: put_f32(gpu, &vec![q_scale; g.head])?,
        k_norm: put_f32(gpu, &vec![1.0; g.head])?,
        post_attn: norm("post_attention_norm")?,
        ffn_norm: norm("ffn_norm")?,
        ffn_gate: part(&gu, 0, g.n_ff)?,
        ffn_up: part(&gu, g.n_ff, g.n_ff)?,
        ffn_down: matrix(f, gpu, pk, &[n("ffn_down")], None, g.n_embd, g.n_ff, loaded)?,
        post_ffn: norm("post_ffw_norm")?,
        _own: Vec::new(),
        qkvg: None,
        gu: None,
    };
    Ok(match pk {
        Some(_) => Layer { qkvg: Some(qkvg), gu: Some(gu), ..layer },
        // (the plain path: the parts, views of the memory kept here)
        None => Layer { _own: vec![qkvg.buf, gu.buf], ..layer },
    })
}

/// The final norm's weight (stored as it is) and the head's rows of the vocabulary (its rows of padding left out)
pub(super) fn load_head(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, pk: Option<Pack>, loaded: &mut u64) -> Result<(DevBuf, Mat)> {
    Ok((put_f32(gpu, &floats(f, "output_norm.weight", g.n_embd)?)?, matrix(f, gpu, pk, &["output".into()], None, g.vocab, g.n_embd, loaded)?))
}

/// The token embedding's scales
pub(super) fn load_embd(f: &Gguf) -> Result<Embd> {
    let t = tensor(f, "token_embd.weight")?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let mut raw = vec![0u8; rows * cols / 16];
    f.read_into(t, planes::scales_at(rows, cols) as u64, &mut raw).map_err(|x| e(x.0))?;
    let per = cols / 16;
    let mut scales = vec![0u8; raw.len()];
    for (r, o) in scales.chunks_exact_mut(per).enumerate() {
        for (g, s) in o.iter_mut().enumerate() {
            *s = raw[planes::scale_index(r, g, cols)];
        }
    }
    Ok(Embd { scales, scale: scale(f, "token_embd")? })
}

impl MuseGlimmer<'_> {
    /// The tokens' rows of the pack's embedding, float32 [t][n_embd]
    pub(super) fn embed_pack(&self, m: &Embd, tokens: &[u32]) -> Result<DevBuf> {
        let ne = self.g.n_embd;
        let (row, per) = (ne / 64 * 36, ne / 16);
        let mut out = vec![0u8; tokens.len() * row];
        let mut codes = vec![0u8; ne / 2];
        for (t, o) in tokens.iter().zip(out.chunks_exact_mut(row)) {
            // (a picture's cell: a stand-in row here, its own written after)
            let t = if vision::is_image(*t) { 0 } else { *t as usize };
            if t >= self.g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", self.g.vocab)));
            }
            self.file.read_into(&self.embd, (t * ne / 2) as u64, &mut codes).map_err(|x| e(x.0))?;
            planes::row_blocks(&codes, |g| m.scales[t * per + g], o);
        }
        let src = self.arena().bytes(out.len())?;
        src.write_async(0, &out)?;
        let n = tokens.len() * ne;
        let x = self.arena().f32(n)?;
        // SAFETY: the rows' blocks -> float32, then x the matrix's scale (no cap).
        self.op("embed nvfp4", || unsafe { (self.k.nvfp4_f32)(self.raw(), GType::NVFP4.code() as c_int, src.ptr(), n as i64, x.fp()) })?;
        self.op("embed nvfp4", || unsafe { (self.k.softcap)(self.raw(), x.fp(), n as i64, m.scale, 0.0) })?;
        Ok(x)
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T for a pack's matrix; `xa`: x already in the form of a pass of t rows
    pub(super) fn matmul_pack(&self, w: &Mat, nv: Nv, x: &DevBuf, xa: Option<&DevBuf>, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let (rows, cols) = (w.rows, w.cols);
        let w16 = &self.dev().w16;
        let Some(pk) = self.pack.filter(|_| nv.tiled) else {
            // the plain path: a slice of rows at a time through half
            self.widened(rows, cols, x, t, y, |r0, nr, dst| {
                let v = w.buf.view(r0 * (cols / 64 * 36), nr * (cols / 64 * 36))?;
                // SAFETY: rows r0.. of the blocks -> nr x cols halfs in dst.
                self.op("nvfp4 f16", || unsafe { (k.nvfp4_f16)(self.raw(), GType::NVFP4.code() as c_int, v.ptr(), (nr * cols) as i64, dst) })
            })?;
            // SAFETY: y [t, rows] x the matrix's scale (no cap).
            return self.op("nv scale", || unsafe { (k.softcap)(self.raw(), y.fp(), (t * rows) as i64, nv.scale, 0.0) });
        };
        let (p, form) = (pk.p, pk.form(t));
        // the head for more rows than a few (a prompt's logits scored): its int8 form is past the work buffer, so the few rows' products
        // SAFETY: arithmetic only.
        if form == ffi::INT8 && xa.is_none() && unsafe { (p.w8_bytes)(rows as i64, cols as i64) } > w16.len {
            for r0 in (0..t).step_by(ffi::FEW) {
                let n = ffi::FEW.min(t - r0);
                let mark = self.arena().mark();
                self.matmul_pack(w, nv, &x.view(r0 * cols * 4, n * cols * 4)?, None, n, &y.view(r0 * rows * 4, n * rows * 4)?)?;
                self.arena().rewind(mark);
            }
            return Ok(());
        }
        let own;
        let xa = match xa {
            Some(q) => q,
            None => {
                own = self.arena().bytes(self.act_bytes(cols, t))?;
                self.act_x(x.fp(), cols, std::ptr::null(), 0, 0, &own, cols, t)?;
                &own
            }
        };
        let (rw, cl, tt) = (rows as i64, cols as i64, t as i64);
        match form {
            // SAFETY: the repacked matrix, x's tiles, y [t, rows].
            ffi::TILES => self.op("nv mv", || unsafe { (p.mv)(self.raw(), w.buf.ptr(), nv.scale, xa.ptr(), y.fp(), cl, rw, tt, 0) }),
            ffi::INT8 => self.product8(w, xa, y, t, false),
            _ => {
                let per = (w16.len / (cols * 2)) / 16 * 16;
                let mut r0 = 0;
                while r0 < rows {
                    let nr = per.min(rows - r0);
                    let v = w.buf.view(r0 * (cols / 64 * 36), nr * (cols / 64 * 36))?;
                    // SAFETY: rows r0.. of the matrix -> nr x cols halfs in the work buffer; y's columns r0.. = xa . them.
                    self.op("nv f16", || unsafe { (p.f16)(self.raw(), v.ptr(), nr as i64, cl, w16.ptr().cast()) })?;
                    self.op("gemm f16", || unsafe {
                        (k.gemm_f16)(self.raw(), tt, nr as i64, cl, xa.ptr().cast(), cl, w16.ptr().cast(), y.fp().add(r0), rw, 0)
                    })?;
                    r0 += nr;
                }
                // SAFETY: y [t, rows] x the matrix's scale (no cap).
                self.op("nv scale", || unsafe { (k.softcap)(self.raw(), y.fp(), (t * rows) as i64, nv.scale, 0.0) })
            }
        }
    }

    /// A prompt pass's W8A8 product: y [t, rows] = xa . W^T, or (`swiglu`: W is gate | up) y [t, rows / 2] = silu(gate . x) (up . x); the matrix
    /// rounded to int8 into the work buffer first
    fn product8(&self, w: &Mat, xa: &DevBuf, y: &DevBuf, t: usize, swiglu: bool) -> Result<()> {
        let p = self.pack.ok_or_else(|| e("the pack's silo"))?.p;
        let nv = w.nv.ok_or_else(|| e("a pack's matrix"))?;
        let w16 = &self.dev().w16;
        let (rw, cl) = (w.rows as i64, w.cols as i64);
        // SAFETY: arithmetic only.
        if unsafe { (p.w8_bytes)(rw, cl) } > w16.len {
            return Err(e(format!("a {rw}x{cl} matrix past the work buffer")));
        }
        // SAFETY: the repacked matrix -> its int8 form, which fits; then y from it and the rows' int8 tiles.
        self.op("nv w8", || unsafe { (p.w8)(self.raw(), w.buf.ptr(), nv.scale, rw, cl, w16.ptr()) })?;
        self.op(if swiglu { "nv gemm8 swiglu" } else { "nv gemm8" }, || unsafe {
            (p.gemm8)(self.raw(), w16.ptr(), xa.ptr(), y.fp(), if swiglu { rw / 2 } else { rw }, cl, rw, t as i64, c_int::from(swiglu))
        })
    }

    /// A prompt pass's attention by the pack's silo when it takes it (`tabs`: the caches' TurboQuant tables, 8 bits both): false, not done
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attn_pack(&self, q: &DevBuf, kc: &DevBuf, vc: &DevBuf, tabs: Option<&[DevBuf; 2]>, t: usize, cap: usize, p0: usize, win: i64, out: &DevBuf) -> Result<bool> {
        let (hq, hk, d) = (self.g.heads as i64, self.g.heads_kv as i64, self.g.head as i64);
        let eight = self.kvq.is_none_or(|k| k.keys == 8 && k.values == 8);
        // SAFETY: arithmetic only.
        let Some(p) = self.pack.filter(|p| p.attn && (tabs.is_none() || eight) && unsafe { (p.p.pattn_supported)(t as i64, hq, hk, d) } != 0) else { return Ok(false) };
        // SAFETY: arithmetic only.
        let part = self.arena().bytes(unsafe { (p.p.pattn_scratch)(t as i64, hq, hk, p0 as i64, win) } as usize)?;
        // (a table: the rotation's signs, then the 256 centroids)
        // SAFETY: the tables hold d + 256 floats and more.
        let cb = |i: usize| tabs.map_or(std::ptr::null(), |x| unsafe { x[i].fp().cast_const().add(d as usize) });
        // SAFETY: q and out [t, hq d], the caches [hk][cap] rows, the scratch as asked.
        self.op(if tabs.is_some() { "nv attention tq" } else { "nv attention" }, || unsafe {
            (p.p.pattn)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), cb(0), cb(1), t as i64, hq, hk, cap as i64, p0 as i64, win, out.fp(), part.ptr())
        })?;
        Ok(true)
    }

    /// A few rows' SwiGLU on their normed input's tiles: gate | up and their activation, as the tiles down reads, in one launch, then down
    pub(super) fn ffn_pack(&self, gu: &Mat, down: &Mat, xa: &DevBuf, h: &DevBuf, out: &DevBuf, t: usize) -> Result<()> {
        let (pk, nv) = (self.pack.ok_or_else(|| e("the pack's silo"))?, gu.nv.ok_or_else(|| e("a pack's matrix"))?);
        let xd = self.arena().bytes(self.act_bytes(gu.rows / 2, t))?;
        // SAFETY: gate | up repacked, the rows' tiles, xd the tiles of t rows of rows / 2.
        self.op("nv mv swiglu", || unsafe {
            (pk.p.gu)(self.raw(), gu.buf.ptr(), nv.scale, xa.ptr(), xd.ptr(), gu.cols as i64, gu.rows as i64, t as i64, 0)
        })?;
        self.matmul(down, h, Some(&xd), t, out)
    }

    /// A prompt pass's SwiGLU on its normed input in the pack's int8 form: gate | up and their activation in one product, then down
    pub(super) fn ffn_pack8(&self, gu: &Mat, down: &Mat, xa: &DevBuf, out: &DevBuf, t: usize) -> Result<()> {
        let h = self.arena().f32(t * gu.rows / 2)?;
        self.product8(gu, xa, &h, t, true)?;
        self.matmul(down, &h, None, t, out)
    }

    /// Whether a pass of t rows runs the joined path (activations made straight into the products' form): the silo's few rows, or any
    /// rows of a pack
    pub(super) fn joined(&self, t: usize) -> bool {
        self.pack.is_some() || t <= self.maxv()
    }

    // ---- activations in the form the target's products take: the split Q8 rows of the museglimmer silo, or a pack's (`Pack::form`)

    pub(super) fn act_bytes(&self, n: usize, t: usize) -> usize {
        match (self.pack, self.silo) {
            // SAFETY: arithmetic only.
            (Some(p), _) => unsafe { (p.p.x_bytes)(p.form(t), n as i64, t as i64) },
            // SAFETY: arithmetic only.
            (None, Some(s)) => unsafe { (s.xq_bytes)(n as i64, t as i64) },
            (None, None) => 0,
        }
    }

    /// Rows x [t][n] / rms(x) * w in the pack's form
    pub(super) fn act_rms(&self, x: &DevBuf, w: &DevBuf, eps: f32, n: usize, t: usize) -> Result<DevBuf> {
        let p = self.pack.ok_or_else(|| e("the pack's silo"))?;
        let xa = self.arena().bytes(self.act_bytes(n, t))?;
        // SAFETY: x [t, n], w n floats -> the normed rows in the form of a pass of t rows.
        self.op("rms x form", || unsafe { (p.p.rms_x)(self.raw(), p.form(t), x.fp(), w.fp(), eps, xa.ptr(), t as i64, n as i64) })?;
        Ok(xa)
    }

    /// Rows a [t][as] (op 0), a sigmoid(b) (1), silu(a) b (2), b [t][bs]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn act_x(&self, a: *const f32, astr: usize, b: *const f32, bstr: usize, op: c_int, xa: &DevBuf, n: usize, t: usize) -> Result<()> {
        let name = ["x form", "gate x form", "swiglu x form"][op as usize];
        if let Some(p) = self.pack {
            // SAFETY: a and b rows as given (the callers' buffers), xa act_bytes(n, t).
            return self.op(name, || unsafe { (p.p.x)(self.raw(), p.form(t), a, astr as i64, b, bstr as i64, op, xa.ptr(), n as i64, t as i64) });
        }
        let s = self.silo.ok_or_else(|| e("the silo"))?;
        match s.xq_s {
            // SAFETY: as above.
            Some(f) if (astr, bstr) != (n, n) => self.op(name, || unsafe { f(self.raw(), a, astr as i64, b, bstr as i64, op, xa.ptr(), n as i64, t as i64) }),
            // SAFETY: as above, the rows n apart.
            _ => self.op(name, || unsafe { (s.xq)(self.raw(), a, b, op, xa.ptr(), n as i64, t as i64) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stacked_rows_take_the_engines_order() {
        let m = qkvg_map(2, 1, 8);
        assert_eq!(m.len(), 48);
        // every row once
        let mut s = m.clone();
        s.sort_unstable();
        assert!(s.iter().enumerate().all(|(i, x)| i as i32 == *x));
        // q's first head: features 0, 4, 1, 5 .. (a pair of the engine's rotation is (i, i + d / 2) of Meta's)
        assert_eq!(m[..8], [0, 4, 1, 5, 2, 6, 3, 7]);
        assert_eq!(m[8..12], [8, 12, 9, 13]);
        // k's (after q | gate), v's as they are, then the gate's
        assert_eq!(m[16..20], [32, 36, 33, 37]);
        assert_eq!(m[24..26], [40, 41]);
        assert_eq!(m[32..34], [16, 17]);
    }

    #[test]
    fn blocks_keep_every_value() {
        // 128 rows of 64 values: codes by a rule, a scale by its place; row 5 of the blocks is row 33
        let (rows, cols) = (128, 64);
        let mut raw = vec![0u8; rows * cols / 2 + rows * cols / 16];
        for (i, b) in raw[..rows * cols / 2].iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        for r in 0..rows {
            for g in 0..4 {
                raw[rows * cols / 2 + planes::scale_index(r, g, cols)] = (r * 4 + g) as u8 & 0x7f;
            }
        }
        let map: Vec<i32> = (0..16).map(|r| if r == 5 { 33 } else { r }).collect();
        let b = blocks(&raw, rows, cols, Some(&map), 16);
        let row = &b[5 * 36..6 * 36];
        assert_eq!(row[..4], [(33 * 4) as u8 & 0x7f, (33 * 4 + 1) as u8 & 0x7f, (33 * 4 + 2) as u8 & 0x7f, (33 * 4 + 3) as u8 & 0x7f]);
        // value 16 s + j: the low nibble of byte 8 s + j; + 8 the high one
        let code = |v: usize| {
            let b = raw[33 * 32 + v / 2];
            if v.is_multiple_of(2) { b & 15 } else { b >> 4 }
        };
        for v in 0..64 {
            let (s, j) = (v / 16, v % 16);
            let x = row[4 + 8 * s + j % 8];
            assert_eq!(if j < 8 { x & 15 } else { x >> 4 }, code(v), "value {v}");
        }
    }
}
