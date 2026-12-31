//! Qwen4-35B-A3B from Basalt's NVFP4 pack (a `.basalt` file, read by `nextsycl_gguf::basalt`; docs/ports/qwen4-nvfp4.md): the
//! loader and the products of its forms, the rest of the engine as for the GGUF. The pack holds each tensor once: routed
//! experts NVFP4 with a float32 scale a matrix, every other projection and the head int8 rows, the hyper-connections E4M3
//! rows (both one scale a row), the small matrices BF16, the draft layer Q8_0 with Q2_0 experts.
//!
//! Two paths. The silo (`kernels/llm/qwen4nvfp4/silo`): every matrix repacked value for value into the matrix unit's operand
//! order at load, its products from the codes. The plain path (NS_Q4N=0, NS_SILO=0, or NS_Q4_EXACT=1 for float32 throughout):
//! the matrices as the file has them, expanded a chunk at a time to half (each value exact) into the shared GEMMs, the
//! scales applied to the results - what the silo is checked against.

use super::*;
use crate::ffi::{PackFns, Seg};

/// The forms by the number the kernels know them by (q4n.h, q4.h)
const I8: i32 = 24;
const E4M3: i32 = 1043;
const F16: i32 = 1;
const NVFP4: i32 = 40;
const Q2_0: i32 = 42;

fn form_of(ty: GType) -> i32 {
    match ty {
        GType::I8 => I8,
        GType::E4M3 => E4M3,
        GType::F16 => F16,
        GType::NVFP4 => NVFP4,
        GType::Q2_0 => Q2_0,
        _ => 0,
    }
}

/// The scales of a layer's routed experts: {gate, up, down, -} each, on the card and here
pub struct Tails {
    buf: DevBuf,
    host: Vec<[f32; 4]>,
}

/// Whether the file is a pack of this model
pub fn is_pack(f: &Gguf) -> bool {
    f.tensor("blk.0.ffn_exps.blob").is_some()
}

/// The pack's silo unless NS_Q4N=0 asks for the plain path (NS_SILO=0 has no silo)
pub(super) fn silo_on(log: &mut dyn FnMut(String)) -> Option<&'static PackFns> {
    if env_str("NS_Q4N").is_some_and(|v| v == "0") {
        log("NS_Q4N=0: the pack's plain path (its matrices expanded to half, the shared GEMMs)".to_string());
        return None;
    }
    let p = ffi::pack_silo();
    log(match p {
        Some(_) => "a Basalt pack: its products from the stored codes on the matrix unit (silo qwen4nvfp4)".to_string(),
        None => "a Basalt pack without its silo (libnextsycl-qwen4nvfp4.so: not there, NS_SILO=0, or NS_SILO_NAME naming another library for it): the plain path, slow".to_string(),
    });
    p
}

/// The ranges (first id, ids) of the head grown to whole groups of 16 rows, merged where they meet
pub fn whole_groups(r: &[(usize, usize)], vocab: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &(a, n) in r {
        let (lo, hi) = (a / 16 * 16, (a + n).div_ceil(16) * 16);
        let hi = hi.min(vocab.div_ceil(16) * 16);
        match out.last_mut() {
            Some(l) if lo <= l.0 + l.1 => l.1 = l.1.max(hi - l.0),
            _ => out.push((lo, hi - lo)),
        }
    }
    out
}

// ---- loading

/// A tensor of float32, BF16 or F16 values
fn floats(f: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = tensor(f, name)?;
    if t.elements() as usize != n {
        return Err(e(format!("{name}: {} values, {n} expected", t.elements())));
    }
    let raw = load_raw(f, t)?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32([c[0], c[1]])).collect(),
        GType::F16 => raw.chunks_exact(2).map(|c| ple::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        other => return Err(e(format!("{name}: {} where floats are expected", other.name()))),
    })
}

fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

/// The codes of a matrix and a scale a row on the card, repacked by the silo when there is one
#[allow(clippy::too_many_arguments)]
fn put_rows(gpu: &Arc<Gpu>, pk: Option<&PackFns>, name: &str, ty: GType, raw: &[u8], scales: &[f32], cols: usize, bytes: &mut u64) -> Result<Mat> {
    let (rows, form) = (scales.len(), form_of(ty));
    // (whole groups of 16 rows of scales: the kernels load 16 at a time)
    let mut sc = scales.to_vec();
    sc.resize(rows.div_ceil(16) * 16, 0.0);
    // SAFETY: plain queries.
    let pk = pk.filter(|p| unsafe { (p.supported)(form, rows as i64, cols as i64) } != 0);
    let codes = match pk {
        // SAFETY: as above.
        Some(p) => unsafe { (p.packed_bytes)(form, rows as i64, cols as i64) },
        None => raw.len(),
    };
    let at = codes.div_ceil(64) * 64;
    let buf = DevBuf::new(gpu, at + sc.len() * 4 + 64)?;
    match pk {
        Some(p) => {
            let tmp = DevBuf::new(gpu, raw.len())?;
            tmp.write(0, raw)?;
            // SAFETY: tmp holds the matrix as the file has it, buf its packed bytes.
            ffi::check(unsafe { (p.pack)(gpu.raw(), form, tmp.ptr(), 0, rows as i64, cols as i64, buf.ptr(), 0, 1) }, name)?;
            gpu.sync()?;
        }
        None => buf.write(0, raw)?,
    }
    buf.write(at, as_bytes(&sc))?;
    *bytes += (codes + rows * 4) as u64;
    Ok(Mat { buf: Arc::new(buf), off: 0, ty, rows, cols, sc: Some(at), tiled: pk.is_some() })
}

/// An int8-row or E4M3-row matrix (its scales beside it as `NAME.scales`)
fn rows_mat(f: &Gguf, gpu: &Arc<Gpu>, pk: Option<&PackFns>, name: &str, bytes: &mut u64) -> Result<Mat> {
    let t = tensor(f, name)?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let scales = floats(f, &format!("{name}.scales"), rows)?;
    if scales.iter().any(|s| !s.is_finite()) {
        return Err(e(format!("{name}: a scale that is not finite")));
    }
    put_rows(gpu, pk, name, t.ty, &load_raw(f, t)?, &scales, cols, bytes)
}

/// f32 -> half, to nearest even (the values here are in half's range)
fn to_half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = f32::from_bits(b & 0x7fff_ffff);
    if a >= 65520.0 {
        return sign | 0x7bff;
    }
    // below half's normals: units of 2^-24; else its 11 bits
    if a < 6.103_515_6e-5 {
        return sign | (a * 16_777_216.0).round_ties_even() as u16;
    }
    let r = (b & 0x7fff_ffff) + 0x0fff + ((b >> 13) & 1);
    sign | (((r >> 13) - (112 << 10)) as u16)
}

/// Rows of floats as half rows with a power of two a row, the row's largest value in [2^14, 2^15): BF16 values down to 2^-29
/// of it stay exact. Returns the halves, the scales, and the values that changed
fn half_rows(v: &[f32], cols: usize) -> (Vec<u8>, Vec<f32>, usize) {
    let (mut out, mut scales, mut changed) = (Vec::with_capacity(v.len() * 2), Vec::with_capacity(v.len() / cols), 0);
    for row in v.chunks_exact(cols) {
        let m = row.iter().fold(0f32, |a, x| a.max(x.abs()));
        // 2^floor(log2 m) by the exponent bits
        let ex = if m > 0.0 { ((m.to_bits() >> 23) & 255) as i32 - 127 } else { 14 };
        let (up, down) = (2f32.powi(14 - ex), 2f32.powi(ex - 14));
        for x in row {
            let h = to_half(x * up);
            changed += usize::from(ple::f16_to_f32(h) * down != *x);
            out.extend_from_slice(&h.to_le_bytes());
        }
        scales.push(down);
    }
    (out, scales, changed)
}

/// A small BF16 matrix as half rows (`half_rows`), so that it shares a launch with the int8 rows beside it
fn half_mat(f: &Gguf, gpu: &Arc<Gpu>, pk: Option<&PackFns>, name: &str, rows: usize, cols: usize, bytes: &mut u64) -> Result<Mat> {
    let v = floats(f, name, rows * cols)?;
    let (h, scales, changed) = half_rows(&v, cols);
    // (values a millionth of their row's largest and less may round; the pack's have none - said when a file does)
    if changed > 0 {
        eprintln!("[qwen4 pack: {name}: {changed} of {} values round in half]", v.len());
    }
    put_rows(gpu, pk, name, GType::F16, &h, &scales, cols, bytes)
}

/// A float32 matrix (the router: its product runs in float32)
fn f32_mat(f: &Gguf, gpu: &Arc<Gpu>, name: &str, rows: usize, cols: usize, bytes: &mut u64) -> Result<Mat> {
    let v = floats(f, name, rows * cols)?;
    let buf = DevBuf::new(gpu, v.len() * 4 + 64)?;
    buf.write(0, as_bytes(&v))?;
    *bytes += (v.len() * 4) as u64;
    Ok(Mat { buf: Arc::new(buf), off: 0, ty: GType::F32, rows, cols, sc: None, tiled: false })
}

/// A draft-layer expert's blob in place of the pack's planes: gate, up and down as Q2_0 blocks (an f16 scale, 16 bytes of
/// codes). The planes: the codes of gate and up row by row in turn, then down's; the scales in the same order
fn q2_blocks(planes: &[u8], ff: usize, n: usize, out: &mut Vec<u8>) {
    let (gb, db) = (n / 64, ff / 64);
    let (down, scales) = (2 * ff * gb * 16, (2 * ff * gb + n * db) * 16);
    let mut rows = |codes: usize, scale: usize, step: usize, count: usize, blocks: usize| {
        for r in 0..count {
            for b in 0..blocks {
                let i = r * step * blocks + b;
                out.extend_from_slice(&planes[scale + 2 * i..scale + 2 * i + 2]);
                out.extend_from_slice(&planes[codes + 16 * i..codes + 16 * i + 16]);
            }
        }
    };
    rows(0, scales, 2, ff, gb);
    rows(gb * 16, scales + gb * 2, 2, ff, gb);
    rows(down, scales + 2 * ff * gb * 2, 1, n, db);
}

/// A layer's routed experts: blobs of gate, up and down as blocks of `ty` (the draft layer's in planes: `q2_blocks`), then
/// (NVFP4) the scale of each
fn experts(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, pk: Option<&PackFns>, name: &str, ty: GType, bytes: &mut u64) -> Result<([Experts; 3], Tails)> {
    let t = tensor(f, name)?;
    let (ne, blob) = (t.shape[0] as usize, t.shape[1] as usize);
    let (n, ff, form) = (g.n_embd, g.ff_exp, form_of(ty));
    let raw_mat = ty.bytes((ff * n) as u64).ok_or_else(|| e(format!("{name}: matrix size")))? as usize;
    if ne != g.n_expert || blob < 3 * raw_mat {
        return Err(e(format!("{name}: {ne} experts of {blob} bytes")));
    }
    let shapes = [(ff, n), (ff, n), (n, ff)];
    // SAFETY: plain queries.
    let pk = pk.filter(|p| shapes.iter().all(|(r, c)| unsafe { (p.supported)(form, *r as i64, *c as i64) } != 0));
    let mat = match pk {
        // SAFETY: as above. (the three matrices take the same room)
        Some(p) => unsafe { (p.packed_bytes)(form, ff as i64, n as i64) },
        None => raw_mat,
    };
    let stride = if pk.is_some() { 3 * mat } else { blob };
    let buf = DevBuf::new(gpu, ne * stride + 64)?;
    let mut host = vec![[1.0f32, 1.0, 1.0, 0.0]; ne];
    // 32 experts at a time through a staging buffer
    let per = 32;
    let tmp = if pk.is_some() { Some(DevBuf::new(gpu, per * blob)?) } else { None };
    let mut piece = vec![0u8; per * blob];
    for first in (0..ne).step_by(per) {
        let cnt = per.min(ne - first);
        let b = &mut piece[..cnt * blob];
        f.read_into(t, (first * blob) as u64, b).map_err(|x| e(x.0))?;
        if ty == GType::Q2_0 {
            let mut v = Vec::with_capacity(b.len());
            b.chunks_exact(blob).for_each(|x| q2_blocks(x, ff, n, &mut v));
            b.copy_from_slice(&v);
        }
        for (i, x) in b.chunks_exact(blob).enumerate() {
            if blob >= 3 * raw_mat + 16 {
                for (s, c) in host[first + i].iter_mut().zip(x[3 * raw_mat..].chunks_exact(4)) {
                    *s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            // (Q2_0's scales go into half x 2^13: q4n.hpp)
            if ty == GType::Q2_0 && x[..3 * raw_mat].chunks_exact(18).any(|k| ple::f16_to_f32(u16::from_le_bytes([k[0], k[1]])).abs() >= 7.99) {
                return Err(e(format!("{name}: a Q2_0 scale past 8")));
            }
        }
        match (pk, &tmp) {
            (Some(p), Some(tmp)) => {
                tmp.write(0, b)?;
                for (i, (r, c)) in shapes.iter().enumerate() {
                    // SAFETY: tmp holds cnt blobs, buf ne strides; each matrix inside its blob and its stride.
                    unsafe {
                        let (src, dst) = (tmp.ptr().cast::<u8>().add(i * raw_mat), buf.ptr().cast::<u8>().add(first * stride + i * mat));
                        ffi::check((p.pack)(gpu.raw(), form, src.cast(), blob as i64, *r as i64, *c as i64, dst.cast(), stride as i64, cnt as i64), name)?;
                    }
                }
                gpu.sync()?;
            }
            _ => buf.write(first * stride, b)?,
        }
    }
    if host.iter().flatten().any(|s| !s.is_finite()) {
        return Err(e(format!("{name}: an expert's scale that is not finite")));
    }
    let tails = DevBuf::from_f32(gpu, &host.iter().flatten().copied().collect::<Vec<f32>>())?;
    *bytes += (ne * stride + ne * 16) as u64;
    let buf = Arc::new(buf);
    let ex = |i: usize| Experts { buf: buf.clone(), off: i * mat, ty, cols: shapes[i].1, stride };
    Ok(([ex(0), ex(1), ex(2)], Tails { buf: tails, host }))
}

/// Layer `l`'s weights
pub(super) fn load_layer(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, l: usize, pk: Option<&PackFns>, bytes: &mut u64) -> Result<Layer> {
    let n = g.n_embd;
    let p = |s: &str| format!("blk.{l}.{s}");
    let hc = |part: &str, bytes: &mut u64| -> Result<Hc> {
        Ok(Hc {
            down_inject: rows_mat(f, gpu, pk, &p(&format!("hc_{part}_down.weight")), bytes)?,
            inj: Some(half_mat(f, gpu, pk, &p(&format!("hc_{part}_inject.weight")), g.hc, g.hc * n, bytes)?),
            up: rows_mat(f, gpu, pk, &p(&format!("hc_{part}_up.weight")), bytes)?,
            norm: load_f32(f, gpu, &p(&format!("hc_{part}_norm.weight")), g.hc * n, bytes)?,
            inject: true,
        })
    };
    let (hc_attn, hc_ffn) = (hc("attn", bytes)?, hc("ffn", bytes)?);
    let mix = if g.is_gdn(l) {
        Mixer::Gdn(Box::new(Gdn {
            qkv: rows_mat(f, gpu, pk, &p("attn_qkv.weight"), bytes)?,
            z: rows_mat(f, gpu, pk, &p("attn_gate.weight"), bytes)?,
            beta: half_mat(f, gpu, pk, &p("ssm_beta.weight"), g.gdn_v, n, bytes)?,
            alpha: half_mat(f, gpu, pk, &p("ssm_alpha.weight"), g.gdn_v, n, bytes)?,
            conv: load_f32(f, gpu, &p("ssm_conv1d.weight"), g.conv_dim() * g.gdn_conv, bytes)?,
            a: load_f32(f, gpu, &p("ssm_a"), g.gdn_v, bytes)?,
            dt: load_f32(f, gpu, &p("ssm_dt.bias"), g.gdn_v, bytes)?,
            norm: load_f32(f, gpu, &p("ssm_norm.weight"), g.gdn_d, bytes)?,
            out: rows_mat(f, gpu, pk, &p("ssm_out.weight"), bytes)?,
        }))
    } else {
        Mixer::Qsa(Box::new(Qsa {
            q: rows_mat(f, gpu, pk, &p("attn_q.weight"), bytes)?,
            k: rows_mat(f, gpu, pk, &p("attn_k.weight"), bytes)?,
            v: rows_mat(f, gpu, pk, &p("attn_v.weight"), bytes)?,
            o: rows_mat(f, gpu, pk, &p("attn_output.weight"), bytes)?,
            qn: load_f32(f, gpu, &p("attn_q_norm.weight"), g.head_dim, bytes)?,
            kn: load_f32(f, gpu, &p("attn_k_norm.weight"), g.head_dim, bytes)?,
            iq: load_f32(f, gpu, &p("indexer.q_proj.weight"), g.idx_heads * g.idx_dim * n, bytes)?,
            ik: load_f32(f, gpu, &p("indexer.k_proj.weight"), g.idx_dim * n, bytes)?,
            iqn: load_f32(f, gpu, &p("indexer.q_norm.weight"), g.idx_dim, bytes)?,
            ikn: load_f32(f, gpu, &p("indexer.k_norm.weight"), g.idx_dim, bytes)?,
        }))
    };
    let ([gate, up, down], tails) = experts(f, gpu, g, pk, &p("ffn_exps.blob"), GType::NVFP4, bytes)?;
    let moe = Moe {
        router: f32_mat(f, gpu, &p("ffn_gate_inp.weight"), g.n_expert, n, bytes)?,
        sh_gate_inp: load_f32(f, gpu, &p("ffn_gate_inp_shexp.weight"), n, bytes)?,
        gate,
        up,
        down,
        sh_gate: rows_mat(f, gpu, pk, &p("ffn_gate_shexp.weight"), bytes)?,
        sh_up: rows_mat(f, gpu, pk, &p("ffn_up_shexp.weight"), bytes)?,
        sh_down: rows_mat(f, gpu, pk, &p("ffn_down_shexp.weight"), bytes)?,
        pk: Some(tails),
    };
    let ple = if l == g.ple_layer {
        let heads = g.ple_heads() * g.ple_dim;
        Some(PleW {
            key: load_f32(f, gpu, &p("ple_key.weight"), g.hc * n * heads, bytes)?,
            value: load_f32(f, gpu, &p("ple_value.weight"), n * heads, bytes)?,
            nk: load_f32(f, gpu, &p("ple_norm_key.weight"), g.hc * n, bytes)?,
            nq: load_f32(f, gpu, &p("ple_norm_query.weight"), g.hc * n, bytes)?,
            nc: load_f32(f, gpu, &p("ple_norm_conv.weight"), g.hc * n, bytes)?,
            conv: load_f32(f, gpu, &p("ple_conv1d.weight"), g.hc * n * g.ple_conv, bytes)?,
        })
    } else {
        None
    };
    Ok(Layer { hc_attn, hc_ffn, mix, moe, ple })
}

/// The final mixer and the head
pub(super) fn load_head(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, pk: Option<&PackFns>, bytes: &mut u64) -> Result<(Hc, Mat)> {
    let head = Hc {
        down_inject: rows_mat(f, gpu, pk, "output_hc_down.weight", bytes)?,
        inj: None,
        up: rows_mat(f, gpu, pk, "output_hc_up.weight", bytes)?,
        norm: load_f32(f, gpu, "output_hc_norm.weight", g.hc * g.n_embd, bytes)?,
        inject: false,
    };
    Ok((head, rows_mat(f, gpu, pk, "output.weight", bytes)?))
}

/// Two Q8_0 matrices of the same rows side by side: row r is a's then b's (whole blocks: the bytes joined)
fn joined(f: &Gguf, gpu: &Arc<Gpu>, a: &str, b: &str, bytes: &mut u64) -> Result<Mat> {
    let (ta, tb) = (tensor(f, a)?, tensor(f, b)?);
    let rows = ta.shape[0] as usize;
    if ta.ty != GType::Q8_0 || tb.ty != GType::Q8_0 || tb.shape[0] as usize != rows {
        return Err(e(format!("{a} and {b}: Q8_0 rows of one count expected")));
    }
    let (ra, rb) = (load_raw(f, ta)?, load_raw(f, tb)?);
    let (la, lb) = (ra.len() / rows, rb.len() / rows);
    let mut raw = Vec::with_capacity(ra.len() + rb.len());
    for r in 0..rows {
        raw.extend_from_slice(&ra[r * la..(r + 1) * la]);
        raw.extend_from_slice(&rb[r * lb..(r + 1) * lb]);
    }
    let buf = DevBuf::new(gpu, raw.len() + 64)?;
    buf.write(0, &raw)?;
    *bytes += raw.len() as u64;
    Ok(Mat { buf: Arc::new(buf), off: 0, ty: GType::Q8_0, rows, cols: (ta.shape[1] + tb.shape[1]) as usize, sc: None, tiled: false })
}

/// The draft layer (None: a pack without one): its Q8_0 matrices on the engine's own Q8_0 products, its hyper-connections and
/// experts the pack's
pub(super) fn load_mtp(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, pk: Option<&PackFns>, bytes: &mut u64) -> Result<Option<Mtp>> {
    if g.n_nextn == 0 {
        return Ok(None);
    }
    let n = g.n_embd;
    let p = |s: &str| format!("mtp.{s}");
    let hc = |part: &str, inject: bool, bytes: &mut u64| -> Result<Hc> {
        Ok(Hc {
            down_inject: rows_mat(f, gpu, pk, &p(&format!("{part}.input_mix_weight_down.weight")), bytes)?,
            inj: if inject { Some(half_mat(f, gpu, pk, &p(&format!("{part}.block_inject_weight.weight")), g.hc, g.hc * n, bytes)?) } else { None },
            up: rows_mat(f, gpu, pk, &p(&format!("{part}.input_mix_weight_up.weight")), bytes)?,
            norm: load_f32(f, gpu, &p(&format!("{part}.hc_norm.weight")), g.hc * n, bytes)?,
            inject,
        })
    };
    // the indexer's q and k are one Q8_0 matrix: q's rows, then k's
    let qk = "mtp.self_attn.indexer.index_qk_proj.weight";
    let t = tensor(f, qk)?;
    let (iqn, ikn) = (g.idx_heads * g.idx_dim, g.idx_dim);
    if t.ty != GType::Q8_0 || t.shape != [(iqn + ikn) as u64, n as u64] {
        return Err(e(format!("{qk}: {} {:?}", t.ty.name(), t.shape)));
    }
    let mut v = vec![0f32; (iqn + ikn) * n];
    ple::decode_q8_row(&load_raw(f, t)?, &mut v);
    let (iq, ik) = (DevBuf::from_f32(gpu, &v[..iqn * n])?, DevBuf::from_f32(gpu, &v[iqn * n..])?);
    *bytes += (v.len() * 4) as u64;
    let hc_attn = hc("attn_hyper_connection", true, bytes)?;
    let hc_ffn = hc("mlp_hyper_connection", true, bytes)?;
    let mix = Mixer::Qsa(Box::new(Qsa {
        q: load_mat(f, gpu, &p("self_attn.q_proj.weight"), bytes)?,
        k: load_mat(f, gpu, &p("self_attn.k_proj.weight"), bytes)?,
        v: load_mat(f, gpu, &p("self_attn.v_proj.weight"), bytes)?,
        o: load_mat(f, gpu, &p("self_attn.o_proj.weight"), bytes)?,
        qn: load_f32(f, gpu, &p("self_attn.q_norm.weight"), g.head_dim, bytes)?,
        kn: load_f32(f, gpu, &p("self_attn.k_norm.weight"), g.head_dim, bytes)?,
        iq,
        ik,
        iqn: load_f32(f, gpu, &p("self_attn.indexer.q_layernorm.weight"), g.idx_dim, bytes)?,
        ikn: load_f32(f, gpu, &p("self_attn.indexer.k_layernorm.weight"), g.idx_dim, bytes)?,
    }));
    let ([gate, up, down], tails) = experts(f, gpu, g, pk, "mtp.experts.blob", GType::Q2_0, bytes)?;
    let moe = Moe {
        router: f32_mat(f, gpu, &p("mlp.gate.weight"), g.n_expert, n, bytes)?,
        sh_gate_inp: load_f32(f, gpu, &p("mlp.shared_expert_gate.weight"), n, bytes)?,
        gate,
        up,
        down,
        sh_gate: load_mat(f, gpu, &p("mlp.shared_expert.gate_proj.weight"), bytes)?,
        sh_up: load_mat(f, gpu, &p("mlp.shared_expert.up_proj.weight"), bytes)?,
        sh_down: load_mat(f, gpu, &p("mlp.shared_expert.down_proj.weight"), bytes)?,
        pk: Some(tails),
    };
    Ok(Some(Mtp {
        layer: Layer { hc_attn, hc_ffn, mix, moe, ple: None },
        eh: joined(f, gpu, &p("fc_embedding.weight"), &p("fc_hidden.weight"), bytes)?,
        enorm: load_f32(f, gpu, &p("pre_fc_norm_embedding.weight"), n, bytes)?,
        hnorm: load_f32(f, gpu, &p("pre_fc_norm_hidden.weight"), g.hc * n, bytes)?,
        head: hc("hyper_connection_mixer", false, bytes)?,
    }))
}

// ---- the products

/// A product of `pack_prod`: the matrix, its results y [t][stride], what is applied to them (q4n.h's `post`)
type Prod<'a> = (&'a Mat, *mut f32, usize, i32);

impl Mat {
    /// A pack matrix as the silo's kernels take it, from row `first` (a multiple of 16) on
    fn seg(&self, first: usize, rows: usize, y: *mut f32, ys: usize, post: i32) -> Seg {
        let sc = self.sc.unwrap_or(0);
        // (a group of 16 rows is as long packed as its codes: NVFP4 and Q2_0 matrices are experts, not these)
        let gb = self.cols * if self.ty == GType::F16 { 2 } else { 1 };
        // SAFETY: rows [first, first + rows) are the matrix's.
        let (w, s) = unsafe { (self.ptr().add(first * gb), self.buf.ptr().cast::<u8>().add(sc).cast::<f32>().add(first)) };
        Seg { w: w.cast(), s: s.cast_const(), y, ys: ys as i64, form: form_of(self.ty), rows: rows as i32, post, pad: 0 }
    }
}

/// The values of a chunk of the plain path's expansion
const PLAIN_CHUNK: usize = 24 << 20;

/// The inputs an int8 activation scale covers (NS_Q4N_A8; the silo's i8.cpp)
const A8_BLOCK: usize = 256;

impl Qwen4<'_> {
    pub fn is_pack(&self) -> bool {
        self.output.sc.is_some()
    }

    /// y_i [t][stride] = W_i . x for pack matrices over the same rows x [t][cols]
    pub(super) fn pack_prod(&self, ws: &[Prod], x: *const f32, t: usize) -> Result<()> {
        let raw = self.raw();
        let cols = ws.first().ok_or_else(|| e("pack_prod: no matrix"))?.0.cols;
        if let (Some(p), true) = (self.pk, ws.iter().all(|w| w.0.tiled)) {
            let mut segs: Vec<Seg> = ws.iter().map(|(m, y, ys, post)| m.seg(0, m.rows, *y, *ys, *post)).collect();
            let ar = self.ar();
            let m = ar.mark();
            if self.pack_a8 && !self.few(t) && t > 8 && cols.is_multiple_of(A8_BLOCK) {
                let (i8s, rest): (Vec<Seg>, Vec<Seg>) = segs.into_iter().partition(|s| s.form == form_of(GType::I8));
                if !i8s.is_empty() {
                    let rows = t.div_ceil(16) * 16;
                    let (x8, sx) = (ar.bytes(rows * cols)?, ar.f32(rows * cols / A8_BLOCK)?);
                    // SAFETY: x t * cols floats, x8 and sx the rows rounded up to 16, each y t rows of its stride (the callers').
                    unsafe {
                        ffi::check((p.rowtiles_i8)(raw, x, cols as i64, t as i64, cols as i64, x8.ptr(), sx.fp()), "q4n int8 row tiles")?;
                        for s in i8s.chunks(4) {
                            ffi::check((p.gemm_i8)(raw, s.len() as i32, s.as_ptr(), x8.ptr(), sx.fp(), cols as i64, t as i64), "q4n int8 gemm")?;
                        }
                    }
                }
                segs = rest;
                if segs.is_empty() {
                    ar.rewind(m);
                    return Ok(());
                }
            }
            // more than 8 rows as the matrix unit's row tiles (8 rows each; the kernels take up to 32 at a time: the tail's
            // tiles are read, not written)
            let xa = if t > 8 { Some(self.row_tiles(p, x, t, cols)?) } else { None };
            let xp = xa.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast_const());
            // SAFETY: the matrices are on the card in the silo's tiles, x t * cols floats, each y t rows of its stride (the callers').
            unsafe {
                if self.few(t) {
                    for s in segs.chunks(4) {
                        ffi::check((p.mv)(raw, s.len() as i32, s.as_ptr(), x, cols as i64, xp, cols as i64, t as i64), "q4n mv")?;
                    }
                } else if t > 8 {
                    for s in segs.chunks(4) {
                        ffi::check((p.gemm)(raw, s.len() as i32, s.as_ptr(), xp, cols as i64, t as i64), "q4n gemm")?;
                    }
                } else {
                    return Err(e("pack_prod: a prompt pass of at most 8 rows takes the few-row path"));
                }
            }
            ar.rewind(m);
            return Ok(());
        }
        // the plain path: the stored values expanded (exact), the shared GEMMs, the rows' scales on the results
        for (w, y, ys, _) in ws {
            let vb = if w.ty == GType::F16 { 2 } else { 1 };
            // SAFETY: the codes and scales of the matrix, y t rows of ys floats (the callers').
            unsafe {
                let sc = self.buf_scales(w);
                self.plain_prod(form_of(w.ty), w.ptr(), w.cols * vb, w.rows, w.cols, x, t, *y, *ys)?;
                ffi::check((self.k.scale_rows)(raw, *y, t as i64, *ys as i64, w.rows as i64, sc, 0), "scale rows")?;
            }
        }
        Ok(())
    }

    /// The rows x [t][cols] as row tiles (q4n.h), the last tiles' missing rows zeros, in the arena
    fn row_tiles(&self, p: &PackFns, x: *const f32, t: usize, cols: usize) -> Result<DevBuf> {
        let rows = t.div_ceil(32) * 32;
        let xa = self.ar().bytes(rows * cols * 2)?;
        // SAFETY: x holds t * cols floats (the callers'), xa the rows rounded up to 32.
        ffi::check(unsafe { (p.rowtiles)(self.raw(), x, cols as i64, std::ptr::null(), t as i64, cols as i64, xa.ptr()) }, "q4n rowtiles")?;
        Ok(xa)
    }

    fn buf_scales(&self, w: &Mat) -> *const f32 {
        // SAFETY: sc is inside the matrix's buffer (put_rows).
        unsafe { w.buf.ptr().cast::<u8>().add(w.sc.unwrap_or(0)).cast::<f32>().cast_const() }
    }

    /// y [t][ys] = x . W^T for `rows` stored rows of `row_bytes` at `w`, without their scales: a chunk of rows at a time as half
    /// (float32 with NS_Q4_EXACT) into the shared GEMM
    #[allow(clippy::too_many_arguments)]
    fn plain_prod(&self, form: i32, w: *const u8, row_bytes: usize, rows: usize, cols: usize, x: *const f32, t: usize, y: *mut f32, ys: usize) -> Result<()> {
        let (raw, ar) = (self.raw(), self.ar());
        let m = ar.mark();
        let vb = if self.exact { 4 } else { 2 };
        let chunk = (PLAIN_CHUNK / cols).clamp(1, rows);
        let tmp = ar.bytes(chunk * cols * vb)?;
        let xh = if self.exact { None } else { Some(ar.bytes(t * cols * 2)?) };
        if let Some(h) = &xh {
            // SAFETY: x holds t * cols floats, h as many halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, x, h.ptr().cast::<u16>(), (t * cols) as i64) }, "to_f16")?;
        }
        for r0 in (0..rows).step_by(chunk) {
            let nr = chunk.min(rows - r0);
            // SAFETY: rows [r0, r0 + nr) are the matrix's; tmp holds nr * cols values; y t rows of ys >= rows floats.
            unsafe {
                ffi::check((self.k.pack_expand)(raw, form, w.add(r0 * row_bytes).cast(), (nr * cols) as i64, tmp.ptr(), i32::from(xh.is_some())), "expand")?;
                let (tt, nn, kk) = (t as i64, nr as i64, cols as i64);
                match &xh {
                    Some(h) => ffi::check((self.k.gemm_f16)(raw, tt, nn, kk, h.ptr().cast::<u16>().cast_const(), kk, tmp.ptr().cast::<u16>().cast_const(), y.add(r0), ys as i64, 0), "gemm_f16")?,
                    None => ffi::check((self.k.gemm)(raw, tt, nn, kk, x, kk, tmp.fp().cast_const(), y.add(r0), ys as i64, 0), "gemm")?,
                }
            }
        }
        ar.rewind(m);
        Ok(())
    }

    /// One expert's matrix (`part` 0 gate, 1 up, 2 down) on cnt rows, plainly
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_expert_prod(&self, m: &Experts, tails: &Tails, part: usize, ex: usize, rows: usize, x: *const f32, cnt: usize, y: *mut f32) -> Result<()> {
        let rb = m.ty.bytes(m.cols as u64).ok_or_else(|| e("an expert's row"))? as usize;
        self.plain_prod(form_of(m.ty), m.ptr(ex), rb, rows, m.cols, x, cnt, y, rows)?;
        // SAFETY: tails holds 4 floats an expert; y cnt * rows floats.
        ffi::check(unsafe { (self.k.scale_rows)(self.raw(), y, cnt as i64, rows as i64, rows as i64, tails.buf.fp().cast_const().add(4 * ex + part), 1) }, "expert scale")
    }

    /// The logits of the head's rows in `rs` (whole groups of 16: `whole_groups`) for one row x, one range after another in lg
    pub(super) fn pack_head_rows(&self, rs: &[(usize, usize)], x: *const f32, lg: *mut f32) -> Result<()> {
        let o = &self.output;
        let mut at = 0;
        if let (Some(p), true) = (self.pk, o.tiled) {
            let mut segs = Vec::new();
            for &(a, n) in rs {
                // SAFETY: lg holds the ranges' rows.
                segs.push(o.seg(a, n, unsafe { lg.add(at) }, n, 0));
                at += n;
            }
            for s in segs.chunks(4) {
                // SAFETY: rows of the head on the card, x one row, the outputs as above.
                ffi::check(unsafe { (p.mv)(self.raw(), s.len() as i32, s.as_ptr(), x, o.cols as i64, std::ptr::null(), o.cols as i64, 1) }, "q4n mv")?;
            }
            return Ok(());
        }
        for &(a, n) in rs {
            // SAFETY: rows [a, a + n) of the head, lg's floats [at, at + n).
            unsafe {
                self.plain_prod(form_of(o.ty), o.ptr().add(a * o.cols), o.cols, n, o.cols, x, 1, lg.add(at), n)?;
                ffi::check((self.k.scale_rows)(self.raw(), lg.add(at), 1, n as i64, n as i64, self.buf_scales(o).add(a), 0), "scale rows")?;
            }
            at += n;
        }
        Ok(())
    }

    /// A few-row pass's hyper-connection mix on the normed streams xn [t][4][n]: the down rows' SiLU and the inject weights in
    /// one launch, the up rows' sigmoid and the streams' mean in another
    pub(super) fn pack_hc_few(&self, hc: &Hc, xn: &DevBuf, mixed: &DevBuf, inj: Option<&DevBuf>, t: usize) -> Result<()> {
        let p = self.pk.ok_or_else(|| e("no pack silo"))?;
        let (n, s, rank) = (self.g.n_embd, self.g.hc, self.g.hc_rank);
        let ar = self.ar();
        let m = ar.mark();
        let lo = ar.f32(t * rank)?;
        let mut ws: Vec<Prod> = vec![(&hc.down_inject, lo.fp(), rank, 1)];
        if let (Some(w), Some(y)) = (&hc.inj, inj) {
            ws.push((w, y.fp(), s, 2));
        }
        self.pack_prod(&ws, xn.fp(), t)?;
        let up = hc.up.seg(0, hc.up.rows, std::ptr::null_mut(), 0, 0);
        let la = if t > 8 { Some(self.row_tiles(p, lo.fp(), t, rank)?) } else { None };
        let lp = la.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast_const());
        // SAFETY: the up matrix [4 n][rank] on the card, lo t * rank floats, xn t * 4 * n, mixed t * n.
        ffi::check(unsafe { (p.hc_upmix)(self.raw(), up.w, up.s, lo.fp(), lp, xn.fp(), mixed.fp(), rank as i64, n as i64, t as i64) }, "q4n hc upmix")?;
        ar.rewind(m);
        Ok(())
    }

    /// A prompt pass's streams: R [t][4][n] += blk x 2 sigmoid(inj) (when given), and with `norm` the row tiles of their norm (the
    /// next mixer's input) into xa
    pub(super) fn pack_phc_norm(&self, r: &DevBuf, upd: Option<(&DevBuf, &DevBuf)>, norm: Option<&DevBuf>, xa: &DevBuf, t: usize) -> Result<()> {
        let p = self.pk.ok_or_else(|| e("no pack silo"))?;
        let nul = std::ptr::null::<f32>();
        let (b, i) = upd.map_or((nul, nul), |(b, i)| (b.fp().cast_const(), i.fp().cast_const()));
        let (nw, x) = norm.map_or((nul, std::ptr::null_mut()), |n| (n.fp().cast_const(), xa.ptr()));
        // SAFETY: r t * 4 * n floats, blk t * n, inj t * 4, the norm 4 * n, xa t rounded up to 32 rows of 4 * n halves (layers_fwd).
        ffi::check(unsafe { (p.phc_norm)(self.raw(), r.fp(), b, i, nw, x, t as i64, self.g.hc as i64, self.g.n_embd as i64, self.g.eps) }, "q4n prompt hc norm")
    }

    /// A prompt pass's mix of the normed streams' row tiles: the mixed row [t][n] and the inject weights [t][4]
    pub(super) fn pack_phc_mix(&self, hc: &Hc, xa: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf)> {
        let p = self.pk.ok_or_else(|| e("no pack silo"))?;
        let (n, s, rank) = (self.g.n_embd, self.g.hc, self.g.hc_rank);
        let ar = self.ar();
        let (mixed, inj) = (ar.f32(t * n)?, ar.f32(t * s)?);
        let m = ar.mark();
        let la = ar.bytes(t.div_ceil(32) * 32 * rank * 2)?;
        let none = std::ptr::null_mut();
        let (d, u, i) = (hc.down_inject.seg(0, rank, none, 0, 0), hc.up.seg(0, s * n, none, 0, 0), hc.inj.as_ref().map(|m| m.seg(0, s, none, 0, 0)));
        let ip = i.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: the matrices on the card in tiles, xa and la as above, inj t * 4 floats, mixed t * n.
        ffi::check(unsafe { (p.phc_mix)(self.raw(), &d, ip, &u, xa.ptr(), la.ptr(), inj.fp(), mixed.fp(), t as i64, s as i64, n as i64, rank as i64) }, "q4n prompt hc mix")?;
        ar.rewind(m);
        Ok((mixed, inj))
    }

    /// The routed experts of a few rows: ys [t K][n], each slot its expert's down . (silu(gate . h) (up . h)); in a pass of
    /// several rows each distinct expert's weights are read once for the rows that picked it
    pub(super) fn pack_experts_few(&self, w: &Moe, tails: &Tails, h: &DevBuf, ids: &DevBuf, ys: &DevBuf, t: usize) -> Result<()> {
        let p = self.pk.ok_or_else(|| e("no pack silo"))?;
        let (n, nu, ff) = (self.g.n_embd as i64, self.g.n_used, self.g.ff_exp);
        let (raw, ar) = (self.raw(), self.ar());
        let k = t * nu;
        if ys.floats() < k * n as usize || h.floats() < t * n as usize {
            return Err(e("pack experts: a buffer too small"));
        }
        let m = ar.mark();
        let hh = ar.bytes(k * ff * 2)?;
        let idp = ids.ptr().cast::<i32>().cast_const();
        let uni = if t > 1 { Some(ar.bytes((1 + k * 10) * 4)?) } else { None };
        let up = uni.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast::<i32>().cast_const());
        let (g, d, form) = (&w.gate, &w.down, form_of(w.gate.ty));
        // SAFETY: ids k ids < n_expert (the router's), uni its table; the experts' buffer n_expert strides; hh k * ff halves, ys k * n floats.
        unsafe {
            if let Some(u) = &uni {
                ffi::check((p.experts_index)(raw, idp, k as i64, u.ptr().cast::<i32>()), "q4n experts index")?;
            }
            let ts = tails.buf.fp().cast_const();
            ffi::check((p.experts_gu)(raw, form, g.buf.ptr(), g.stride as i64, w.up.off as i64, ts, idp, up, h.fp(), nu as i64, hh.ptr(), n, ff as i64, k as i64), "q4n experts gate | up")?;
            ffi::check((p.experts_down)(raw, form, d.buf.ptr(), d.stride as i64, d.off as i64, ts, idp, up, hh.ptr(), ys.fp(), n, ff as i64, k as i64), "q4n experts down")?;
        }
        ar.rewind(m);
        Ok(())
    }

    /// The shared expert of a few rows: sd [t][n]
    pub(super) fn pack_shared_few(&self, w: &Moe, h: &DevBuf, sd: &DevBuf, t: usize) -> Result<()> {
        let ar = self.ar();
        let m = ar.mark();
        let ffs = self.g.ff_shared;
        let (sg, su) = (ar.f32(t * ffs)?, ar.f32(t * ffs)?);
        self.pack_prod(&[(&w.sh_gate, sg.fp(), ffs, 0), (&w.sh_up, su.fp(), ffs, 0)], h.fp(), t)?;
        // SAFETY: sg / su t * ffs floats.
        ffi::check(unsafe { (self.k.swiglu)(self.raw(), sg.fp(), su.fp(), sg.fp(), (t * ffs) as i64) }, "swiglu")?;
        self.matmul(&w.sh_down, &sg, t, sd)?;
        ar.rewind(m);
        Ok(())
    }

    /// A prompt pass's routed experts: the rows in expert order as the matrix unit's operands, gate | up | SwiGLU in one launch
    /// and down in another over tiles of up to 64 rows of an expert, then each token's weighted sum into `out`
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pack_experts_prompt(&self, w: &Moe, tails: &Tails, h: &DevBuf, t: usize, idv: &[usize], wts: &DevBuf, out: &DevBuf) -> Result<()> {
        let p = self.pk.ok_or_else(|| e("no pack silo"))?;
        let (n, ne, nu, ff) = (self.g.n_embd, self.g.n_expert, self.g.n_used, self.g.ff_exp);
        let (raw, ar) = (self.raw(), self.ar());
        // SAFETY: plain query.
        let mt = unsafe { (p.tile_rows)() } as usize;
        // each expert's rows from a multiple of 8 (a row tile holds one expert's rows)
        let (plan, rows) = plan_tiles(idv, nu, ne, mt);
        let ntiles = plan.tiles.len() / 3;
        let m = ar.mark();
        let lists = ar.bytes((2 * rows + plan.tiles.len()) * 4)?;
        let mut buf = plan.token;
        buf.extend_from_slice(&plan.slot);
        buf.extend_from_slice(&plan.tiles);
        // SAFETY: plain ints as bytes.
        lists.write_async(0, unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len() * 4) })?;
        let xa = ar.bytes(rows * n * 2)?;
        let ha = ar.bytes(rows * ff * 2)?;
        let ys = ar.bytes(t * nu * n * 2)?;
        let lp = lists.ptr().cast::<i32>().cast_const();
        let form = form_of(w.gate.ty);
        // SAFETY: lists holds token [rows], slot [rows], tiles [ntiles][3], every entry in range (plan_tiles); h t * n floats; the
        // buffers as sized above; the experts' buffer n_expert strides.
        unsafe {
            let (slot, tiles, ts) = (lp.add(rows), lp.add(2 * rows), tails.buf.fp().cast_const());
            let (g, d) = (&w.gate, &w.down);
            ffi::check((p.rowtiles)(raw, h.fp(), n as i64, lp, rows as i64, n as i64, xa.ptr()), "q4n rowtiles")?;
            ffi::check((p.pexperts_gu)(raw, form, g.buf.ptr(), g.stride as i64, w.up.off as i64, ts, tiles, ntiles as i64, xa.ptr(), ha.ptr(), n as i64, ff as i64), "q4n prompt experts gate | up")?;
            ffi::check((p.pexperts_down)(raw, form, d.buf.ptr(), d.stride as i64, d.off as i64, ts, tiles, ntiles as i64, ha.ptr(), slot, ys.ptr(), n as i64, ff as i64), "q4n prompt experts down")?;
            ffi::check((p.pcombine)(raw, ys.ptr(), wts.fp(), out.fp(), t as i64, nu as i64, n as i64), "q4n combine")?;
        }
        ar.rewind(m);
        Ok(())
    }
}

/// A prompt pass's rows by expert: per row its token and its (token, rank) slot (-1: padding), the tiles (expert, first row / 8, rows)
struct TilePlan {
    token: Vec<i32>,
    slot: Vec<i32>,
    tiles: Vec<i32>,
}

fn plan_tiles(idv: &[usize], nu: usize, ne: usize, mt: usize) -> (TilePlan, usize) {
    let mut count = vec![0usize; ne];
    for &x in idv {
        count[x] += 1;
    }
    let mut start = vec![0usize; ne];
    let mut rows = 0;
    let mut tiles = Vec::new();
    for x in 0..ne {
        start[x] = rows;
        let mut a = 0;
        while a < count[x] {
            let m = mt.min(count[x] - a);
            tiles.extend_from_slice(&[x as i32, ((rows + a) / 8) as i32, m as i32]);
            a += m;
        }
        rows += count[x].div_ceil(8) * 8;
    }
    let (mut token, mut slot) = (vec![-1i32; rows], vec![-1i32; rows]);
    for (i, &x) in idv.iter().enumerate() {
        token[start[x]] = (i / nu) as i32;
        slot[start[x]] = i as i32;
        start[x] += 1;
    }
    (TilePlan { token, slot, tiles }, rows)
}

#[path = "pack_check.rs"]
mod check;
pub use check::kernels;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draft_experts_planes_become_blocks() {
        // 64 x 128 (gate, up: 64 rows of 2 blocks) and 128 x 64 (down: 128 rows of one), every block's bytes its own number
        let (ff, n) = (64usize, 128usize);
        let id = |part: usize, r: usize, b: usize| (part * 256 + r * 2 + b) as u16;
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        let mut put = |v: u16| {
            codes.extend(std::iter::repeat_n(v.to_le_bytes(), 8).flatten());
            scales.extend(v.to_le_bytes());
        };
        for r in 0..ff {
            for part in 0..2 {
                (0..2).for_each(|b| put(id(part, r, b)));
            }
        }
        (0..n).for_each(|r| put(id(2, r, 0)));
        codes.extend(&scales);
        let mut out = Vec::new();
        q2_blocks(&codes, ff, n, &mut out);
        assert_eq!(out.len(), codes.len());
        for (i, k) in out.chunks_exact(18).enumerate() {
            let want = if i < 256 { id(i / 128, i % 128 / 2, i % 2) } else { id(2, i - 256, 0) };
            assert!(k.chunks_exact(2).all(|c| c == want.to_le_bytes()), "block {i}");
        }
    }

    #[test]
    fn a_heads_ranges_are_whole_groups() {
        assert_eq!(whole_groups(&[(0, 65536), (248_044, 276)], 248_320), vec![(0, 65536), (248_032, 288)]);
        // ranges that meet once grown are one
        assert_eq!(whole_groups(&[(0, 20), (30, 4)], 100), vec![(0, 48)]);
        assert_eq!(whole_groups(&[(90, 10)], 100), vec![(80, 32)]);
    }

    #[test]
    fn halves_round_to_nearest_even() {
        for (v, h) in [(0.0f32, 0u16), (1.0, 0x3c00), (-2.0, 0xc000), (65504.0, 0x7bff), (5.960_464_5e-8, 1), (6.103_515_6e-5, 0x0400), (1.0 + 1.0 / 2048.0, 0x3c00), (1.0 + 3.0 / 2048.0, 0x3c02)] {
            assert_eq!(to_half(v), h, "{v}");
        }
        for h in (0..0x7c00u16).step_by(7) {
            assert_eq!(to_half(ple::f16_to_f32(h)), h);
        }
    }

    #[test]
    fn half_rows_keep_bf16_values() {
        // BF16 values over 2^29 of range in a row: exact; the scale is a power of two
        let bf = |x: f32| f32::from_bits(x.to_bits() & 0xffff_0000);
        let row: Vec<f32> = (0..64).map(|i| bf(1.37 * (-0.63f32).powi(i % 40) * 3e-3)).collect();
        let (h, s, changed) = half_rows(&row, 64);
        assert_eq!((h.len(), s.len(), changed), (128, 1, 0));
        assert_eq!(s[0].to_bits() & 0x007f_ffff, 0);
        // a zero row has a scale and zeros
        let (h, s, changed) = half_rows(&[0.0; 4], 4);
        assert!(h.iter().all(|b| *b == 0) && s[0].is_finite() && changed == 0);
    }

    #[test]
    fn a_prompts_rows_are_tiled_by_expert() {
        // 3 tokens of 2 experts each
        let (p, rows) = plan_tiles(&[1, 0, 1, 3, 1, 0], 2, 4, 64);
        assert_eq!(rows, 24);
        assert_eq!(p.tiles, vec![0, 0, 2, 1, 1, 3, 3, 2, 1]);
        assert_eq!(&p.token[..3], &[0, 2, -1]);
        assert_eq!(&p.slot[..3], &[1, 5, -1]);
        assert_eq!(&p.token[8..12], &[0, 1, 2, -1]);
        assert_eq!(&p.slot[16..18], &[3, -1]);
        // an expert with more rows than a tile takes several, each from a multiple of 8
        let ids = vec![2usize; 150];
        let (p, rows) = plan_tiles(&ids, 1, 4, 64);
        assert_eq!((rows, p.tiles), (152, vec![2, 0, 64, 2, 8, 64, 2, 16, 22]));
    }
}
