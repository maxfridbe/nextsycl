//! K-quants made on the host, ggml's reference quantizers (no importance matrix): q4_K (`quantize_row_q4_K_ref`) and
//! q5_K (`quantize_row_q5_K_ref`) from Q8_0, Q6_K, Q4_K or F16 blocks. Per 32 values a scale and a minimum found by a
//! least-squares search over candidate scales, a block's 8 scales and minimums in 6 bits against its largest. And q3_K
//! (`quantize_row_q3_K_ref`: per 16 values a signed scale by an RMSE search, 6 bits against the block's largest, levels
//! -4..3) and q2_K (`quantize_row_q2_K_ref`: per 16 values a scale and a minimum in 4 bits, levels 0..3, the error taken
//! absolute). Engines use them to make smaller copies of matrices their files keep wide (deepseek41's dense layers, the
//! MiniMax DSpark and Muse Glimmer DFlash drafters: `nextsycl llm requant-draft`).

use crate::safetensors::f16_to_f32;

/// A float as an f16's bits, rounded to nearest even
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 0xFF {
        return sign | 0x7C00 | if m != 0 { 0x200 } else { 0 };
    }
    let e = e - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let (h, rest) = (m >> shift, m & ((1 << shift) - 1));
        let half = 1u32 << (shift - 1);
        let mut h = h;
        if rest > half || (rest == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let (mut h, rest) = (((e as u32) << 10) | (m >> 13), m & 0x1FFF);
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

pub fn nearest_int(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// ggml's make_qkx2_quants: n values to L in 0..=nmax as `scale * L + min` (min <= 0), the error weighted; returns
/// (scale, -min)
#[allow(clippy::too_many_arguments)] // ggml's own signature, kept so the port reads against it
pub fn make_qkx2_quants(n: usize, nmax: i32, x: &[f32], weights: &[f32], l: &mut [u8], laux: &mut [u8], rmin: f32, rdelta: f32, nstep: i32) -> (f32, f32) {
    qkx2(n, nmax, x, weights, l, laux, rmin, rdelta, nstep, false)
}

/// make_qkx2_quants with ggml's `use_mad`: the error absolute (q2_K), else squared
#[allow(clippy::too_many_arguments)] // ggml's own signature
fn qkx2(n: usize, nmax: i32, x: &[f32], weights: &[f32], l: &mut [u8], laux: &mut [u8], rmin: f32, rdelta: f32, nstep: i32, use_mad: bool) -> (f32, f32) {
    let err = |d: f32| if use_mad { d.abs() } else { d * d };
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_mad = 0.0f32;
    for i in 0..n {
        let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = q as u8;
        best_mad += weights[i] * err(scale * q as f32 + min - x[i]);
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = q as u8;
            let (w, qf) = (weights[i], q as f32);
            sum_l += w * qf;
            sum_l2 += w * qf * qf;
            sum_xl += w * qf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut mad = 0.0f32;
            for i in 0..n {
                mad += weights[i] * err(this_scale * laux[i] as f32 + this_min - x[i]);
            }
            if mad < best_mad {
                l[..n].copy_from_slice(&laux[..n]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// ggml's get_scale_min_k4
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The 6-bit scales and minimums of a K-quant block (d, dmin, the 12 packed bytes) and its levels L in 0..=nmax
/// against them: q4_K's and q5_K's shared first half
fn k_scales(x: &[f32], nmax: i32, rmin: f32, nstep: i32, l: &mut [u8; 256]) -> (u16, u16, [u8; 12]) {
    let mut laux = [0u8; 32];
    let (mut scales, mut mins) = ([0f32; 8], [0f32; 8]);
    let mut weights = [0f32; 32];
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for j in 0..8 {
        let xs = &x[32 * j..32 * j + 32];
        let sum_x2: f32 = xs.iter().map(|v| v * v).sum();
        let av_x = (sum_x2 / 32.0).sqrt();
        for i in 0..32 {
            weights[i] = av_x + xs[i].abs();
        }
        let (s, m) = make_qkx2_quants(32, nmax, xs, &weights, &mut l[32 * j..32 * j + 32], &mut laux, rmin, 0.1, nstep);
        scales[j] = s;
        mins[j] = m;
        max_scale = max_scale.max(s);
        max_min = max_min.max(m);
    }
    let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let mut sc = [0u8; 12];
    for j in 0..8 {
        let ls = nearest_int(inv_scale * scales[j]).min(63) as u8;
        let lm = nearest_int(inv_min * mins[j]).min(63) as u8;
        if j < 4 {
            sc[j] = ls;
            sc[j + 4] = lm;
        } else {
            sc[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
            sc[j - 4] |= (ls >> 4) << 6;
            sc[j] |= (lm >> 4) << 6;
        }
    }
    let d = f32_to_f16(max_scale / 63.0);
    let dmin = f32_to_f16(max_min / 63.0);
    // the levels again against the stored (6-bit, f16) scales
    for j in 0..8 {
        let (s, m) = scale_min_k4(j, &sc);
        let dd = f16_to_f32(d) * s as f32;
        if dd == 0.0 {
            continue;
        }
        let dm = f16_to_f32(dmin) * m as f32;
        for ii in 0..32 {
            l[32 * j + ii] = nearest_int((x[32 * j + ii] + dm) / dd).clamp(0, nmax) as u8;
        }
    }
    (d, dmin, sc)
}

/// One 256-value block as a 144-byte q4_K block (d, dmin, 12 bytes of scales, 128 bytes of nibbles)
pub fn q4k_block(x: &[f32], out: &mut [u8]) {
    let mut l = [0u8; 256];
    let (d, dmin, sc) = k_scales(x, 15, -1.0, 20, &mut l);
    out[0..2].copy_from_slice(&d.to_le_bytes());
    out[2..4].copy_from_slice(&dmin.to_le_bytes());
    out[4..16].copy_from_slice(&sc);
    for j in (0..256).step_by(64) {
        for k in 0..32 {
            out[16 + j / 2 + k] = l[j + k] | (l[j + k + 32] << 4);
        }
    }
}

/// One 256-value block as a 176-byte q5_K block (d, dmin, 12 bytes of scales, 32 bytes of high bits, 128 of nibbles)
pub fn q5k_block(x: &[f32], out: &mut [u8]) {
    let mut l = [0u8; 256];
    let (d, dmin, sc) = k_scales(x, 31, -0.5, 15, &mut l);
    out[0..2].copy_from_slice(&d.to_le_bytes());
    out[2..4].copy_from_slice(&dmin.to_le_bytes());
    out[4..16].copy_from_slice(&sc);
    let (qh, ql) = out[16..176].split_at_mut(32);
    qh.fill(0);
    let (mut m1, mut m2) = (1u8, 2u8);
    for (c, n) in (0..256).step_by(64).enumerate() {
        for j in 0..32 {
            let (mut l1, mut l2) = (l[n + j], l[n + j + 32]);
            if l1 > 15 {
                l1 -= 16;
                qh[j] |= m1;
            }
            if l2 > 15 {
                l2 -= 16;
                qh[j] |= m2;
            }
            ql[32 * c + j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
}

/// ggml's make_q3_quants (do_rmse): n values to L in 0..2 nmax as `scale * (L - nmax)`; returns the scale
fn make_q3_quants(n: usize, nmax: i32, x: &[f32], l: &mut [i8]) -> f32 {
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in &x[..n] {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l[..n].fill(0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..n {
        let q = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = q as i8;
        let w = x[i] * x[i];
        sumlx += w * x[i] * q as f32;
        suml2 += w * (q * q) as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..n {
            let w = x[i] * x[i];
            let li = l[i] as f32;
            let mut slx = sumlx - w * x[i] * li;
            if slx > 0.0 {
                let mut sl2 = suml2 - w * li * li;
                let nl = nearest_int(x[i] * sl2 / slx).clamp(-nmax, nmax - 1);
                if nl != l[i] as i32 {
                    slx += w * x[i] * nl as f32;
                    sl2 += w * (nl * nl) as f32;
                    if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l[i] = nl as i8;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    for v in &mut l[..n] {
        *v += nmax as i8;
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}

/// 256 levels of 2 bits into q2_K / q3_K's 64 bytes: byte 32 h + k holds levels 128 h + k, + 32, + 64, + 96
fn pack2(l: &[u8; 256], qs: &mut [u8]) {
    for j in (0..256).step_by(128) {
        for k in 0..32 {
            qs[j / 4 + k] = l[j + k] | (l[j + k + 32] << 2) | (l[j + k + 64] << 4) | (l[j + k + 96] << 6);
        }
    }
}

/// One 256-value block as an 84-byte q2_K block (16 bytes of 4-bit scale | minimum << 4, 64 bytes of 2-bit levels, d, dmin)
pub fn q2k_block(x: &[f32], out: &mut [u8]) {
    let (mut l, mut laux) = ([0u8; 256], [0u8; 16]);
    let (mut scales, mut mins, mut weights) = ([0f32; 16], [0f32; 16], [0f32; 16]);
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    for j in 0..16 {
        let xs = &x[16 * j..16 * j + 16];
        for i in 0..16 {
            weights[i] = xs[i].abs();
        }
        let (s, m) = qkx2(16, 3, xs, &weights, &mut l[16 * j..16 * j + 16], &mut laux, -0.5, 0.1, 15, true);
        scales[j] = s;
        mins[j] = m;
        max_scale = max_scale.max(s);
        max_min = max_min.max(m);
    }
    let mut sc = [0u8; 16];
    let mut d = f32_to_f16(0.0);
    if max_scale > 0.0 {
        let iscale = 15.0 / max_scale;
        for j in 0..16 {
            sc[j] = nearest_int(iscale * scales[j]) as u8;
        }
        d = f32_to_f16(max_scale / 15.0);
    }
    let mut dmin = f32_to_f16(0.0);
    if max_min > 0.0 {
        let iscale = 15.0 / max_min;
        for j in 0..16 {
            sc[j] |= (nearest_int(iscale * mins[j]) as u8) << 4;
        }
        dmin = f32_to_f16(max_min / 15.0);
    }
    for j in 0..16 {
        let dd = f16_to_f32(d) * (sc[j] & 0xF) as f32;
        if dd == 0.0 {
            continue;
        }
        let dm = f16_to_f32(dmin) * (sc[j] >> 4) as f32;
        for i in 0..16 {
            l[16 * j + i] = nearest_int((x[16 * j + i] + dm) / dd).clamp(0, 3) as u8;
        }
    }
    out[..16].copy_from_slice(&sc);
    pack2(&l, &mut out[16..80]);
    out[80..82].copy_from_slice(&d.to_le_bytes());
    out[82..84].copy_from_slice(&dmin.to_le_bytes());
}

/// One 256-value block as a 110-byte q3_K block (32 bytes of high bits, 64 of 2-bit low parts, 12 of 6-bit scales, d)
pub fn q3k_block(x: &[f32], out: &mut [u8]) {
    let mut li = [0i8; 256];
    let mut scales = [0f32; 16];
    let (mut max_scale, mut amax) = (0f32, 0f32);
    for j in 0..16 {
        scales[j] = make_q3_quants(16, 4, &x[16 * j..16 * j + 16], &mut li[16 * j..16 * j + 16]);
        if scales[j].abs() > amax {
            amax = scales[j].abs();
            max_scale = scales[j];
        }
    }
    let mut sc = [0u8; 12];
    let mut d = f32_to_f16(0.0);
    if max_scale != 0.0 {
        let iscale = -32.0 / max_scale;
        for j in 0..16 {
            let q = (nearest_int(iscale * scales[j]).clamp(-32, 31) + 32) as u8;
            if j < 8 {
                sc[j] = q & 0xF;
            } else {
                sc[j - 8] |= (q & 0xF) << 4;
            }
            sc[j % 4 + 8] |= (q >> 4) << (2 * (j / 4));
        }
        d = f32_to_f16(1.0 / iscale);
    }
    let mut l = [0u8; 256];
    for (o, v) in l.iter_mut().zip(&li) {
        *o = *v as u8;
    }
    for j in 0..16 {
        let s = q3k_scale(&sc, j);
        let dd = f16_to_f32(d) * s as f32;
        if dd == 0.0 {
            continue;
        }
        for i in 0..16 {
            l[16 * j + i] = (nearest_int(x[16 * j + i] / dd).clamp(-4, 3) + 4) as u8;
        }
    }
    // the high bit of level j at byte j % 32, bit j / 32; the low two bits packed as q2_K's
    let (hm, rest) = out.split_at_mut(32);
    hm.fill(0);
    for (j, v) in l.iter_mut().enumerate() {
        if *v > 3 {
            hm[j % 32] |= 1 << (j / 32);
            *v -= 4;
        }
    }
    pack2(&l, &mut rest[..64]);
    rest[64..76].copy_from_slice(&sc);
    rest[76..78].copy_from_slice(&d.to_le_bytes());
}

/// q3_K's signed 6-bit scale j (0..15) of its 12 bytes
fn q3k_scale(sc: &[u8], j: usize) -> i32 {
    let lo = if j < 8 { sc[j] & 0xF } else { sc[j - 8] >> 4 };
    (lo | (((sc[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i32 - 32
}

/// A q2_K block (84 bytes) as floats: ggml's dequantize_row_q2_K
pub fn deq2k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16_to_f32(u16::from_le_bytes([b[80], b[81]])), f16_to_f32(u16::from_le_bytes([b[82], b[83]])));
    let (sc, qs) = (&b[..16], &b[16..80]);
    for (v, o) in y.iter_mut().enumerate().take(256) {
        let (h, u) = (v / 128, v % 128);
        let k = u % 32;
        let s = sc[8 * h + 2 * (u / 32) + k / 16];
        let q = (qs[32 * h + k] >> (2 * (u / 32))) & 3;
        *o = d * (s & 0xF) as f32 * q as f32 - dmin * (s >> 4) as f32;
    }
}

/// A q3_K block (110 bytes) as floats: ggml's dequantize_row_q3_K
pub fn deq3k(b: &[u8], y: &mut [f32]) {
    let (hm, qs, sc) = (&b[..32], &b[32..96], &b[96..108]);
    let d = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
    for (v, o) in y.iter_mut().enumerate().take(256) {
        let (h, u) = (v / 128, v % 128);
        let k = u % 32;
        let s = q3k_scale(sc, 8 * h + 2 * (u / 32) + k / 16);
        let high = hm[k] & (1 << (4 * h + u / 32)) != 0;
        let q = ((qs[32 * h + k] >> (2 * (u / 32))) & 3) as i32 - if high { 0 } else { 4 };
        *o = d * s as f32 * q as f32;
    }
}

/// A q4_K block (144 bytes) as floats: ggml's dequantize_row_q4_K
pub fn deq4k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16_to_f32(u16::from_le_bytes([b[0], b[1]])), f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
    for j in 0..4 {
        let (s0, m0) = scale_min_k4(2 * j, &b[4..16]);
        let (s1, m1) = scale_min_k4(2 * j + 1, &b[4..16]);
        for l in 0..32 {
            let q = b[16 + 32 * j + l];
            y[64 * j + l] = d * s0 as f32 * (q & 0xF) as f32 - dmin * m0 as f32;
            y[64 * j + 32 + l] = d * s1 as f32 * (q >> 4) as f32 - dmin * m1 as f32;
        }
    }
}

/// A q5_K block (176 bytes) as floats: ggml's dequantize_row_q5_K
pub fn deq5k(b: &[u8], y: &mut [f32]) {
    let (d, dmin) = (f16_to_f32(u16::from_le_bytes([b[0], b[1]])), f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
    let (qh, ql) = (&b[16..48], &b[48..176]);
    for j in 0..4 {
        let (s0, m0) = scale_min_k4(2 * j, &b[4..16]);
        let (s1, m1) = scale_min_k4(2 * j + 1, &b[4..16]);
        let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
        for l in 0..32 {
            let q = ql[32 * j + l];
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[64 * j + l] = d * s0 as f32 * ((q & 0xF) + h1) as f32 - dmin * m0 as f32;
            y[64 * j + 32 + l] = d * s1 as f32 * ((q >> 4) + h2) as f32 - dmin * m1 as f32;
        }
    }
}

/// What a quantizer reads
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum From {
    Q8_0,
    Q6K,
    Q4K,
    F16,
}

impl From {
    /// the bytes of 256 values
    pub fn block_bytes(self) -> usize {
        match self {
            From::Q8_0 => 272,
            From::Q6K => 210,
            From::Q4K => 144,
            From::F16 => 512,
        }
    }
}

/// A 256-value block of Q8_0 (8 x 34 bytes: an f16 scale, 32 int8), Q6_K (210 bytes), Q4_K (144) or F16 (512 bytes) as floats
pub fn dequant_block(from: From, b: &[u8], x: &mut [f32; 256]) {
    if from == From::Q4K {
        deq4k(b, x);
        return;
    }
    if from == From::F16 {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        }
        return;
    }
    if from == From::Q8_0 {
        for s in 0..8 {
            let blk = &b[s * 34..s * 34 + 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..32 {
                x[s * 32 + i] = d * (blk[2 + i] as i8) as f32;
            }
        }
        return;
    }
    // ql[128], qh[64], scales[16] (int8), d
    let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
    for n in 0..2 {
        let (ql, qh, sc) = (&b[n * 64..], &b[128 + n * 32..], &b[192 + n * 8..]);
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            x[n * 128 + l] = d * (sc[is] as i8) as f32 * q1 as f32;
            x[n * 128 + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            x[n * 128 + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            x[n * 128 + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// `src` (`n` values of `from`, a multiple of 256) re-quantized a 256-value block at a time by `block` into `out_bytes`
/// a block, on all cores
fn requantize(src: &[u8], n: usize, from: From, out_bytes: usize, block: fn(&[f32], &mut [u8])) -> Vec<u8> {
    let sb = from.block_bytes();
    assert!(n.is_multiple_of(256) && src.len() == n / 256 * sb);
    let nb = n / 256;
    let mut out = vec![0u8; nb * out_bytes];
    let threads = std::thread::available_parallelism().map_or(8, |p| p.get()).min(32);
    let per = nb.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(per * out_bytes).enumerate() {
            sc.spawn(move || {
                let mut x = [0f32; 256];
                for (bi, ob) in chunk.chunks_mut(out_bytes).enumerate() {
                    let b = ti * per + bi;
                    dequant_block(from, &src[b * sb..(b + 1) * sb], &mut x);
                    block(&x, ob);
                }
            });
        }
    });
    out
}

/// Q8_0, Q6_K or F16 blocks -> q4_K blocks, `n` values (a multiple of 256), on all cores
pub fn to_q4k(src: &[u8], n: usize, from: From) -> Vec<u8> {
    requantize(src, n, from, 144, q4k_block)
}

/// Q8_0, Q6_K or F16 blocks -> q5_K blocks, `n` values (a multiple of 256), on all cores
pub fn to_q5k(src: &[u8], n: usize, from: From) -> Vec<u8> {
    requantize(src, n, from, 176, q5k_block)
}

/// Q8_0, Q6_K, Q4_K or F16 blocks -> q3_K blocks, `n` values (a multiple of 256), on all cores
pub fn to_q3k(src: &[u8], n: usize, from: From) -> Vec<u8> {
    requantize(src, n, from, 110, q3k_block)
}

/// Q8_0, Q6_K, Q4_K or F16 blocks -> q2_K blocks, `n` values (a multiple of 256), on all cores
pub fn to_q2k(src: &[u8], n: usize, from: From) -> Vec<u8> {
    requantize(src, n, from, 84, q2k_block)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// q4_K blocks dequantized as ggml's dequantize_row_q4_K
    fn deq4(b: &[u8]) -> Vec<f32> {
        let (d, dmin) = (f16_to_f32(u16::from_le_bytes([b[0], b[1]])), f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
        let mut y = vec![0f32; 256];
        for j in 0..4 {
            let (s0, m0) = scale_min_k4(2 * j, &b[4..16]);
            let (s1, m1) = scale_min_k4(2 * j + 1, &b[4..16]);
            for l in 0..32 {
                let q = b[16 + 32 * j + l];
                y[64 * j + l] = d * s0 as f32 * (q & 0xF) as f32 - dmin * m0 as f32;
                y[64 * j + 32 + l] = d * s1 as f32 * (q >> 4) as f32 - dmin * m1 as f32;
            }
        }
        y
    }

    /// q5_K blocks dequantized as ggml's dequantize_row_q5_K
    fn deq5(b: &[u8]) -> Vec<f32> {
        let (d, dmin) = (f16_to_f32(u16::from_le_bytes([b[0], b[1]])), f16_to_f32(u16::from_le_bytes([b[2], b[3]])));
        let (qh, ql) = (&b[16..48], &b[48..176]);
        let mut y = vec![0f32; 256];
        let (mut u1, mut u2) = (1u8, 2u8);
        for j in 0..4 {
            let (s0, m0) = scale_min_k4(2 * j, &b[4..16]);
            let (s1, m1) = scale_min_k4(2 * j + 1, &b[4..16]);
            for l in 0..32 {
                let q = ql[32 * j + l];
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                y[64 * j + l] = d * s0 as f32 * ((q & 0xF) + h1) as f32 - dmin * m0 as f32;
                y[64 * j + 32 + l] = d * s1 as f32 * ((q >> 4) + h2) as f32 - dmin * m1 as f32;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
        y
    }

    /// smooth + noisy data as Q8_0 blocks
    fn q8_0_of(x: &[f32]) -> Vec<u8> {
        let mut src = Vec::new();
        for blk in x.chunks(32) {
            let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            src.extend(f32_to_f16(d).to_le_bytes());
            for v in blk {
                src.push(((v / d).round() as i8) as u8);
            }
        }
        src
    }

    fn rel(x: &[f32], y: &[f32]) -> f32 {
        (x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / x.iter().map(|a| a * a).sum::<f32>()).sqrt()
    }

    #[test]
    fn q4k_and_q5k_of_q8_0_are_close() {
        let n = 512;
        let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0 * (1.0 + (i / 32) as f32 * 0.1)).collect();
        let src = q8_0_of(&x);
        let q4 = to_q4k(&src, n, From::Q8_0);
        assert_eq!(q4.len(), 2 * 144);
        let e4 = rel(&x, &q4.chunks(144).flat_map(deq4).collect::<Vec<_>>());
        let q5 = to_q5k(&src, n, From::Q8_0);
        assert_eq!(q5.len(), 2 * 176);
        let e5 = rel(&x, &q5.chunks(176).flat_map(deq5).collect::<Vec<_>>());
        // 4-bit levels: about a 30th of a block's range; 5-bit: half that
        assert!(e4 < 0.08, "q4_K relative error {e4}");
        assert!(e5 < 0.04 && e5 < e4 * 0.7, "q5_K relative error {e5} (q4_K {e4})");
    }

    fn back(q: &[u8], bb: usize, f: fn(&[u8], &mut [f32])) -> Vec<f32> {
        q.chunks(bb).flat_map(|b| {
            let mut y = vec![0f32; 256];
            f(b, &mut y);
            y
        }).collect()
    }

    #[test]
    fn q3k_and_q2k_of_q4k_are_close_and_ordered() {
        let n = 1024;
        let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0 * (1.0 + (i / 32) as f32 * 0.1)).collect();
        let q4 = to_q4k(&q8_0_of(&x), n, From::Q8_0);
        // the q4_K blocks read back the same by the test's and the shared dequantizer
        let x4: Vec<f32> = q4.chunks(144).flat_map(deq4).collect();
        let mut blk = [0f32; 256];
        dequant_block(From::Q4K, &q4[..144], &mut blk);
        assert_eq!(&blk[..], &x4[..256]);
        let q3 = to_q3k(&q4, n, From::Q4K);
        assert_eq!(q3.len(), 4 * 110);
        let e3 = rel(&x4, &back(&q3, 110, deq3k));
        let q2 = to_q2k(&q4, n, From::Q4K);
        assert_eq!(q2.len(), 4 * 84);
        let e2 = rel(&x4, &back(&q2, 84, deq2k));
        let e4 = rel(&x, &x4);
        // fewer levels, more error: q4_K < q3_K < q2_K
        assert!(e3 < 0.15 && e3 > e4, "q3_K relative error {e3} (q4_K {e4})");
        assert!(e2 < 0.3 && e2 > e3, "q2_K relative error {e2} (q3_K {e3})");
    }

    #[test]
    fn q3k_and_q2k_reach_every_level() {
        // a ramp through zero: q3_K's levels -4..3 against its signed scale (some high bits set, some not), q2_K's 0..3
        // above its minimum
        let x: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        let mut b3 = [0u8; 110];
        q3k_block(&x, &mut b3);
        assert!(b3[..32].iter().any(|b| *b != 0) && b3[..32].iter().any(|b| *b != 0xFF));
        let mut y = [0f32; 256];
        deq3k(&b3, &mut y);
        assert!(rel(&x, &y) < 0.1, "q3_K {}", rel(&x, &y));
        let mut b2 = [0u8; 84];
        q2k_block(&x, &mut b2);
        deq2k(&b2, &mut y);
        assert!(rel(&x, &y) < 0.15, "q2_K {}", rel(&x, &y));
        // zeros stay zeros
        let z = [0f32; 256];
        q2k_block(&z, &mut b2);
        q3k_block(&z, &mut b3);
        deq2k(&b2, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
        deq3k(&b3, &mut y);
        assert!(y.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn q5k_levels_use_the_high_bits() {
        // a ramp over the full range: the top levels need the fifth bit, and every value comes back within the 6-bit minimums' step (0.875 / 63)
        let x: Vec<f32> = (0..256).map(|i| i as f32 / 255.0).collect();
        let mut out = [0u8; 176];
        q5k_block(&x, &mut out);
        assert!(out[16..48].iter().any(|b| *b != 0));
        let y = deq5(&out);
        let worst = x.iter().zip(&y).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 0.02, "worst error {worst}");
        assert!(rel(&x, &y) < 0.02);
    }
}
