//! The per-layer embedding's host half: a token's 16 table rows from its 2- and 3-gram (Strata's `ngram_rows`,
//! src/kernels/ngram.cpp), read from the file and decoded (IQ4_NL or Q4_0, 160 values a row). The GPU half is the PLE block in
//! the glue. Rows are read with `pread` from many threads (a prompt chunk reads 16 a token from a 27 GiB table: the
//! page cache keeps what repeats). A decode window's few rows are asked of the kernel all at once first
//! (`posix_fadvise` WILLNEED: the reads of the rows not in the page cache go to the disk together), then read in
//! turn: read one after another from the disk, a 4-token window's 64 rows cost ~6 ms of a ~30 ms window.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const POSIX_FADV_WILLNEED: i32 = 3;

/// NS_Q4_PLE_PREFETCH=0: a window's rows read one after another without asking for them together first
fn prefetch() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("NS_Q4_PLE_PREFETCH").map_or(true, |v| v != "0"))
}

use nextsycl_gguf::{GType, Gguf};

use crate::model::Geometry;

/// IQ4_NL's 16 levels (ggml's kvalues_iq4nl)
const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// Q4_0's: q - 8 (ggml's dequantize_row_q4_0). Both types are 18-byte blocks of 32 (an f16 scale, then 16 bytes of split
/// halves), so a row decodes the same way through its type's levels
const Q40: [i8; 16] = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];

/// the levels of a table type this reads (UkisAI's GSQ-RCO files store IQ4_NL, their standard GGUFs Q4_0)
pub fn levels(ty: GType) -> Option<[f32; 16]> {
    let l = match ty {
        GType::IQ4NL => &IQ4NL,
        GType::Q4_0 => &Q40,
        _ => return None,
    };
    Some(l.map(|v| v as f32))
}

/// A row of 18-byte blocks (an f16 scale, 16 bytes of split halves) of the type with these levels, as floats
pub fn decode_row(levels: &[f32; 16], buf: &[u8], o: &mut [f32]) {
    for (b, blk) in buf.chunks(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16 {
            o[b * 32 + j] = d * levels[(blk[2 + j] & 15) as usize];
            o[b * 32 + j + 16] = d * levels[(blk[2 + j] >> 4) as usize];
        }
    }
}

/// A row of Q8_0 blocks (an f16 scale, 32 int8) as floats (a Basalt pack's token embedding)
pub fn decode_q8_row(buf: &[u8], o: &mut [f32]) {
    for (blk, o) in buf.chunks_exact(34).zip(o.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (v, q) in o.iter_mut().zip(&blk[2..]) {
            *v = d * f32::from(*q as i8);
        }
    }
}

pub struct Table {
    file: File,
    offset: u64,
    rows: u64,
    row_bytes: usize,
    dim: usize,
    heads: usize,
    per_ngram: usize,
    ngram: usize,
    eos: i64,
    mult: Vec<u64>,
    vocab: Vec<u64>,
    offsets: Vec<u64>,
    levels: [f32; 16],
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

impl Table {
    pub fn open(g: &Geometry, f: &Gguf) -> nextsycl_core::Result<Table> {
        let t = f.tensor("per_layer_token_embd.weight").ok_or_else(|| nextsycl_core::Error("per_layer_token_embd.weight is missing".into()))?;
        let Some(levels) = levels(t.ty) else {
            return Err(nextsycl_core::Error(format!("{}: {} rows; this engine reads IQ4_NL or Q4_0", t.name, t.ty.name())));
        };
        let file = File::open(&f.paths[t.shard]).map_err(|e| nextsycl_core::Error(format!("{}: {e}", f.paths[t.shard].display())))?;
        let dim = g.ple_dim;
        Ok(Table {
            file,
            offset: t.offset,
            rows: g.ple_rows,
            row_bytes: dim / 32 * 18,
            dim,
            heads: g.ple_heads(),
            per_ngram: g.ple_per_gram,
            ngram: g.ple_ngram,
            eos: g.ple_eos,
            mult: g.ple_mult.clone(),
            vocab: g.ple_vocab.clone(),
            offsets: g.ple_offsets.clone(),
            levels,
        })
    }

    /// The rows of `tokens` (16 each), `prev` the two tokens before the first (oldest first; -1: none), advanced
    pub fn rows(&self, tokens: &[u32], prev: &mut [i32; 2]) -> Vec<u32> {
        let n_prev = self.ngram - 1;
        let mut out = Vec::with_capacity(tokens.len() * self.heads);
        for &tok in tokens {
            let mut ctx = vec![0i64; self.ngram];
            ctx[0] = tok as i64;
            let mut cut = false;
            for s in 1..self.ngram {
                // `prev` is oldest first: s positions back is entry n_prev - s; a missing or EOS predecessor cuts it and
                // every older one (they read as EOS)
                let t = if cut { -1 } else { prev[n_prev - s] as i64 };
                cut = cut || t < 0 || t == self.eos;
                ctx[s] = if cut { self.eos } else { t };
            }
            for n in 2..=self.ngram {
                // the first product assigned, the rest XORed in, every product mod 2^64
                let mixed = ctx[1..n].iter().zip(&self.mult[1..n]).fold((ctx[0] as u64).wrapping_mul(self.mult[0]), |m, (c, k)| m ^ (*c as u64).wrapping_mul(*k));
                let base = (n - 2) * self.per_ngram;
                for h in base..base + self.per_ngram {
                    out.push((mixed % self.vocab[h] + self.offsets[h]) as u32);
                }
            }
            prev[0] = prev[1];
            prev[1] = tok as i32;
        }
        out
    }

    /// `rows` read and decoded: rows.len() x dim floats, in order
    pub fn gather(&self, rows: &[u32]) -> nextsycl_core::Result<Vec<f32>> {
        let mut out = vec![0f32; rows.len() * self.dim];
        // a decode window's few rows inline; a prompt chunk's thousands over up to 32 threads
        let threads = if rows.len() <= 128 { 1 } else { rows.len().div_ceil(64).clamp(1, 32) };
        if threads == 1 && prefetch() {
            let fd = self.file.as_raw_fd();
            for r in rows.iter().filter(|r| (**r as u64) < self.rows) {
                // SAFETY: an open descriptor; advice only (a failure leaves the plain read)
                unsafe { posix_fadvise(fd, (self.offset + *r as u64 * self.row_bytes as u64) as i64, self.row_bytes as i64, POSIX_FADV_WILLNEED) };
            }
        }
        let per = rows.len().div_ceil(threads);
        let err = std::sync::Mutex::new(None);
        let work = |rs: &[u32], os: &mut [f32], err: &std::sync::Mutex<Option<String>>| {
            let mut buf = vec![0u8; self.row_bytes];
            for (r, o) in rs.iter().zip(os.chunks_mut(self.dim)) {
                if *r as u64 >= self.rows {
                    *err.lock().unwrap() = Some(format!("PLE row {r} past the table's {}", self.rows));
                    return;
                }
                if let Err(e) = self.file.read_exact_at(&mut buf, self.offset + *r as u64 * self.row_bytes as u64) {
                    *err.lock().unwrap() = Some(format!("reading PLE row {r}: {e}"));
                    return;
                }
                // split halves: qs[j] holds values j and j + 16 of its block of 32
                for (b, blk) in buf.chunks(18).enumerate() {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for j in 0..16 {
                        o[b * 32 + j] = d * self.levels[(blk[2 + j] & 15) as usize];
                        o[b * 32 + j + 16] = d * self.levels[(blk[2 + j] >> 4) as usize];
                    }
                }
            }
        };
        if threads == 1 {
            work(rows, &mut out, &err);
        } else {
            std::thread::scope(|sc| {
                for (rs, os) in rows.chunks(per).zip(out.chunks_mut(per * self.dim)) {
                    let err = &err;
                    let work = &work;
                    sc.spawn(move || work(rs, os, err));
                }
            });
        }
        if let Some(e) = err.into_inner().unwrap() {
            return Err(nextsycl_core::Error(e));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{f16_to_f32, levels};
    use nextsycl_gguf::GType;

    #[test]
    fn halves() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
    }

    #[test]
    fn table_types_decode_through_their_levels() {
        // ggml: Q4_0 is d * (q - 8), IQ4_NL d * kvalues_iq4nl[q]
        let q4 = levels(GType::Q4_0).unwrap();
        assert_eq!((q4[0], q4[8], q4[15]), (-8.0, 0.0, 7.0));
        let nl = levels(GType::IQ4NL).unwrap();
        assert_eq!((nl[0], nl[8], nl[15]), (-127.0, 1.0, 113.0));
        assert!(levels(GType::Q8_0).is_none());
    }
}
