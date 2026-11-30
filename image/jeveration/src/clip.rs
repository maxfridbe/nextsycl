//! CLIP ViT-L/14-336's text tower (OpenAI's weights in open_clip's layout: `timm/vit_large_patch14_clip_336.openai`'s
//! open_clip_model.safetensors) - the text TA-TiTok's decoder reads: every one of the 77 positions after `ln_final`,
//! [77, 768]. And open_clip's tokenizer (SimpleTokenizer: OpenAI's byte-level BPE with `</w>` word ends, its vocabulary
//! made from the merges as open_clip makes it).
//!
//! ```text
//!   ids = [<start_of_text>] + BPE(lower(clean(text))) + [<end_of_text>], cut to 77 (the last then <end_of_text>), 0 after
//!   x = token_embedding[ids] + positional_embedding
//!   12 x: x += out_proj(attention(ln_1(x)), causal);  x += c_proj(quick_gelu(c_fc(ln_2(x))))
//!   ln_final(x)
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{Dt, Nsd};

use crate::ffi::{self, check};
use crate::weights::{Lin, Src, Up};

pub const CONTEXT: usize = 77;
const WIDTH: usize = 768;
const HEADS: usize = 12;
const EPS: f32 = 1e-5;
const SOT: u32 = 49406;
const EOT: u32 = 49407;

/// GPT-2's byte to printable character table (bytes_to_unicode)
fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xa1..=0xac).chain(0xae..=0xff).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = vec![' '; 256];
    for (b, c) in bs.iter().zip(&cs) {
        table[*b as usize] = char::from_u32(*c).expect("a char");
    }
    table
}

pub struct ClipTokenizer {
    bytes: Vec<char>,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
}

impl ClipTokenizer {
    /// From the merges file (its first line a header; the first 48,894 merges after it, as open_clip takes them)
    pub fn from_merges(text: &str) -> Result<ClipTokenizer> {
        let merges: Vec<(String, String)> = text.lines().skip(1).take(49152 - 256 - 2).filter_map(|l| {
            let mut it = l.split(' ');
            Some((it.next()?.to_string(), it.next()?.to_string()))
        }).collect();
        if merges.len() != 49152 - 256 - 2 {
            return Err(Error(format!("CLIP's merges: {} of 48894", merges.len())));
        }
        let bytes = byte_chars();
        // the vocabulary lists the table in bytes_to_unicode's insertion order: the printable bytes first, then the rest
        let printable = |b: u32| (b'!' as u32..=b'~' as u32).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let order: Vec<usize> = (0..256u32).filter(|b| printable(*b)).chain((0..256u32).filter(|b| !printable(*b))).map(|b| b as usize).collect();
        let mut list: Vec<String> = order.iter().map(|b| bytes[*b].to_string()).collect();
        list.extend(order.iter().map(|b| format!("{}</w>", bytes[*b])));
        list.extend(merges.iter().map(|(a, b)| format!("{a}{b}")));
        list.push("<start_of_text>".into());
        list.push("<end_of_text>".into());
        let vocab = list.into_iter().enumerate().map(|(i, s)| (s, i as u32)).collect();
        let ranks = merges.into_iter().enumerate().map(|(i, p)| (p, i)).collect();
        Ok(ClipTokenizer { bytes, vocab, ranks })
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        let mut parts = chars;
        if let Some(last) = parts.last_mut() {
            last.push_str("</w>");
        }
        loop {
            let best = (0..parts.len().saturating_sub(1)).filter_map(|i| self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())).map(|r| (*r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let pair = (parts[i].clone(), parts[i + 1].clone());
            // every occurrence of the pair merged, left to right
            let mut out = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == pair.0 && parts[i + 1] == pair.1 {
                    out.push(format!("{}{}", pair.0, pair.1));
                    i += 2;
                } else {
                    out.push(parts[i].clone());
                    i += 1;
                }
            }
            parts = out;
        }
        parts.iter().filter_map(|p| self.vocab.get(p).copied()).collect()
    }

    /// open_clip's pre-tokenizer on cleaned, lowercased text: 's 't 're 've 'm 'll 'd, runs of letters, single digits,
    /// runs of anything else but spaces
    fn words(text: &str) -> Vec<String> {
        let cs: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        let other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        while i < cs.len() {
            let c = cs[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if c == '\'' {
                let rest: String = cs[i + 1..cs.len().min(i + 3)].iter().collect();
                if let Some(s) = ["ll", "re", "ve"].iter().find(|s| rest.starts_with(**s)) {
                    out.push(format!("'{s}"));
                    i += 3;
                    continue;
                }
                if let Some(s) = ["s", "t", "m", "d"].iter().find(|s| rest.starts_with(**s)) {
                    out.push(format!("'{s}"));
                    i += 2;
                    continue;
                }
            }
            let j = if c.is_alphabetic() {
                (i..cs.len()).find(|&j| !cs[j].is_alphabetic()).unwrap_or(cs.len())
            } else if c.is_numeric() {
                i + 1
            } else {
                (i..cs.len()).find(|&j| !other(cs[j])).unwrap_or(cs.len())
            };
            out.push(cs[i..j].iter().collect());
            i = j;
        }
        out
    }

    /// The 77 ids of a text (open_clip's tokenize: whitespace collapsed, lowercased; zeros after the end)
    pub fn ids(&self, text: &str) -> Vec<u32> {
        let clean = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let mut ids = vec![SOT];
        for w in Self::words(&clean) {
            let mapped: String = w.bytes().map(|b| self.bytes[b as usize]).collect();
            ids.extend(self.bpe(&mapped));
        }
        ids.push(EOT);
        if ids.len() > CONTEXT {
            ids.truncate(CONTEXT);
            ids[CONTEXT - 1] = EOT;
        }
        ids.resize(CONTEXT, 0);
        ids
    }
}

struct Block {
    ln1w: DevBuf,
    ln1b: DevBuf,
    qkv: Lin,
    out: Lin,
    ln2w: DevBuf,
    ln2b: DevBuf,
    fc: Lin,
    proj: Lin,
}

pub struct TextTower {
    tok: ClipTokenizer,
    /// token_embedding [49408, 768], host (77 rows a text)
    embed: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    lnw: DevBuf,
    lnb: DevBuf,
    pub bytes: usize,
}

impl TextTower {
    pub fn load(st: &Src, merges: &str, gpu: &Arc<Gpu>) -> Result<TextTower> {
        let tok = ClipTokenizer::from_merges(merges)?;
        let mut up = Up { gpu, bytes: 0 };
        let embed = st.f32("token_embedding.weight")?;
        let pos = st.f32_n("positional_embedding", CONTEXT * WIDTH)?;
        let mut blocks = Vec::new();
        while st.has(&format!("transformer.resblocks.{}.ln_1.weight", blocks.len())) {
            let p = format!("transformer.resblocks.{}.", blocks.len());
            blocks.push(Block {
                ln1w: up.vec(st, &format!("{p}ln_1.weight"))?,
                ln1b: up.vec(st, &format!("{p}ln_1.bias"))?,
                qkv: up.lin_of(&st.f32(&format!("{p}attn.in_proj_weight"))?, Some(&st.f32(&format!("{p}attn.in_proj_bias"))?), 3 * WIDTH, WIDTH)?,
                out: up.lin(st, &format!("{p}attn.out_proj"))?,
                ln2w: up.vec(st, &format!("{p}ln_2.weight"))?,
                ln2b: up.vec(st, &format!("{p}ln_2.bias"))?,
                fc: up.lin(st, &format!("{p}mlp.c_fc"))?,
                proj: up.lin(st, &format!("{p}mlp.c_proj"))?,
            });
        }
        if blocks.len() != 12 || embed.len() != 49408 * WIDTH {
            return Err(Error(format!("CLIP's text tower: {} blocks, {} embedding values (ViT-L/14's: 12, 49408 x 768)", blocks.len(), embed.len())));
        }
        let lnw = up.vec(st, "ln_final.weight")?;
        let lnb = up.vec(st, "ln_final.bias")?;
        Ok(TextTower { tok, embed, pos, blocks, lnw, lnb, bytes: up.bytes })
    }

    pub fn ids(&self, text: &str) -> Vec<u32> {
        self.tok.ids(text)
    }

    /// The per-position output [77, 768] on the card
    pub fn encode(&self, nsd: &Nsd, text: &str) -> Result<DevBuf> {
        let gpu = &nsd.gpu;
        let k = ffi::api()?;
        let ids = self.ids(text);
        let mut x0 = vec![0f32; CONTEXT * WIDTH];
        for (r, id) in ids.iter().enumerate() {
            let e = &self.embed[*id as usize * WIDTH..(*id as usize + 1) * WIDTH];
            for c in 0..WIDTH {
                x0[r * WIDTH + c] = e[c] + self.pos[r * WIDTH + c];
            }
        }
        let n = CONTEXT;
        let x = DevBuf::from_f32(gpu, &x0)?;
        let h = DevBuf::f32(gpu, n * WIDTH)?;
        let qkv = DevBuf::f32(gpu, n * 3 * WIDTH)?;
        let att = DevBuf::f32(gpu, n * WIDTH)?;
        let tmp = DevBuf::f32(gpu, n * WIDTH)?;
        let mid = DevBuf::f32(gpu, n * 4 * WIDTH)?;
        let d = WIDTH / HEADS;
        let p = |b: &DevBuf| b.ptr() as *const std::ffi::c_void;
        for b in &self.blocks {
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln1w), p(&b.ln1b), EPS, h.ptr(), Dt::F32)?;
            b.qkv.run(nsd, p(&h), n, &qkv)?;
            let q = qkv.fp();
            nsd.attention_causal(q.cast(), q.wrapping_add(WIDTH).cast(), q.wrapping_add(2 * WIDTH).cast(), Dt::F32, n, HEADS, HEADS, d, 3 * WIDTH, 3 * WIDTH,
                                 att.ptr())?;
            b.out.run(nsd, p(&att), n, &tmp)?;
            // SAFETY: both [n, WIDTH].
            check(unsafe { (k.add)(gpu.raw(), x.fp(), tmp.fp(), (n * WIDTH) as i64) }, "clip residual")?;
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln2w), p(&b.ln2b), EPS, h.ptr(), Dt::F32)?;
            b.fc.run(nsd, p(&h), n, &mid)?;
            // SAFETY: mid [n, 4 WIDTH].
            check(unsafe { (k.quick_gelu)(gpu.raw(), mid.fp(), (n * 4 * WIDTH) as i64) }, "quick gelu")?;
            b.proj.run(nsd, p(&mid), n, &tmp)?;
            // SAFETY: both [n, WIDTH].
            check(unsafe { (k.add)(gpu.raw(), x.fp(), tmp.fp(), (n * WIDTH) as i64) }, "clip residual")?;
        }
        let out = DevBuf::f32(gpu, n * WIDTH)?;
        nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&self.lnw), p(&self.lnb), EPS, out.ptr(), Dt::F32)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn words_split_as_open_clips_pattern() {
        let w = super::ClipTokenizer::words("a lone pine tree's 12 rocks!! it'll");
        assert_eq!(w, vec!["a", "lone", "pine", "tree", "'s", "1", "2", "rocks", "!!", "it", "'ll"]);
    }
}
