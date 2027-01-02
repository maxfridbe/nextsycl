//! The text encoder: Qwen3-VL-4B from Bria's int8 file (crates/qwen3vl, its vision tower in the same file), reading one
//! fixed instruction around the picture - so its output changes with every picture and nothing of it is kept. What
//! leaves it: six bundles of three layers' states side by side, each state scaled to unit RMS a token. The last bundle
//! reads the state after layer 35; layer 36 never runs.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_diffusion::Picture;
use nextsycl_qwen3vl::vision::{patches, MERGE, PATCH};
use nextsycl_qwen3vl::{Attend, Rows, TextEncoder};

use crate::dit::TEXT;
use crate::ffi::{self, check};

pub const HIDDEN: usize = TEXT / 3;
/// the vision tokens' placeholder (their rows come from the tower)
const IMAGE_PAD: &str = "<|image_pad|>";

/// The layers each bundle is made of: the perceiver's, then the injection blocks' (TEXT_ENCODER_OUT_LAYERS)
pub const BUNDLES: [[usize; 3]; 6] = [[9, 20, 31], [5, 16, 27], [7, 18, 29], [9, 20, 31], [11, 22, 33], [13, 24, 35]];

/// What the model was trained to be told (RMBG-3.0's card), inside Fibo 2.0's edit prompt and Qwen's template; the
/// vision block stands between the two halves
pub const BEFORE: &str = "<|im_start|>user\n{\"image\":\"<|vision_start|>";
pub const AFTER: &str = "<|vision_end|>\",\"edit_instruction\":\"Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. \
Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.\"}<|im_end|>\n<|im_start|>assistant\n";

pub struct Encoder {
    gpu: Arc<Gpu>,
    enc: TextEncoder,
    before: Vec<u32>,
    after: Vec<u32>,
    pad: u32,
}

/// The layers the bundles read, each once, in order
pub fn taps() -> Vec<usize> {
    BUNDLES.iter().flatten().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect()
}

impl Encoder {
    /// `tok`: Qwen's `tokenizer.json`
    pub fn load(file: &Path, tok: &Path, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Encoder> {
        let enc = TextEncoder::load(file, tok, &nsd.gpu, log)?;
        let last = taps().last().copied().unwrap_or(0);
        if enc.hidden != HIDDEN || enc.layers() < last || enc.vision.is_none() {
            return Err(Error(format!("{}: {} layers of {}{}; RMBG-3.0 reads Qwen3-VL-4B (36 of {HIDDEN}, with its vision tower)", file.display(), enc.layers(), enc.hidden,
                                     if enc.vision.is_some() { "" } else { ", no vision tower" })));
        }
        let pad = enc.tok.id(IMAGE_PAD).ok_or_else(|| Error(format!("{}: no {IMAGE_PAD} token", tok.display())))?;
        let (before, after) = (enc.tokenize(BEFORE), enc.tokenize(AFTER));
        Ok(Encoder { gpu: nsd.gpu.clone(), enc, before, after, pad })
    }

    /// The ids for a picture of `n` vision tokens
    pub fn ids(&self, n: usize) -> Vec<u32> {
        [self.before.as_slice(), &vec![self.pad; n], self.after.as_slice()].concat()
    }

    /// The six bundles, half [tokens, 7680] on the card, for a picture (sides multiples of 32), the tokens, and the
    /// seconds the vision tower took of it
    pub fn encode(&self, nsd: &Nsd, seen: &Picture) -> Result<(Vec<DevBuf>, usize, f64)> {
        let t0 = Instant::now();
        let (h, w) = (seen.height as usize, seen.width as usize);
        let rgb: Vec<f32> = seen.data.iter().map(|v| *v as f32).collect();
        let (px, grid) = patches(&rgb, h, w)?;
        let tower = self.enc.vision.as_ref().ok_or_else(|| Error("the text encoder has no vision tower".into()))?;
        let s = tower.see_patches(nsd, &px, grid)?;
        if s.n * MERGE * MERGE * PATCH * PATCH != h * w || s.deep.len() != 3 {
            return Err(Error(format!("the vision tower gave {} tokens and {} deepstack levels for {w}x{h}", s.n, s.deep.len())));
        }
        nsd.wait()?;
        let tower_s = t0.elapsed().as_secs_f64();
        let ids = self.ids(s.n);
        let n = ids.len();
        let taps = taps();
        // the silo's causal attention, where it is built (heads of 128: Qwen3-VL's)
        let silo = ffi::silo()?;
        let own = |r: &Rows| {
            let sl = silo.ok_or_else(|| Error("no silo".into()))?;
            // SAFETY: the encoder's buffers hold the rows and heads it names, float32.
            check(unsafe { (sl.causal)(self.gpu.raw(), r.q.cast(), r.k.cast(), r.v.cast(), r.n as i64, r.hq as i64, r.hkv as i64, r.stride as i64, r.out.cast()) },
                  "the text encoder's attention")
        };
        let attend: Attend = if silo.is_some() { Some(&own) } else { None };
        let states = self.enc.encode_taps_with(nsd, &ids, &[&s], &taps, false, attend)?;
        let k = ffi::api()?;
        let nul = std::ptr::null();
        let out = BUNDLES.iter().map(|b| {
            let out = DevBuf::new(&self.gpu, n * TEXT * 2)?;
            for (i, l) in b.iter().enumerate() {
                let st = taps.iter().position(|t| t == l).and_then(|i| states.get(i)).ok_or_else(|| Error(format!("no state after layer {l}")))?;
                // SAFETY: the state holds n x HIDDEN floats, out n rows of three times as many halves.
                check(unsafe { (k.norm)(self.gpu.raw(), st.fp(), n as i64, HIDDEN as i64, nul, 1e-6, nul, nul, 0, 0, out.ptr().cast::<u16>().wrapping_add(i * HIDDEN).cast(),
                                        TEXT as i64) }, "a text bundle")?;
            }
            Ok(out)
        }).collect::<Result<Vec<_>>>()?;
        nsd.wait()?;
        Ok((out, n, tower_s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bundle_s_layers_are_tapped_once_and_the_last_layer_is_not_run() {
        let t = taps();
        assert_eq!(t, [5, 7, 9, 11, 13, 16, 18, 20, 22, 24, 27, 29, 31, 33, 35]);
        assert!(BUNDLES.iter().flatten().all(|l| t.contains(l)));
        assert_eq!(BUNDLES.len(), 1 + crate::dit::INJECT.len());
    }
}
