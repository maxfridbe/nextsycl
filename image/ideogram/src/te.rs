//! The text encoder: Qwen3-VL-8B's language model (the crate `nextsycl-qwen3vl`, which reads ComfyUI's int8 ConvRot file
//! `qwen3vl_8b_int8_convrot.safetensors` and its tokenizer) tapped at 13 depths. Ideogram conditions on the hidden states
//! after layers 0, 3, ... 33 and 35 of its 36 (ComfyUI: `IDEOGRAM4_TAP_LAYERS = [1, 4, ... 34, 36]` as layer inputs, the
//! last before the final norm), stacked per token as one row of 13 x 4096 = 53,248 features: feature = h * 13 + tap.
//!
//! ```text
//!   prompt -> "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n" (a prompt already starting with
//!             "<|im_start|>" is taken as the whole template) -> tokens, no padding, no start or end token
//!   36 layers, theta 5e6 (Qwen3-VL's, plain RoPE on text) -> the 13 taps, [L, 4096] each -> [L, 53248]
//! ```

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{Error, Gpu, Result};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_qwen3vl::chat::{WriteOptions, Written, Writer};
use nextsycl_qwen3vl::lora::Lora;
use nextsycl_qwen3vl::TextEncoder as Qwen;

/// The hidden states taken, in transformers' numbering (0: the embeddings, K: after layer K): the outputs of layers
/// 0, 3, ... 33 and 35 (ComfyUI's IDEOGRAM4_TAP_LAYERS)
pub const TAPS: [usize; 13] = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36];
/// the hidden size
pub const HIDDEN: usize = 4096;

pub struct TextEncoder {
    enc: Qwen,
    nsd: Nsd,
    pub gpu: Arc<Gpu>,
}

/// The prompt in Ideogram's template (ComfyUI `Ideogram4Tokenizer.tokenize_with_weights`): wrapped as one user turn with
/// the assistant's header after it, unless it already begins with a chat marker
pub fn template(prompt: &str) -> String {
    if prompt.starts_with("<|im_start|>") {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    }
}

/// Bytes the encoder takes on a card (its file less the embedding rows, which stay on the host)
pub fn plan_bytes(file: &Path) -> Result<u64> {
    let n = std::fs::metadata(file).map_err(|e| Error(format!("{}: {e}", file.display())))?.len();
    Ok(n.saturating_sub(151_936 * HIDDEN as u64 * 2))
}

/// The taps' rows interleaved: `taps` (13 buffers of [L, 4096]) into [L, 53248], feature h * 13 + tap
pub fn stack(taps: &[Vec<f32>], l: usize) -> Vec<f32> {
    let n = taps.len();
    let mut out = vec![0f32; l * HIDDEN * n];
    for (k, t) in taps.iter().enumerate() {
        for r in 0..l {
            let (src, dst) = (&t[r * HIDDEN..(r + 1) * HIDDEN], &mut out[r * HIDDEN * n..(r + 1) * HIDDEN * n]);
            for (h, v) in src.iter().enumerate() {
                dst[h * n + k] = *v;
            }
        }
    }
    out
}

impl TextEncoder {
    pub fn load(file: &Path, tokenizer: &Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<TextEncoder> {
        // the vision tower is not read: references reach the DiT as VAE latents (only the magic prompt's edit looks at pictures)
        let enc = Qwen::load_with(file, tokenizer, gpu, false, log)?;
        if enc.hidden != HIDDEN || enc.layers() != 36 {
            return Err(Error(format!("{}: {} layers of {} features: Ideogram's encoder is Qwen3-VL-8B's 36 of {HIDDEN}", file.display(), enc.layers(), enc.hidden)));
        }
        Ok(TextEncoder { enc, nsd: Nsd::new(gpu)?, gpu: gpu.clone() })
    }

    /// The prompt's tokens through the template
    pub fn ids(&self, prompt: &str) -> Vec<u32> {
        self.enc.tokenize(&template(prompt))
    }

    /// The taps for `ids`: float32 [L, 53248]
    pub fn encode_ids(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let bufs = self.enc.encode_taps(&self.nsd, ids, &[], &TAPS, false)?;
        let host = bufs.iter().map(|b| b.to_f32()).collect::<Result<Vec<_>>>()?;
        Ok(stack(&host, ids.len()))
    }

    /// `text` tokenized as it is (the magic prompt builds its own chat)
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.enc.tokenize(text)
    }

    /// The language model as a writer with the magic prompt's LoRA on its projections and its own bfloat16 head (the adapter
    /// folder's, `lm_head.safetensors` at `head`): both on this card until the writer is dropped
    pub fn writer(&self, adapter_dir: &Path, head: &Path, log: &mut dyn FnMut(String)) -> Result<Writer> {
        let lora = Lora::load(adapter_dir, self.enc.layers(), &self.gpu, log)?;
        Writer::new_with(&self.enc, Some(head), Some(lora))
    }

    /// `ids` read, then written to (`each` is given the text as it grows; false stops)
    pub fn write(&self, w: &Writer, ids: &[u32], o: &WriteOptions, each: &mut dyn FnMut(&str) -> bool) -> Result<Written> {
        w.write(&self.enc, &self.nsd, ids, &[], o, None, each)
    }

    /// Bytes the magic prompt takes on the card while it writes: the adapter's side paths, the head, the key / value caches of a
    /// writing of `rows` tokens and the prompt's work
    pub fn magic_bytes(&self, adapter_dir: &Path, head: &Path, rows: usize) -> u64 {
        Lora::plan_bytes(adapter_dir) + std::fs::metadata(head).map_or(0, |m| m.len()) + Writer::cache_bytes(&self.enc, rows) + (256 << 20)
    }

    /// The prompt's taps: float32 [L, 53248]
    pub fn encode(&self, prompt: &str) -> Result<Vec<f32>> {
        self.encode_ids(&self.ids(prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_is_one_user_turn() {
        assert_eq!(template("a cat"), "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n");
        // a prompt that already is a chat is left alone
        let chat = "<|im_start|>user\nhi<|im_end|>\n";
        assert_eq!(template(chat), chat);
    }

    #[test]
    fn taps_interleave_per_feature() {
        let a = vec![1f32; 2 * HIDDEN];
        let b = vec![2f32; 2 * HIDDEN];
        let s = stack(&[a, b], 2);
        assert_eq!(s.len(), 2 * HIDDEN * 2);
        // feature h * 2 + tap
        assert_eq!((s[0], s[1], s[2], s[3]), (1.0, 2.0, 1.0, 2.0));
        assert_eq!(s[HIDDEN * 2], 1.0);
    }

    #[test]
    fn thirteen_taps_end_at_the_last_layer() {
        assert_eq!(TAPS.len(), 13);
        assert_eq!(TAPS[0], 1);
        assert_eq!(*TAPS.last().unwrap(), 36);
        assert!(TAPS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(TAPS.len() * HIDDEN, crate::dit::CAP);
    }
}
