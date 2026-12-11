//! The automatic caption (diffusers' QwenImageLayeredPipeline.get_image_caption): when a request gives no caption, the
//! pipeline's own text encoder - the whole Qwen2.5-VL 7B, its vision tower included - looks at the working-size picture and
//! writes one, and the layers are made under it.
//!
//! ```text
//!   the caption prompt (English or Chinese, the pipeline's strings as its source spells them: real line breaks inside)
//!     with <|image_pad|> expanded to the picture's image tokens (vlprep.rs: units of 28 x 28 pixels)
//!   positions Qwen2-VL's (the image's tokens at (s, s + row, s + column), the text after from s + the larger side)
//!   greedy (generate's defaults: the text encoder has no generation_config.json) until <|im_end|>, at most 512 tokens
//!   decoded without the special tokens, stripped
//! ```
//!
//! The language model does not fit beside the transformer (14.1 GB + 2.7 GB of vision tower against 21 GB + the VAE on a
//! 32 GB card), so the engine takes the transformer off the card for a caption and loads it back after (lib.rs: `caption`).
//! A caption is cached (rule 1, every language model caches prompts): the same picture at the same bucket in the same
//! language is answered from `Captions` without the swap.

use std::collections::hash_map::DefaultHasher;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu, Result};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_image::Picture;

use crate::te::{TextEncoder, HIDDEN};
use crate::{vldec, vlprep, vlvision};

pub const PROMPT_EN: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n# Image Annotator\nYou are a professional\nimage annotator. Please write an image caption based on the input image:\n1. Write the caption using natural,\ndescriptive language without structured formats or rich text.\n2. Enrich caption details by including: \n - Object\nattributes, such as quantity, color, shape, size, material, state, position, actions, and so on\n - Vision Relations\nbetween objects, such as spatial relations, functional relations, possessive relations, attachment relations, action\nrelations, comparative relations, causal relations, and so on\n - Environmental details, such as weather, lighting,\ncolors, textures, atmosphere, and so on\n - Identify the text clearly visible in the image, without translation or\nexplanation, and highlight it in the caption with quotation marks\n3. Maintain authenticity and accuracy:\n - Avoid\ngeneralizations\n - Describe all visible information in the image, while do not add information not explicitly shown in\nthe image\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n";
pub const PROMPT_CN: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n# 图像标注器\n你是一个专业的图像标注器。请基于输入图像，撰写图注:\n1.\n使用自然、描述性的语言撰写图注，不要使用结构化形式或富文本形式。\n2. 通过加入以下内容，丰富图注细节：\n - 对象的属性：如数量、颜色、形状、大小、位置、材质、状态、动作等\n -\n对象间的视觉关系：如空间关系、功能关系、动作关系、从属关系、比较关系、因果关系等\n - 环境细节：例如天气、光照、颜色、纹理、气氛等\n - 文字内容：识别图像中清晰可见的文字，不做翻译和解释，用引号在图注中强调\n3.\n保持真实性与准确性：\n - 不要使用笼统的描述\n -\n描述图像中所有可见的信息，但不要加入没有在图像中出现的内容\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n";
pub const IMAGE_PAD: u32 = 151655;
/// <|im_end|>: the text encoder's eos_token_id
pub const IM_END: u32 = 151645;
/// the special tokens decoding skips (skip_special_tokens: <|endoftext|> .. <|video_pad|>)
pub const SPECIAL: std::ops::RangeInclusive<u32> = 151643..=151656;
/// get_image_caption's max_new_tokens
pub const MAX_NEW: usize = 512;
/// captions kept
pub const KEPT: usize = 16;

/// The caption prompt of a language
pub fn prompt(en: bool) -> &'static str {
    if en { PROMPT_EN } else { PROMPT_CN }
}

/// get_rope_index for one image (an `h` x `w` grid of units)
pub fn positions(ids: &[u32], h: usize, w: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(ids.len());
    let mut next = 0u32;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] == IMAGE_PAD {
            let s = next;
            for r in 0..h as u32 {
                for c in 0..w as u32 {
                    out.push([s, s + r, s + c]);
                }
            }
            i += h * w;
            next = s + h.max(w) as u32;
        } else {
            out.push([next; 3]);
            next += 1;
            i += 1;
        }
    }
    out
}

/// The written ids as the caption: the special tokens dropped, decoded, stripped
pub fn text_of(te: &TextEncoder, ids: &[u32]) -> String {
    let kept: Vec<u32> = ids.iter().copied().filter(|t| !SPECIAL.contains(t)).collect();
    String::from_utf8_lossy(&te.tok.decode_bytes(&kept)).trim().to_string()
}

/// The key of a caption: the picture's bytes and shape, the bucket, the language
pub fn key(pic: &Picture, resolution: u32, en: bool) -> u64 {
    let mut h = DefaultHasher::new();
    (pic.width, pic.height, pic.channels, resolution, en).hash(&mut h);
    pic.data.hash(&mut h);
    h.finish()
}

/// The last captions written (least recently used out first)
#[derive(Default)]
pub struct Captions {
    kept: VecDeque<(u64, String)>,
}

impl Captions {
    pub fn get(&mut self, k: u64) -> Option<String> {
        let i = self.kept.iter().position(|(a, _)| *a == k)?;
        let e = self.kept.remove(i)?;
        let t = e.1.clone();
        self.kept.push_back(e);
        Some(t)
    }

    pub fn put(&mut self, k: u64, text: String) {
        self.kept.retain(|(a, _)| *a != k);
        self.kept.push_back((k, text));
        while self.kept.len() > KEPT {
            self.kept.pop_front();
        }
    }

    pub fn len(&self) -> usize {
        self.kept.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }
}

/// What a caption cost, in seconds (the swap's parts are lib.rs's)
#[derive(Clone, Debug, Default)]
pub struct Cost {
    pub load_s: f64,
    pub vision_s: f64,
    pub prompt_s: f64,
    pub prompt_tokens: usize,
    pub tokens: usize,
    pub write_s: f64,
}

/// A caption written: its text, the ids, what it cost
pub struct Written {
    pub text: String,
    pub ids: Vec<u32>,
    pub cost: Cost,
}

/// The whole Qwen2.5-VL on the card: the vision tower and the language model
pub struct Captioner {
    pub vision: vlvision::Vision,
    pub dec: vldec::Decoder,
    load_s: f64,
}

/// The card bytes the captioner's weights take: the language model as stored (bf16, its head included) and the vision
/// tower as float32
pub fn weight_bytes(te: &TextEncoder) -> u64 {
    (te.elements("model.layers.") + te.elements("lm_head.")) * 2 + te.elements("visual.") * 4
}

impl Captioner {
    pub fn load(te: &TextEncoder, gpu: &Arc<Gpu>) -> Result<Captioner> {
        let t0 = Instant::now();
        let vision = vlvision::Vision::load(te, gpu)?;
        let dec = vldec::Decoder::load(te, gpu)?;
        Ok(Captioner { vision, dec, load_s: t0.elapsed().as_secs_f64() })
    }

    /// The prompt's ids for a picture of `n` image tokens
    pub fn prompt_ids(te: &TextEncoder, en: bool, n: usize) -> Vec<u32> {
        let (pre, post) = prompt(en).split_once("<|image_pad|>").expect("the caption prompt has its image");
        let mut ids = te.tokenize(pre);
        ids.extend(std::iter::repeat_n(IMAGE_PAD, n));
        ids.extend(te.tokenize(post));
        ids
    }

    /// The card bytes a caption of a picture of `patches` patches holds beside the weights
    pub fn pass_bytes(patches: usize, prompt: usize) -> u64 {
        vlvision::Vision::pass_bytes(patches).max(vldec::Decoder::pass_bytes(prompt, prompt + MAX_NEW + 1))
    }

    /// Writes the caption of `pic` (the working-size picture, RGBA or RGB): greedy, at most `max_new` tokens.
    /// `vision` sees the image tokens [units][3584] (row order), `on_logits` each step's logits (step 0: the prompt's).
    /// `exact`: the prompt read a row at a time with float32 activations (the written tokens' pass; ~60 ms a row) instead of
    /// the bf16 products over all rows - for the parity check against a float32 reference
    #[allow(clippy::too_many_arguments)]
    pub fn write(&self, nsd: &Nsd, te: &TextEncoder, pic: &Picture, en: bool, max_new: usize, exact: bool, vision: &mut dyn FnMut(&DevBuf) -> Result<()>,
                 on_logits: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<Written> {
        let gpu = &nsd.gpu;
        let t0 = Instant::now();
        let seen = vlprep::see(pic);
        let (uh, uw) = (seen.gh / 2, seen.gw / 2);
        let img = self.vision.see(nsd, &seen, &mut |name, b| if name == "image_tokens" { vision(b) } else { Ok(()) })?;
        let vision_s = t0.elapsed().as_secs_f64();
        let ids = Self::prompt_ids(te, en, uh * uw);
        let pos = positions(&ids, uh, uw);
        // the prompt's rows: the text's embeddings (from the file), the image's tokens over its pads
        let text: Vec<u32> = ids.iter().map(|&t| if t == IMAGE_PAD { 0 } else { t }).collect();
        let mut rows = te.embed(&text)?;
        let at = ids.iter().position(|&t| t == IMAGE_PAD).unwrap_or(0);
        let t1 = Instant::now();
        let mut cache = self.dec.cache(ids.len() + max_new + 1)?;
        let mut logits = if exact {
            let it = img.to_f32()?;
            drop(img);
            rows[at * HIDDEN..(at + uh * uw) * HIDDEN].copy_from_slice(&it);
            let mut l = Vec::new();
            for (r, p) in rows.chunks_exact(HIDDEN).zip(&pos) {
                l = self.dec.step(nsd, &mut cache, r, *p)?;
            }
            l
        } else {
            let x = DevBuf::from_f32(gpu, &rows)?;
            x.copy_within(at * HIDDEN * 4, &img, 0, uh * uw * HIDDEN * 4)?;
            nsd.wait()?;
            drop(img);
            self.dec.prompt(nsd, &mut cache, &x, &pos, &mut |_, _| Ok(()))?
        };
        drop(rows);
        let prompt_s = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut next_pos = pos.last().map_or(0, |p| p[0].max(p[1]).max(p[2]) + 1);
        let mut out: Vec<u32> = Vec::new();
        while out.len() < max_new {
            on_logits(out.len(), &logits)?;
            let next = argmax(&logits);
            out.push(next);
            if next == IM_END || out.len() == max_new {
                break;
            }
            logits = self.dec.step(nsd, &mut cache, &te.embed(&[next])?, [next_pos; 3])?;
            next_pos += 1;
        }
        let write_s = t2.elapsed().as_secs_f64();
        let tokens = out.len();
        Ok(Written { text: text_of(te, &out), ids: out, cost: Cost { load_s: self.load_s, vision_s, prompt_s, prompt_tokens: ids.len(), tokens, write_s } })
    }
}

/// The largest logit's token (the first of equals, as torch's argmax)
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pipelines_prompts_as_its_source_spells_them() {
        // one image each, the source's own line breaks inside a sentence, the chat turns around it
        for en in [true, false] {
            let p = prompt(en);
            assert_eq!(p.matches("<|image_pad|>").count(), 1);
            assert!(p.starts_with("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n# "));
            assert!(p.ends_with("<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"));
        }
        assert!(PROMPT_EN.contains("You are a professional\nimage annotator."));
        assert!(PROMPT_EN.contains("including: \n - Object\nattributes"));
        assert_eq!((PROMPT_EN.chars().count(), PROMPT_CN.chars().count()), (1119, 446));
    }

    #[test]
    fn positions_as_qwen2_vl() {
        let ids = [1, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 2];
        // a grid of 2 rows x 3 columns at 1: the text after it starts at 1 + 3
        let p = positions(&ids, 2, 3);
        assert_eq!(p[0], [0, 0, 0]);
        assert_eq!(p[1], [1, 1, 1]);
        assert_eq!(p[6], [1, 2, 3]);
        assert_eq!(p[7], [4, 4, 4]);
    }

    #[test]
    fn a_caption_seen_before_is_not_written_again() {
        // rule 1: the same picture, bucket and language is answered from the cache; another bucket, language or picture is not
        let a = Picture { width: 2, height: 1, channels: 4, data: vec![1, 2, 3, 255, 4, 5, 6, 255] };
        let mut b = a.clone();
        b.data[0] = 9;
        let mut c = Captions::default();
        assert_eq!(c.get(key(&a, 640, true)), None);
        c.put(key(&a, 640, true), "a red dot".into());
        assert_eq!(c.get(key(&a, 640, true)).as_deref(), Some("a red dot"));
        assert_eq!(c.get(key(&a, 1024, true)), None);
        assert_eq!(c.get(key(&a, 640, false)), None);
        assert_eq!(c.get(key(&b, 640, true)), None);
        // the least recently used goes first
        for i in 0..KEPT as u64 {
            c.put(1000 + i, format!("{i}"));
            if i == 3 {
                assert!(c.get(key(&a, 640, true)).is_some());
            }
        }
        assert_eq!(c.len(), KEPT);
        assert!(c.get(key(&a, 640, true)).is_some(), "used recently, kept");
        assert_eq!(c.get(1000), None, "the oldest unused went");
    }

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[0.0, 2.0, 2.0, 1.0]), 1);
    }
}
