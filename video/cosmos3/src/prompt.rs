//! The prompt as Cosmos3OmniPipeline.tokenize_prompt makes it, and the joint sequence's mRoPE positions
//! (get_3d_mrope_ids_text_tokens / get_3d_mrope_ids_vae_tokens with fps modulation, as the shipped config enables).
//!
//! ```text
//!   text = prompt + ". The video is {s:.1f} seconds long and is of {fps:.0f} FPS. This video is of {H}x{W} resolution."
//!          (the negative: "The video is not ... This video is not of ...")
//!   ids  = chat template (system: the video system prompt; user: text; the generation prompt) + <|im_end|> <|vision_start|>
//!   positions: text 0 .. L on all three axes; vision (t, h, w) with t = frame x 24 / fps + L + 15000; sound (t, 0, 0)
//!              with t = k x 24 / 25 + L + 15000 (both from the same offset: temporal siblings)
//! ```

use nextsycl_tok::Tokenizer;

pub const SYSTEM_VIDEO: &str = "You are a helpful assistant who will generate videos from a give prompt.";
pub const SYSTEM_IMAGE: &str = "You are a helpful assistant who will generate images from a give prompt.";
/// unified_3d_mrope_temporal_modality_margin
pub const MARGIN: f32 = 15000.0;
/// base_fps (the vision tokens' time is in 24 fps frames over the VAE's 4x)
pub const BASE_FPS: f32 = 24.0;
/// sound_latent_fps
pub const SOUND_FPS: f32 = 25.0;

fn append(base: &str, add: &str) -> String {
    let b = base.trim_end_matches('.');
    if b.is_empty() {
        add.to_string()
    } else {
        format!("{b}. {add}")
    }
}

/// The text the model reads: the prompt with the duration and resolution templates (inverse ones for the negative)
pub fn templated(prompt: &str, negative: bool, frames: usize, fps: f32, height: usize, width: usize) -> String {
    let not = if negative { "not " } else { "" };
    let mut t = prompt.to_string();
    if frames > 1 {
        t = append(&t, &format!("The video is {not}{:.1} seconds long and is {not}of {:.0} FPS.", frames as f64 / fps as f64, fps as f64));
        t = append(&t, &format!("This video is {not}of {height}x{width} resolution."));
    } else {
        t = append(&t, &format!("This image is {not}of {height}x{width} resolution."));
    }
    t
}

/// The token ids of one prompt (cond or uncond)
pub fn ids(tok: &Tokenizer, text: &str, image: bool) -> Result<Vec<u32>, String> {
    let sys = if image { SYSTEM_IMAGE } else { SYSTEM_VIDEO };
    let chat = format!("<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n");
    let mut v = tok.encode(&chat);
    let end = tok.id("<|im_end|>").ok_or("the tokenizer has no <|im_end|>")?;
    let vs = tok.id("<|vision_start|>").ok_or("the tokenizer has no <|vision_start|>")?;
    v.push(end);
    v.push(vs);
    Ok(v)
}

/// One sequence's positions: [3][L] float32 (t, h, w) - the text's L rows, then the vision tokens (frame, row, column
/// of the patch grid), then the sound's
pub fn positions(text: usize, grid: (usize, usize, usize), fps: f32, sound: usize) -> [Vec<f32>; 3] {
    let (t, h, w) = grid;
    let n = text + t * h * w + sound;
    let mut p = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    for i in 0..text {
        for a in &mut p {
            a.push(i as f32);
        }
    }
    let off = (text as f32 + MARGIN) as i64; // next_temporal_offset + margin (an integer)
    // fps modulation (grid_t > 1): t' = f / (fps / 4) * (24 / 4) + offset, in float32 as torch computes it
    let tps = fps / 4.0;
    let base = BASE_FPS / 4.0;
    for f in 0..t {
        let tt = if t > 1 { (f as f32) / tps * base + off as f32 } else { (f as i64 + off) as f32 };
        for y in 0..h {
            for x in 0..w {
                p[0].push(tt);
                p[1].push(y as f32);
                p[2].push(x as f32);
            }
        }
    }
    let (stps, sbase) = (SOUND_FPS, BASE_FPS);
    for k in 0..sound {
        let tt = if sound > 1 { (k as f32) / stps * sbase + off as f32 } else { (k as i64 + off) as f32 };
        p[0].push(tt);
        p[1].push(0.0);
        p[2].push(0.0);
    }
    p
}

/// The rotary table of positions: [L, 64, 2] (cos, sin) float32, each rounded to bfloat16 as the model's
/// (Cosmos3VLTextRotaryEmbedding: interleaved mRoPE over sections 24 / 20 / 20 - pair i takes h when i % 3 == 1 and
/// i < 60, w when i % 3 == 2 and i < 60, else t; theta 5,000,000)
#[allow(clippy::needless_range_loop)]
pub fn rope(pos: &[Vec<f32>; 3], from: usize, to: usize) -> Vec<f32> {
    let inv: Vec<f32> = (0..64).map(|i| (1.0f64 / 5_000_000f64.powf((2 * i) as f64 / 128.0)) as f32).collect();
    let mut cs = Vec::with_capacity((to - from) * 128);
    for r in from..to {
        for (i, f) in inv.iter().enumerate() {
            let axis = if i < 60 && i % 3 == 1 { 1 } else if i < 60 && i % 3 == 2 { 2 } else { 0 };
            let a = pos[axis][r] * f; // float32, as the f32 matmul of one term
            cs.push(bf16((a as f64).cos() as f32));
            cs.push(bf16((a as f64).sin() as f32));
        }
    }
    cs
}

/// A JSON file's text as Python's `json.dumps(json.load(f))` writes it: ", " and ": " between items, no other
/// whitespace, strings as they are (the file's escapes kept: json.dumps writes the same \uXXXX for non-ASCII) - how
/// NVIDIA's examples pass assets/negative_prompt.json as the negative prompt
pub fn py_compact(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_str = false;
    let mut esc = false;
    for ch in raw.chars() {
        if in_str {
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                out.push(ch);
            }
            ',' => out.push_str(", "),
            ':' => out.push_str(": "),
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

/// float32 rounded to bfloat16 (nearest even), kept as float32
pub fn bf16(v: f32) -> f32 {
    let mut u = v.to_bits();
    if u & 0x7f80_0000 != 0x7f80_0000 {
        u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    }
    f32::from_bits(u & 0xffff_0000)
}

/// The sound latent's length for a clip: ceil(int(frames / fps x 48000) / 1920)
pub fn sound_len(frames: usize, fps: f32) -> usize {
    let samples = (frames as f64 / fps as f64 * 48000.0) as usize;
    samples.div_ceil(1920)
}

#[cfg(test)]
mod tests {
    #[test]
    fn templates_as_the_pipeline() {
        assert_eq!(super::templated("A fox.", false, 121, 24.0, 480, 832),
                   "A fox. The video is 5.0 seconds long and is of 24 FPS. This video is of 480x832 resolution.");
        assert_eq!(super::templated("", true, 121, 24.0, 480, 832),
                   "The video is not 5.0 seconds long and is not of 24 FPS. This video is not of 480x832 resolution.");
    }

    #[test]
    fn json_as_python_dumps_it() {
        assert_eq!(super::py_compact("{\n  \"a\": [1,\n 2],\n  \"b\" : \"x, y: \\\" \\u2014\"\n}"), "{\"a\": [1, 2], \"b\": \"x, y: \\\" \\u2014\"}");
    }

    /// NVIDIA's negative prompt file against Python's json.dumps of it (C3_NEG=the file, C3_NEG_PY=json.dumps' text)
    #[test]
    #[ignore]
    fn the_negative_prompt_as_python_dumps_it() {
        let raw = std::fs::read_to_string(std::env::var("C3_NEG").expect("C3_NEG")).expect("file");
        let py = std::fs::read_to_string(std::env::var("C3_NEG_PY").expect("C3_NEG_PY")).expect("file");
        assert_eq!(super::py_compact(&raw), py);
    }

    #[test]
    fn positions_put_vision_and_sound_after_the_margin() {
        let p = super::positions(3, (2, 1, 2), 24.0, 2);
        assert_eq!(p[0], vec![0.0, 1.0, 2.0, 15003.0, 15003.0, 15004.0, 15004.0, 15003.0, 15003.96]);
        assert_eq!(p[2], vec![0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(super::sound_len(121, 24.0), 127);
    }
}
