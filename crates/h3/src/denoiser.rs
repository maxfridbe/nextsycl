//! Everything around the block stack, and the sampler: from the text conditioning and a starting noise to the
//! finished latents (what the video and audio decoders then turn into pixels and sound).
//!
//! One call of the network (`Denoiser::net`), on video latents [24, T, H, W] and audio latents [32, 2, T_audio]:
//!
//! ```text
//!   video rows = 2x2 patches of the video latent          [T * H/2 * W/2, 96]   (host)
//!   audio rows = one row per stereo channel and frame     [2 * T_audio, 32]     (host)
//!   x = [ text | audio rows . W_audio | video rows . W_video ]                  one sequence, bfloat16
//!   x = 50 blocks (dit.rs)
//!   out = linear(norm(x) * (1 + scale[t]) + shift[t])  on the audio rows and on the video rows, float32
//! ```
//!
//! The text comes from the text encoder (5120 features a token) through a projection and a two-block "refiner" -
//! the same kind of block without the timestep tables or the position rotation - once per clip (`TextRefiner`).
//!
//! The sampler (`sample`) is Euler over a fixed list of noise levels (sigmas, 1 down to 0): the network predicts a
//! velocity, `denoised = x - velocity * sigma`, and each step moves x to the next noise level along it. The audio
//! stream runs on a schedule of its own (less noisy than the video at the same step); the sampler carries it
//! rescaled so one sigma serves both, and the wrapper below converts on the way in and out - this follows the
//! reference pipeline (ComfyUI's MiniMax H3 model) exactly, because the network was trained on it.

use std::sync::Arc;

use crate::device::{Device, Tensor};
use crate::dit::{host, small, Blocks, Config, Scratch, Step};
use crate::dtype::{f32_to_bf16, DType};
use crate::layout::{time_shift_sigma, Kind, Layout, Timesteps};
use crate::ops::{self, Linear, Mod, Rows};
use crate::safetensors::Checkpoint;
use crate::{load, Ctx, Error, Result};

/// Video latent features per 2x2 patch row, and audio latent features per row.
const PATCH: usize = 2;

/// The final layer runs over the streams' rows this many at a time, so its float32 intermediates stay small.
const FINAL_CHUNK: usize = 4096;

/// A weight as float32, on the device: the int8 checkpoint stores these in float32; a GGUF one in half, or as a
/// k-quant (expanded on the device).
fn f32_weight(dev: &Arc<Device>, ck: &Checkpoint, name: &str) -> Result<Tensor> {
    let e = ck.get(name)?;
    let bytes = ck.read(name)?;
    match e.kquant {
        Some(kind) => ops::expand(&Tensor::from_bytes(dev, DType::U8, &[e.bytes], &bytes)?, kind, &e.shape, DType::F32),
        None => Tensor::from_bytes(dev, DType::F32, &e.shape, &f32_bytes(&crate::dtype::bytes_to_f32(&bytes, e.dtype)?)),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f32_to_bf16(*f).to_le_bytes()).collect()
}

/// The small parts around the blocks: the patch projections in, the final layer out, the timestep curve and the
/// rotation frequencies. A few MiB; loaded with the blocks and kept.
pub struct Outer {
    video_patch: Linear,
    audio_patch: Linear,
    final_norm: Tensor,
    /// [2 * hidden, t_dim] and its bias: shift, then scale
    final_w: Vec<f32>,
    final_b: Vec<f32>,
    video_out: Linear,
    audio_out: Linear,
    /// [grid, t_dim]: the timestep embedding curve
    pub t_table: Vec<f32>,
    pub inv_freq: Vec<f32>,
    pub video_c: usize,
    pub audio_c: usize,
    pub final_eps: f32,
}

impl Outer {
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint) -> Result<Outer> {
        let linear = |name: &str| -> Result<Linear> {
            Ok(Linear { weight: f32_weight(dev, ck, &format!("{name}.weight"))?, bias: Some(small(dev, ck, &format!("{name}.bias"))?) })
        };
        let video_patch = linear("video_patch_proj")?;
        let audio_patch = linear("audio_patch_proj")?;
        if video_patch.weight.dtype != DType::F32 || audio_patch.weight.dtype != DType::F32 {
            return Err(Error("the patch projections are expected in float32".into()));
        }
        let video_c = video_patch.inputs() / (PATCH * PATCH);
        Ok(Outer {
            video_c,
            audio_c: audio_patch.inputs(),
            video_patch,
            audio_patch,
            final_norm: small(dev, ck, "final_layer.norm.weight")?,
            final_w: host(ck, "final_layer.adaln_proj.linear.weight")?,
            final_b: host(ck, "final_layer.adaln_proj.linear.bias")?,
            video_out: linear("final_layer.video_out")?,
            audio_out: linear("final_layer.audio_out")?,
            t_table: host(ck, "adaln_t_table").ctx("only the timestep-curve form of the checkpoint is supported")?,
            inv_freq: host(ck, "rope.inv_freq")?,
            final_eps: 1e-5,
        })
    }

    /// An adapter's final layer in place of the checkpoint's (pi-H3's adapters tune it whole): the norm's weight
    /// (float32 [hidden]), the AdaLN projection on the curve [2 * hidden, t_dim] and its bias, the two output linears
    /// (float32 weights) - each the shape of the one it replaces
    pub fn set_final(&mut self, norm: Tensor, w: Vec<f32>, b: Vec<f32>, video_out: Linear, audio_out: Linear) -> Result<()> {
        let same = |a: &Linear, b: &Linear| a.weight.shape == b.weight.shape && a.weight.dtype == b.weight.dtype;
        if norm.shape != self.final_norm.shape || w.len() != self.final_w.len() || b.len() != self.final_b.len() || !same(&video_out, &self.video_out)
            || !same(&audio_out, &self.audio_out) {
            return Err(Error("the adapter's final layer does not fit the checkpoint's".into()));
        }
        (self.final_norm, self.final_w, self.final_b, self.video_out, self.audio_out) = (norm, w, b, video_out, audio_out);
        Ok(())
    }

    /// The final layer's shift and scale tables [R, hidden] for the timestep embeddings [R, t_dim].
    fn final_tables(&self, cfg: &Config, t_emb: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (c, td) = (cfg.hidden, cfg.t_dim);
        let r = t_emb.len() / td;
        let (mut shift, mut scale) = (vec![0f32; r * c], vec![0f32; r * c]);
        for ri in 0..r {
            let t = &t_emb[ri * td..(ri + 1) * td];
            for o in 0..2 * c {
                let v = self.final_b[o] + self.final_w[o * td..(o + 1) * td].iter().zip(t).map(|(a, b)| a * b).sum::<f32>();
                if o < c {
                    shift[ri * c + o] = v;
                } else {
                    scale[ri * c + o - c] = v;
                }
            }
        }
        (shift, scale)
    }
}

struct RefinerBlock {
    norm1: Tensor,
    norm2: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    qkv: Linear,
    out_proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// The text side: projection to the model's width, then two plain blocks over the text tokens alone. About 1.6 GiB
/// of 16-bit weights for a step that runs once per clip, so it is loaded for that and dropped.
pub struct TextRefiner {
    proj: Linear,
    blocks: Vec<RefinerBlock>,
    final_norm: Tensor,
}

impl TextRefiner {
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint, threads: usize) -> Result<TextRefiner> {
        const LIN: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
        let wanted = |name: &str| {
            name == "condition_proj.weight"
                || name.strip_prefix("token_refiner.blocks.").and_then(|r| r.split_once('.')).is_some_and(|(_, t)| LIN.iter().any(|l| t == format!("{l}.weight")))
        };
        let mut big = load::load(dev, ck, threads, wanted).ctx("loading the text refiner")?.tensors;
        // a GGUF checkpoint's k-quant matrices: expanded to bfloat16 here (the int8 checkpoint stores them so)
        for (name, t) in big.iter_mut() {
            let e = ck.get(name)?;
            if let Some(kind) = e.kquant {
                *t = ops::expand(t, kind, &e.shape, DType::BF16)?;
            } else if e.dtype != DType::BF16 {
                return Err(Error(format!("{name}: the text refiner's matrices are expected in bfloat16 or a k-quant, not {:?}", e.dtype)));
            }
        }
        let mut take = |k: String| big.remove(&k).ok_or_else(|| Error(format!("{k} was not loaded")));
        let proj = Linear { weight: take("condition_proj.weight".into())?, bias: Some(small(dev, ck, "condition_proj.bias")?) };
        let n = ck.entries.keys().filter_map(|k| k.strip_prefix("token_refiner.blocks.")?.split('.').next()?.parse::<usize>().ok()).max().map_or(0, |m| m + 1);
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let p = format!("token_refiner.blocks.{i}");
            let mut lin = |l: &str| -> Result<Linear> { Ok(Linear { weight: take(format!("{p}.{l}.weight"))?, bias: None }) };
            blocks.push(RefinerBlock {
                qkv: lin(LIN[0])?,
                out_proj: lin(LIN[1])?,
                fc1: lin(LIN[2])?,
                fc2: lin(LIN[3])?,
                norm1: small(dev, ck, &format!("{p}.norm1.weight"))?,
                norm2: small(dev, ck, &format!("{p}.norm2.weight"))?,
                q_norm: small(dev, ck, &format!("{p}.attn.q_norm.weight"))?,
                k_norm: small(dev, ck, &format!("{p}.attn.k_norm.weight"))?,
            });
        }
        Ok(TextRefiner { proj, blocks, final_norm: small(dev, ck, "token_refiner.final_norm.weight")? })
    }

    /// The text encoder's states [L, text_dim] (in the weights' type) -> the text tokens [L, hidden]. `lora`: LoRAs on
    /// the refiner's blocks, if any.
    pub fn run(&self, cfg: &Config, context: &Tensor, lora: Option<&[crate::lora::BlockLora]>) -> Result<Tensor> {
        let dev = context.buf.device();
        let l = context.shape[0];
        let dt = self.proj.weight.dtype;
        let x = Tensor::new(dev, dt, &[l, cfg.hidden])?;
        self.proj.forward(context, &x)?;
        let w = cfg.heads * cfg.head_dim;
        let s = Scratch::new(dev, cfg, l, dt)?;
        let no_rotation = Tensor::new(dev, DType::F32, &[1])?;
        for (bi, b) in self.blocks.iter().enumerate() {
            let lo = lora.and_then(|l| l.get(bi));
            ops::rms_norm_mod(&x, &b.norm1, cfg.norm_eps, None, &s.h)?;
            b.qkv.forward(&s.h, &s.qkv)?;
            crate::dit::side(lo, 0, &s.h, &s.qkv, &s.lora)?;
            let part = |i: usize| Rows { t: &s.qkv, offset: i * w, stride: 3 * w, tokens: l, heads: cfg.heads, dim: cfg.head_dim };
            ops::rms_rope(part(0), &b.q_norm, cfg.qk_eps, &no_rotation, 0)?;
            ops::rms_rope(part(1), &b.k_norm, cfg.qk_eps, &no_rotation, 0)?;
            ops::attention(part(0), part(1), part(2), &s.att)?;
            b.out_proj.forward(&s.att, &s.h)?;
            crate::dit::side(lo, 1, &s.att, &s.h, &s.lora)?;
            ops::add(&x, &s.h)?;
            ops::rms_norm_mod(&x, &b.norm2, cfg.norm_eps, None, &s.h)?;
            b.fc1.forward(&s.h, &s.fc1)?;
            crate::dit::side(lo, 2, &s.h, &s.fc1, &s.lora)?;
            ops::swiglu(&s.fc1, &s.act)?;
            b.fc2.forward(&s.act, &s.h)?;
            crate::dit::side(lo, 3, &s.act, &s.h, &s.lora)?;
            ops::add(&x, &s.h)?;
        }
        ops::rms_norm_mod(&x, &self.final_norm, cfg.norm_eps, None, &x)?;
        Ok(x)
    }
}

/// Video latent [C, T, H, W] -> rows [T * H/2 * W/2, C * 4]: one row per 2x2 patch, features (c, dy, dx).
pub fn patchify(v: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / PATCH, w / PATCH);
    let mut out = vec![0f32; v.len()];
    for ti in 0..t {
        for yi in 0..hp {
            for xi in 0..wp {
                let row = (ti * hp + yi) * wp + xi;
                for ci in 0..c {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            out[row * c * 4 + ci * 4 + dy * 2 + dx] = v[((ci * t + ti) * h + yi * 2 + dy) * w + xi * 2 + dx];
                        }
                    }
                }
            }
        }
    }
    out
}

/// The inverse of `patchify`.
pub fn unpatchify(rows: &[f32], c: usize, t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / PATCH, w / PATCH);
    let mut out = vec![0f32; rows.len()];
    for ti in 0..t {
        for yi in 0..hp {
            for xi in 0..wp {
                let row = (ti * hp + yi) * wp + xi;
                for ci in 0..c {
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            out[((ci * t + ti) * h + yi * 2 + dy) * w + xi * 2 + dx] = rows[row * c * 4 + ci * 4 + dy * 2 + dx];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Audio latent [C, 2, T] -> rows [2 * T, C], channel-major (every frame of the left channel, then the right).
pub fn pack_audio(a: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0f32; a.len()];
    for ch in 0..2 {
        for ti in 0..t {
            for ci in 0..c {
                out[(ch * t + ti) * c + ci] = a[(ci * 2 + ch) * t + ti];
            }
        }
    }
    out
}

/// The inverse of `pack_audio`.
pub fn unpack_audio(rows: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows.len()];
    for ch in 0..2 {
        for ti in 0..t {
            for ci in 0..c {
                out[(ci * 2 + ch) * t + ti] = rows[(ch * t + ti) * c + ci];
            }
        }
    }
    out
}

/// The sizes of one clip's latents.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// video latent frames, height, width
    pub t: usize,
    pub h: usize,
    pub w: usize,
    /// audio latent frames
    pub audio_t: usize,
}

/// The noise schedule's two shifts (video, audio) and how the sampler carries the audio.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub shift_video: f32,
    pub shift_audio: f32,
    pub audio_scale: f32,
}

impl Default for Schedule {
    fn default() -> Self {
        Schedule { shift_video: 12.0, shift_audio: 3.0, audio_scale: 4.0 }
    }
}

/// A timestep `t` in 0..=1 on the flow's shifted schedule.
pub fn shifted(t: f32, shift: f32) -> f32 {
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// The noise levels of a run of `steps` steps, 1 down to 0 ("simple" schedule over the shifted 1000-level table).
pub fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let table: Vec<f32> = (1..=1000).map(|i| shifted(i as f32 / 1000.0, shift)).collect();
    let stride = table.len() as f64 / steps as f64;
    let mut s: Vec<f32> = (0..steps).map(|x| table[table.len() - 1 - (x as f64 * stride) as usize]).collect();
    s.push(0.0);
    s
}

/// Called before each block with its index (cancel checks, progress).
pub type Between<'a> = &'a mut dyn FnMut(usize) -> Result<()>;

/// A keyframe: latents pinned at a pixel frame of the clip, presented to every step and never denoised. A video
/// keyframe is one latent frame (a picture, or a previous clip's last latent) or several (a moving guide: the
/// last frames of a previous clip); an audio keyframe is a stretch of sound (a previous clip's room tone and
/// voice tail).
pub struct KeyframeIn {
    /// pixel frame of the clip the keyframe starts at (24 fps)
    pub frame_index: usize,
    /// normalized video latents [24, vt, H, W] and vt (the clip's H and W)
    pub video: Option<(Vec<f32>, usize)>,
    /// normalized audio latents [32, 2, rt] and rt
    pub audio: Option<(Vec<f32>, usize)>,
}

/// A conditioning row set's noise augmentation: `a * rows + (1 - a) * noise`, the noise drawn from `seed` afresh (the
/// reference restarts the same stream for every keyframe); a = 1: the rows as they are
pub fn augment(mut rows: Vec<f32>, a: f32, seed: u64) -> Vec<f32> {
    if a < 1.0 {
        let noise = crate::noise::Mt19937::new(seed).randn(rows.len());
        rows.iter_mut().zip(noise).for_each(|(r, n)| *r = a * *r + (1.0 - a) * n);
    }
    rows
}

/// A video keyframe's rows as the denoiser is given them: its latent [c, vt, h, w] in 2x2 patches, augmented
/// (`augment`, from the sampling seed). MPEG-Diffusion's full-resolution keyframe rows are these too (mpeg.rs).
pub fn keyframe_rows(v: &[f32], c: usize, (vt, h, w): (usize, usize, usize), aug: f32, seed: u64) -> Vec<f32> {
    augment(patchify(v, c, vt, h, w), aug, seed)
}

/// What a clip is conditioned on besides its text: keyframes, and how much the denoiser is told to trust them.
pub struct Conditions {
    pub keyframes: Vec<KeyframeIn>,
    /// a keyframe's video rows are mixed `aug * latent + (1 - aug) * noise` and presented at timestep
    /// max(t, aug) (0.999 by default; lower: trust a degraded anchor less)
    pub visual_aug: f32,
    /// the same for audio rows (1.0: no noise)
    pub audio_aug: f32,
    /// the sampling seed (the augmentation noise is drawn from it, as the reference does)
    pub seed: u64,
    /// the references (ref2va), in the order the prompt presents them
    pub refs: Vec<RefIn>,
    /// the references' picture latents come mixed with their noise already (`visual_aug * latent + (1 - visual_aug) *
    /// noise`, the caller's draw: P-H3-Image takes it from the request's generator, before the image's own noise);
    /// they are still presented at max(t, visual_aug)
    pub premixed: bool,
    /// the MLP half that many rows at a time (a long sequence's memory: `Scratch::chunked`); None: all rows at once
    pub mlp_rows: Option<usize>,
}

/// A reference's normalized latents
pub enum RefIn {
    /// a sound (a voice): [32, 2, t]
    Audio { latent: Vec<f32>, t: usize },
    /// a picture: [24, 1, h, w] at its own size
    Image { latent: Vec<f32>, h: usize, w: usize },
    /// a clip: [24, t, h, w], and its sound [32, 2, rt] when it brings one
    Video { latent: Vec<f32>, t: usize, h: usize, w: usize, audio: Option<(Vec<f32>, usize)> },
}

impl Conditions {
    /// The sequence a denoiser for these conditions holds: `text_len` text tokens, the keyframes and references, the
    /// clip of `shape` (its length, `tokens()`, is what the card's memory goes by - before anything is allocated)
    pub fn layout(&self, text_len: usize, shape: Shape) -> Result<Layout> {
        let kfs: Vec<crate::layout::Keyframe> = self
            .keyframes
            .iter()
            .map(|k| crate::layout::Keyframe { frame_index: k.frame_index as f64, video_latent_t: k.video.as_ref().map(|v| v.1), audio_latent_t: k.audio.as_ref().map(|a| a.1) })
            .collect();
        let refs: Vec<crate::layout::RefBlock> = self.refs.iter().map(RefIn::block).collect();
        Layout::new(text_len, shape.t, shape.h, shape.w, shape.audio_t, &kfs, &refs)
    }
}

impl RefIn {
    fn block(&self) -> crate::layout::RefBlock {
        use crate::layout::RefBlock;
        match self {
            RefIn::Audio { t, .. } => RefBlock::Audio { t: *t },
            RefIn::Image { h, w, .. } => RefBlock::Image { h: *h, w: *w },
            RefIn::Video { t, h, w, audio, .. } => RefBlock::Video { t: *t, h: *h, w: *w, audio_t: audio.as_ref().map_or(0, |a| a.1) },
        }
    }
}

impl Default for Conditions {
    fn default() -> Self {
        Conditions {
            keyframes: Vec::new(),
            visual_aug: crate::layout::VISUAL_COND_TIMESTEP as f32,
            audio_aug: crate::layout::AUDIO_COND_TIMESTEP as f32,
            seed: 0,
            refs: Vec::new(),
            premixed: false,
            mlp_rows: None,
        }
    }
}

/// One clip's network: the text tokens, the token layout and the buffers, for the block stack loaded in `blocks`.
pub struct Denoiser<'a> {
    pub blocks: &'a Blocks,
    pub outer: &'a Outer,
    pub shape: Shape,
    pub layout: Layout,
    pub schedule: Schedule,
    pub(crate) text: Tensor,
    text_tags: Option<Vec<i32>>,
    x: Tensor,
    scratch: Scratch,
    /// LoRAs on the blocks, if any
    pub lora: Option<&'a crate::lora::LoraSet>,
    /// the keyframes' rows, embedded once: (first row in the sequence, rows)
    cond_rows: Vec<(usize, Tensor)>,
    /// the timesteps conditioning rows are presented at
    cond_t: (f64, f64),
    /// a masked run's token masks
    pub masks: Option<RowMasks>,
    /// a ControlNet and what it runs on (`set_control`)
    control: Option<ControlRun<'a>>,
    /// HyperFlow's two-time tables for this run's noise levels (hyperflow.rs), in place of the curve's
    pub hyperflow: Option<&'a crate::hyperflow::Prepared>,
    /// (block, states): the next `net` call reads the video rows' stream after that block into the vector as float32
    /// [video rows, hidden] (MPEG-Diffusion's region head reads block 25's)
    pub capture: Option<(usize, Vec<f32>)>,
    /// (block, taps): the next two-track call (`net_two_track`) keeps that block's raw qkv and attention output as
    /// float32 ("qkv" [rows, 3 H D], "att" [rows, H D]) - the reference checks of docs/ports/mpeg-diffusion.md
    pub taps: Option<(usize, Taps)>,
    /// what the next `net` call keeps for a reference check (the denoise job's `trace`: reference/h3-moe/ref.py)
    pub trace: Option<Trace>,
    /// LoRAs of the loaded model itself (pi-H3's adapter, `piflow::Adapter`), run beside a request's `lora` in every
    /// call
    pub base_lora: Option<&'a crate::lora::LoraSet>,
    /// the sampler starts from the noise itself rather than the noise at the first level's scale (pi-H3: LakonLab's
    /// pipeline draws the latents and steps from there, whatever the first sigma)
    pub pure_noise: bool,
    /// DWD (pi-H3): the call at this noise level keeps the video rows' final hidden states and their timestep's curve point
    pub dwd: Option<DwdCapture>,
    /// the buffer `Blocks::merge` builds each matrix's LoRA delta in (`merge_loras`): `lora` in the merge form goes into
    /// the streamed blocks' weights rather than beside them
    merge_delta: Option<Tensor>,
}

/// What a DWD head decodes: the video rows' hidden states after the last block at the last step, float32 [video rows,
/// hidden] in the rows' (t, y, x) order, and the curve point [t_dim] of their timestep (`dwd::DwdHead::decode`)
#[derive(Default)]
pub struct DwdCapture {
    /// the noise level of the call to keep (the schedule's last before 0)
    pub at: f32,
    pub hidden: Vec<f32>,
    pub temb: Vec<f32>,
}

/// One `net` call as the reference checks replay it (`Denoiser::trace`): each token's table row, its positions and the
/// call's timestep embeddings; the stream before every block and after the last (float32 [tokens, hidden]); and the
/// named stages (the blocks' taps: "b15.h2", "b15.route", "b15.mlp" ...) of the blocks in `stages`
#[derive(Default)]
pub struct Trace {
    pub stages: Vec<usize>,
    pub rows: Vec<i32>,
    pub positions: Vec<f64>,
    pub t_emb: Vec<f32>,
    pub x: Vec<Vec<f32>>,
    /// (name, shape, values)
    pub taps: Vec<(String, Vec<usize>, Vec<f32>)>,
}

/// Named float32 copies of a block's buffers (`Denoiser::taps`)
pub type Taps = Vec<(String, Vec<f32>)>;

/// A block's LoRAs: the model's own (`base`, kept for its life) and a request's, as one list a linear (views of the
/// model's tensors: they live as long as the engine, past the call this is made for)
fn with_base(base: &crate::lora::BlockLora, other: Option<&crate::lora::BlockLora>) -> Result<crate::lora::BlockLora> {
    let view = |t: &Tensor| -> Result<Tensor> {
        // SAFETY: a view of the whole tensor; the model's LoRA set outlives the Denoiser that uses it.
        unsafe { t.rows_view(0, t.shape[0]) }
    };
    let mut out: crate::lora::BlockLora = std::array::from_fn(|_| Vec::new());
    for (j, o) in out.iter_mut().enumerate() {
        for l in base[j].iter().chain(other.map(|b| b[j].as_slice()).unwrap_or(&[])) {
            o.push(ops::Lora { a: view(&l.a)?, b: view(&l.b)? });
        }
    }
    Ok(out)
}

/// The final layer on `n` rows of the stream `x` from row `start`: norm, the timestep's shift and scale (`t_rows`:
/// each row's timestep index into the tables), the output linear; float32 [n, outputs], in chunks of rows
#[allow(clippy::too_many_arguments)]
fn final_head(dev: &Arc<Device>, o: &Outer, hidden: usize, x: &Tensor, start: usize, n: usize, t_rows: &[i32], lin: &Linear, shift: &Tensor, scale: &Tensor)
              -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n * lin.outputs());
    let mut done = 0;
    while done < n {
        let m = FINAL_CHUNK.min(n - done);
        let rows = Tensor::new(dev, DType::BF16, &[m, hidden])?;
        rows.copy_rows(0, x, start + done, m)?;
        let table = Tensor::from_bytes(dev, DType::I32, &[m], &t_rows[done..done + m].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let h = Tensor::new(dev, DType::F32, &[m, hidden])?;
        ops::rms_norm_mod(&rows, &o.final_norm, o.final_eps, Some(&Mod { rows: &table, scale, shift }), &h)?;
        let y = Tensor::new(dev, DType::F32, &[m, lin.outputs()])?;
        lin.forward(&h, &y)?;
        out.extend(y.to_f32()?);
        done += m;
    }
    Ok(out)
}

/// A ControlNet's per-clip state: its hint rows per video-like segment, the rows it leaves alone (audio-like and
/// references: `control_kept`), and the
/// buffers of its stream
struct ControlRun<'a> {
    net: &'a crate::control::Control,
    rows: Vec<(usize, Tensor)>,
    audio: Vec<(usize, usize)>,
    zeros: Tensor,
    stream: Tensor,
    c: Tensor,
    skip: Tensor,
}

impl<'a> Denoiser<'a> {
    /// `text`: the refined text tokens [L, hidden]; `text_tags`: per text token, the modality whose tables it uses
    /// (1 = text; the reference marks some tokens otherwise), or `None` for all text.
    pub fn new(blocks: &'a Blocks, outer: &'a Outer, text: Tensor, text_tags: Option<Vec<i32>>, shape: Shape, schedule: Schedule, cond: &Conditions) -> Result<Denoiser<'a>> {
        let cfg = &blocks.cfg;
        let dev = text.buf.device().clone();
        let layout = cond.layout(text.shape[0], shape)?;
        // the keyframes' rows: patches (or stereo rows) through the projections once, the augmentation noise drawn
        // from the seed afresh for every keyframe (the reference restarts the same stream each time; audio rows
        // from seed + 1)
        let mut cond_rows = Vec::new();
        {
            let embed = |rows: Vec<f32>, lin: &Linear| -> Result<Tensor> {
                let n = rows.len() / lin.inputs();
                let input = Tensor::from_bytes(&dev, DType::F32, &[n, lin.inputs()], &f32_bytes(&rows))?;
                let out = Tensor::new(&dev, DType::BF16, &[n, cfg.hidden])?;
                lin.forward(&input, &out)?;
                Ok(out)
            };
            let aug = augment;
            let mut segs = layout.segments.iter().filter(|s| matches!(s.kind, Kind::Cond | Kind::CondAudio | Kind::RefAudio | Kind::RefImg));
            for k in &cond.keyframes {
                if let Some((v, vt)) = &k.video {
                    if v.len() != outer.video_c * vt * shape.h * shape.w {
                        return Err(Error(format!("a video keyframe of {} values for {} x {vt} x {} x {}", v.len(), outer.video_c, shape.h, shape.w)));
                    }
                    let s = segs.next().ok_or("keyframe rows missing from the layout")?;
                    let rows = keyframe_rows(v, outer.video_c, (*vt, shape.h, shape.w), cond.visual_aug, cond.seed);
                    cond_rows.push((s.start, embed(rows, &outer.video_patch)?));
                }
                if let Some((a, rt)) = &k.audio {
                    if a.len() != outer.audio_c * 2 * rt {
                        return Err(Error(format!("an audio keyframe of {} values for {} x 2 x {rt}", a.len(), outer.audio_c)));
                    }
                    let s = segs.next().ok_or("keyframe rows missing from the layout")?;
                    let rows = aug(pack_audio(a, outer.audio_c, *rt), cond.audio_aug, cond.seed + 1);
                    cond_rows.push((s.start, embed(rows, &outer.audio_patch)?));
                }
            }
            // the references in order (a clip's sound before its pictures), each with the same augmentation
            let sound = |a: &[f32], rt: usize, s: &crate::layout::Segment| -> Result<(usize, Tensor)> {
                if a.len() != outer.audio_c * 2 * rt {
                    return Err(Error(format!("a reference sound of {} values for {} x 2 x {rt}", a.len(), outer.audio_c)));
                }
                Ok((s.start, embed(aug(pack_audio(a, outer.audio_c, rt), cond.audio_aug, cond.seed + 1), &outer.audio_patch)?))
            };
            let picture = |v: &[f32], (t, h, w): (usize, usize, usize), s: &crate::layout::Segment| -> Result<(usize, Tensor)> {
                if v.len() != outer.video_c * t * h * w {
                    return Err(Error(format!("a reference of {} values for {} x {t} x {h} x {w}", v.len(), outer.video_c)));
                }
                let rows = patchify(v, outer.video_c, t, h, w);
                Ok((s.start, embed(if cond.premixed { rows } else { aug(rows, cond.visual_aug, cond.seed) }, &outer.video_patch)?))
            };
            for r in &cond.refs {
                let mut next = || segs.next().ok_or_else(|| Error("reference rows missing from the layout".into()));
                match r {
                    RefIn::Audio { latent, t } if *t > 0 => cond_rows.push(sound(latent, *t, next()?)?),
                    RefIn::Audio { .. } => {}
                    RefIn::Image { latent, h, w } => cond_rows.push(picture(latent, (1, *h, *w), next()?)?),
                    RefIn::Video { latent, t, h, w, audio } => {
                        if let Some((a, rt)) = audio.as_ref().filter(|a| a.1 > 0) {
                            cond_rows.push(sound(a, *rt, next()?)?);
                        }
                        cond_rows.push(picture(latent, (*t, *h, *w), next()?)?);
                    }
                }
            }
        }
        if text.dtype != DType::BF16 || text.shape[1] != cfg.hidden {
            return Err(Error(format!("the text tokens must be bfloat16 [L, {}], got {:?} {:?}", cfg.hidden, text.dtype, text.shape)));
        }
        if text_tags.as_ref().is_some_and(|t| t.len() != text.shape[0] || t.iter().any(|v| !(0..3).contains(v))) {
            return Err(Error("text_tags: one modality (0, 1 or 2) per text token".into()));
        }
        let s = layout.tokens();
        Ok(Denoiser {
            x: Tensor::new(&dev, DType::BF16, &[s, cfg.hidden])?,
            scratch: Scratch::chunked(&dev, cfg, s, DType::BF16, cond.mlp_rows.unwrap_or(s))?,
            blocks,
            outer,
            shape,
            layout,
            schedule,
            text,
            text_tags,
            lora: None,
            cond_rows,
            cond_t: (cond.visual_aug as f64, cond.audio_aug as f64),
            masks: None,
            control: None,
            hyperflow: None,
            capture: None,
            taps: None,
            trace: None,
            base_lora: None,
            pure_noise: false,
            dwd: None,
            merge_delta: None,
        })
    }

    /// LoRAs merged into the streamed blocks (`LoraSet::to_merge_form`, then `lora`): the delta buffer, as large as the
    /// largest block matrix (bfloat16)
    pub fn merge_loras(&mut self) -> Result<()> {
        let dev = self.x.buf.device().clone();
        let most = self.blocks.blocks.iter().flat_map(|b| b.linears()).map(|w| { let (n, k) = w.size(); n * k }).max().unwrap_or(0);
        self.merge_delta = Some(Tensor::new(&dev, DType::BF16, &[most])?);
        Ok(())
    }

    /// The distinct timesteps one net call at `sigma` uses, and the generated rows' one (hyperflow::points)
    pub fn values_at(&self, sigma: f32) -> (Vec<f64>, f64) {
        let (ts, _, _) = self.timesteps(sigma);
        let t_gen = ts.values[ts.video_index];
        (ts.values, t_gen)
    }

    /// A ControlNet on this clip: `hint` [channels, T, H, W] on the target's latent grid (its channels padded with
    /// zeros to the net's 49); the conditioning rows get zero hints
    pub fn set_control(&mut self, net: &'a crate::control::Control, hint: &[f32], channels: usize) -> Result<()> {
        let sh = self.shape;
        if hint.len() != channels * sh.t * sh.h * sh.w || channels > net.in_dim {
            return Err(Error(format!("a control hint of {} values, {channels} channels, for a {} x {} x {} latent (at most {})", hint.len(), sh.t, sh.h, sh.w,
                                     net.in_dim)));
        }
        let dev = self.x.buf.device().clone();
        let cols = net.in_dim * 4;
        let mut rows = Vec::new();
        for seg in self.layout.segments.iter().filter(|s| matches!(s.kind, Kind::Cond | Kind::RefImg | Kind::Video)) {
            let n = seg.stop - seg.start;
            let mut r = vec![0f32; n * cols];
            if seg.kind == Kind::Video {
                // channel-major patches: the hint's channels first, the rest of the 49 zero
                let p = patchify(hint, channels, sh.t, sh.h, sh.w);
                let w = channels * 4;
                for i in 0..n {
                    r[i * cols..i * cols + w].copy_from_slice(&p[i * w..(i + 1) * w]);
                }
            }
            rows.push((seg.start, Tensor::from_bytes(&dev, DType::F32, &[n, cols], &f32_bytes(&r))?));
        }
        let audio = Self::control_kept(&self.layout, net.on_refs);
        let longest = audio.iter().map(|a| a.1).max().unwrap_or(1).max(1);
        let hidden = self.blocks.cfg.hidden;
        let s = self.layout.tokens();
        self.control = Some(ControlRun {
            net,
            rows,
            audio,
            zeros: Tensor::from_bytes(&dev, DType::BF16, &[longest, hidden], &vec![0u8; longest * hidden * 2])?,
            stream: Tensor::new(&dev, DType::BF16, &[s, hidden])?,
            c: Tensor::new(&dev, DType::BF16, &[s, hidden])?,
            skip: Tensor::new(&dev, DType::BF16, &[s, hidden])?,
        });
        Ok(())
    }

    /// The rows the ControlNet's residuals leave alone: the audio-like ones (as ComfyUI's patch), and, with `on_refs`
    /// off, Ref2VA's reference pictures and clips. The references are packed into the sequence after the keyframes
    /// (layout.rs: text, keyframes, references, audio, video) with zero hint rows in the control stream; by default
    /// they get the residuals like the text, keyframe and target rows (ComfyUI, nextcuda): kept off them, a platform
    /// shot took the references' look and lost the control's layout (docs/ports/video-control.md).
    fn control_kept(layout: &Layout, on_refs: bool) -> Vec<(usize, usize)> {
        layout.segments.iter().filter(|s| matches!(s.kind, Kind::Audio | Kind::CondAudio | Kind::RefAudio) || (s.kind == Kind::RefImg && !on_refs))
            .map(|s| (s.start, s.stop - s.start)).collect()
    }

    pub fn tokens(&self) -> usize {
        self.layout.tokens()
    }

    /// Each row's timestep at video noise level `sigma` (the conditioning checks' dumps)
    pub fn row_timesteps(&self, sigma: f32) -> Vec<f64> {
        let (ts, _, _) = self.timesteps(sigma);
        ts.rows.iter().map(|r| ts.values[(*r / 3) as usize]).collect()
    }

    /// Each token's table row and the distinct timesteps at video noise level `sigma`, and per target row (video,
    /// audio) the timestep index the final layer uses.
    fn timesteps(&self, sigma: f32) -> (Timesteps, Vec<i32>, Vec<i32>) {
        let mut ts = Timesteps::with_cond(&self.layout, sigma as f64, self.schedule.shift_video as f64, self.schedule.shift_audio as f64, self.cond_t.0, self.cond_t.1);
        if let (Some(tags), Some(seg)) = (&self.text_tags, self.layout.segment(Kind::Text)) {
            let base = ts.rows[seg.start] - Kind::Text.modality();
            for (r, tag) in ts.rows[seg.start..seg.stop].iter_mut().zip(tags) {
                *r = base + tag;
            }
        }
        let (sv, sa) = (self.layout.segment(Kind::Video).expect("video rows"), self.layout.segment(Kind::Audio).expect("audio rows"));
        let mut fv = vec![ts.video_index as i32; sv.stop - sv.start];
        let mut fa = vec![ts.audio_index as i32; sa.stop - sa.start];
        let Some(m) = &self.masks else { return (ts, fv, fa) };
        // masked rows run at their own timestep: 1 - m * sigma, at most the conditioning timestep (in float32)
        let sigma_v = sigma.max(1e-6);
        let (t_v, t_a) = (ts.values[ts.video_index] as f32, ts.values[ts.audio_index] as f32);
        let pin_v = (t_v as f64).max(self.cond_t.0) as f32;
        let pin_a = (t_a as f64).max(self.cond_t.1) as f32;
        let sigma_a = 1.0 - t_a;
        let rv: Vec<f32> = m.video_rows.iter().map(|m| (1.0 - m * sigma_v).min(pin_v)).collect();
        let ra: Vec<f32> = m.audio_rows.iter().map(|m| (1.0 - m * sigma_a).min(pin_a)).collect();
        let video_masked = m.video_rows.iter().any(|v| *v < 1.0 - 1e-3);
        let audio_masked = m.audio_rows.iter().any(|v| *v < 1.0 - 1e-3);
        let mut values = ts.values.clone();
        if video_masked {
            values.extend(rv.iter().map(|v| *v as f64));
        }
        if audio_masked {
            values.extend(ra.iter().map(|v| *v as f64));
        }
        values.sort_by(f64::total_cmp);
        values.dedup();
        let index = |t: f64| values.iter().position(|v| *v == t).expect("every timestep is in the list") as i32;
        for r in ts.rows.iter_mut() {
            let (old, modality) = (*r / 3, *r % 3);
            *r = index(ts.values[old as usize]) * 3 + modality;
        }
        if video_masked {
            for (i, t) in rv.iter().enumerate() {
                let k = index(*t as f64);
                ts.rows[sv.start + i] = k * 3 + Kind::Video.modality();
                fv[i] = k;
            }
        } else {
            fv.iter_mut().for_each(|f| *f = index(ts.values[ts.video_index]));
        }
        if audio_masked {
            for (i, t) in ra.iter().enumerate() {
                let k = index(*t as f64);
                ts.rows[sa.start + i] = k * 3 + Kind::Audio.modality();
                fa[i] = k;
            }
        } else {
            fa.iter_mut().for_each(|f| *f = index(ts.values[ts.audio_index]));
        }
        ts.video_index = index(ts.values[ts.video_index]) as usize;
        ts.audio_index = index(ts.values[ts.audio_index]) as usize;
        ts.values = values;
        (ts, fv, fa)
    }

    /// The network at video noise level `sigma`: latents in, velocities out (video [C, T, H, W], audio [C, 2, T]),
    /// with the reference's sign (it returns the negated head outputs).
    pub fn net(&mut self, video: &[f32], audio: &[f32], sigma: f32, between: Between) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = self.blocks.cfg;
        let (o, sh) = (self.outer, self.shape);
        let dev = self.x.buf.device().clone();
        let (ts, final_v, final_a) = self.timesteps(sigma);
        let t_emb = ts.embeddings(&o.t_table, cfg.t_dim);
        if let Some(t) = self.trace.as_mut() {
            (t.rows, t.positions, t.t_emb) = (ts.rows.clone(), self.layout.positions.clone(), t_emb.clone());
        }
        let (step, hf_final) = match self.hyperflow {
            Some(hf) => {
                let (tables, shift, scale) = hf.tables_at(&ts.values, ts.values[ts.video_index], sigma, cfg.hidden, cfg.modalities)?;
                (Step::from_tables(&dev, self.blocks, &ts.rows, &self.layout.positions, &o.inv_freq, ts.values.len(), tables)?, Some((shift, scale)))
            }
            None => (Step::new_with(&dev, self.blocks, &ts.rows, &self.layout.positions, &o.inv_freq, &t_emb, self.lora.map(|l| l.adaln.as_slice()))?, None),
        };

        // embed: the patch projections write bfloat16 rows, copied into place after the text
        let seg = |k: Kind| self.layout.segment(k).ok_or_else(|| Error(format!("no {k:?} rows in the layout")));
        let (ts_text, ts_audio, ts_video) = (seg(Kind::Text)?, seg(Kind::Audio)?, seg(Kind::Video)?);
        let embed = |rows: Vec<f32>, n: usize, lin: &Linear| -> Result<Tensor> {
            let input = Tensor::from_bytes(&dev, DType::F32, &[n, lin.inputs()], &f32_bytes(&rows))?;
            let out = Tensor::new(&dev, DType::BF16, &[n, cfg.hidden])?;
            lin.forward(&input, &out)?;
            Ok(out)
        };
        let nv = ts_video.stop - ts_video.start;
        let na = ts_audio.stop - ts_audio.start;
        let ve = embed(patchify(video, o.video_c, sh.t, sh.h, sh.w), nv, &o.video_patch)?;
        let ae = embed(pack_audio(audio, o.audio_c, sh.audio_t), na, &o.audio_patch)?;
        self.x.copy_rows(ts_text.start, &self.text, 0, ts_text.stop - ts_text.start)?;
        self.x.copy_rows(ts_audio.start, &ae, 0, na)?;
        self.x.copy_rows(ts_video.start, &ve, 0, nv)?;
        for (start, rows) in &self.cond_rows {
            self.x.copy_rows(*start, rows, 0, rows.shape[0])?;
        }

        // the ControlNet, where it acts at this noise level: its own tables for the same rows and positions
        let control = self.control.as_ref().filter(|c| c.net.active(sigma));
        let cstep = match control {
            Some(c) => {
                c.stream.copy_rows(0, &self.x, 0, self.layout.tokens())?; // the stream before block 0
                let own = c.net.curve.as_ref().map(|t| ts.embeddings(t, cfg.t_dim));
                Some(Step::new(&dev, &c.net.blocks, &ts.rows, &self.layout.positions, &o.inv_freq, own.as_deref().unwrap_or(&t_emb))?)
            }
            None => None,
        };
        let nb = self.blocks.blocks.len();
        // blocks streamed from the file, LoRAs kept in host memory: the next block's go to the card while a block runs
        let prefetch = self.blocks.streams() || self.lora.is_some_and(|l| l.on_host()) || self.base_lora.is_some_and(|l| l.on_host());
        for i in 0..nb {
            between(i)?;
            if prefetch {
                // the card done with the block before: its copies take the next block's below, while this one runs
                dev.wait()?;
            }
            // LoRAs kept in host memory come to the card for their block
            let staged = match self.lora {
                Some(l) if l.on_host() => l.device_block(&dev, i)?,
                _ => None,
            };
            let lora = staged.as_ref().or_else(|| self.lora.and_then(|l| l.blocks.get(i)));
            // the model's own LoRAs (pi-H3's adapter, kept in host memory: to the card for their block) beside the request's
            let base_staged = match self.base_lora {
                Some(b) if b.on_host() => b.device_block(&dev, i)?,
                _ => None,
            };
            let merged = match base_staged.as_ref().or_else(|| self.base_lora.and_then(|b| b.blocks.get(i))) {
                Some(b) => Some(with_base(b, lora)?),
                None => None,
            };
            let lora = merged.as_ref().or(lora);
            match (&self.merge_delta, self.lora.filter(|l| l.merge_form)) {
                // the LoRAs merged into the streamed block's int8 copy (Blocks::merge), no side paths
                (Some(delta), Some(_)) => {
                    let l = lora.ok_or_else(|| Error(format!("block {i}: merged LoRAs without the block's LoRAs")))?;
                    self.blocks.stage(i)?;
                    if !self.blocks.merge(i, l, delta)? {
                        return Err(Error("the LoRAs merge only into streamed blocks on the H3 video silo's queue".into()));
                    }
                    self.blocks.block(i, &self.x, &step, &self.scratch, None, None)?;
                    self.blocks.forget_merged()?;
                }
                (None, Some(_)) => return Err(Error("LoRAs in the merge form need the denoiser's merge buffer (merge_loras)".into())),
                _ if self.trace.is_some() => {
                    // a reference check: the stream before the block, and the block's stages when it is one of those asked for
                    let staged = self.trace.as_ref().is_some_and(|t| t.stages.contains(&i));
                    let before = self.x.to_f32()?;
                    let mut kept: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
                    let mut keep = |name: &str, t: &Tensor| -> Result<()> {
                        kept.push((format!("b{i}.{name}"), t.shape.clone(), t.to_f32()?));
                        Ok(())
                    };
                    let tap: Option<crate::dit::Tap> = if staged { Some(&mut keep) } else { None };
                    self.blocks.block(i, &self.x, &step, &self.scratch, lora, tap)?;
                    if let Some(t) = self.trace.as_mut() {
                        t.x.push(before);
                        t.taps.extend(kept);
                        if i + 1 == nb {
                            t.x.push(self.x.to_f32()?);
                        }
                    }
                }
                _ => self.blocks.block(i, &self.x, &step, &self.scratch, lora, None)?,
            }
            if prefetch {
                let next = (i + 1) % nb;
                self.blocks.prefetch(next)?;
                for l in [self.lora, self.base_lora].into_iter().flatten().filter(|l| l.on_host()) {
                    l.prefetch(&dev, next)?;
                }
            }
            if let Some((b, states)) = self.capture.as_mut().filter(|(b, _)| *b == i) {
                let _ = b;
                let rows = Tensor::new(&dev, DType::BF16, &[nv, cfg.hidden])?;
                rows.copy_rows(0, &self.x, ts_video.start, nv)?;
                *states = rows.to_f32()?;
            }
            if let (Some(c), Some(cs)) = (control, cstep.as_ref()) {
                if let Some(k) = c.net.at.iter().position(|l| *l == i) {
                    if k == 0 {
                        let rows: Vec<(usize, &Tensor)> = c.rows.iter().map(|(a, t)| (*a, t)).collect();
                        c.net.start(&c.stream, &c.c, &rows)?;
                    }
                    c.net.step(k, &c.stream, &self.x, &c.skip, cs, &self.scratch, (&c.audio, &c.zeros))?;
                }
            }
        }

        // DWD: the video rows' final hidden states (to the host, in chunks of rows) and their timestep's curve point
        if let Some(c) = self.dwd.as_mut().filter(|c| c.at == sigma) {
            let mut hidden = Vec::with_capacity(nv * cfg.hidden);
            let chunk = Tensor::new(&dev, DType::BF16, &[FINAL_CHUNK.min(nv), cfg.hidden])?;
            let mut done = 0;
            while done < nv {
                let m = FINAL_CHUNK.min(nv - done);
                chunk.copy_rows(0, &self.x, ts_video.start + done, m)?;
                hidden.extend_from_slice(&chunk.to_f32()?[..m * cfg.hidden]);
                done += m;
            }
            c.hidden = hidden;
            c.temb = t_emb[ts.video_index * cfg.t_dim..(ts.video_index + 1) * cfg.t_dim].to_vec();
        }

        // final layer, per stream, in chunks of rows
        let (shift, scale) = match hf_final {
            Some(t) => t,
            None => o.final_tables(&cfg, &t_emb),
        };
        let r = ts.values.len();
        let shift = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&shift))?;
        let scale = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&scale))?;
        let head = |start: usize, n: usize, t_rows: &[i32], lin: &Linear| final_head(&dev, o, cfg.hidden, &self.x, start, n, t_rows, lin, &shift, &scale);
        let v = head(ts_video.start, nv, &final_v, &o.video_out)?;
        let a = head(ts_audio.start, na, &final_a, &o.audio_out)?;
        let mut v = unpatchify(&v, o.video_c, sh.t, sh.h, sh.w);
        let mut a = unpack_audio(&a, o.audio_c, sh.audio_t);
        v.iter_mut().chain(a.iter_mut()).for_each(|x| *x = -*x);
        Ok((v, a))
    }

    /// MPEG-Diffusion's network call (mpeg.rs): the half-res clip `lr` [C, T, H, W] (this denoiser's shape), the
    /// full-res latent `hr` [C, T, 2H, 2W] of which only `tt`'s region is in the sequence, the sound, at `sigma` ->
    /// velocities (half-res video, full-res video - zero outside the region -, audio), with the reference's sign
    pub fn net_two_track(&mut self, tt: &crate::mpeg::TwoTrack, lr: &[f32], hr: &[f32], audio: &[f32], sigma: f32, between: Between)
                         -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let cfg = self.blocks.cfg;
        let (o, sh) = (self.outer, self.shape);
        let dev = self.x.buf.device().clone();
        if self.masks.is_some() || self.control.is_some() || self.hyperflow.is_some()
            || self.layout.segments.iter().any(|s| matches!(s.kind, Kind::RefImg | Kind::RefAudio)) {
            return Err(Error("two-track steps take text, keyframes and sound: no references, masks, ControlNet or HyperFlow".into()));
        }
        let (ts, final_v, final_a) = self.timesteps(sigma);
        let p = &tt.plan;
        let nh = p.hr_count();
        let mut rows = ts.rows.clone();
        rows.extend(std::iter::repeat_n(ts.video_index as i32 * 3 + Kind::Video.modality(), nh));
        // the keyframes' full-res rows: their half-res rows' table row (the conditioning timestep, video-like)
        rows.extend(tt.cond.table_from.iter().map(|r| ts.rows[*r]));
        let t_emb = ts.embeddings(&o.t_table, cfg.t_dim);
        let step = Step::new_with(&dev, self.blocks, &rows, &tt.positions, &o.inv_freq, &t_emb, self.lora.map(|l| l.adaln.as_slice()))?;
        let seg = |k: Kind| self.layout.segment(k).ok_or_else(|| Error(format!("no {k:?} rows in the layout")));
        let (ts_text, ts_audio, ts_video) = (seg(Kind::Text)?, seg(Kind::Audio)?, seg(Kind::Video)?);
        let embed = |rows: Vec<f32>, n: usize, lin: &Linear| -> Result<Tensor> {
            let input = Tensor::from_bytes(&dev, DType::F32, &[n, lin.inputs()], &f32_bytes(&rows))?;
            let out = Tensor::new(&dev, DType::BF16, &[n, cfg.hidden])?;
            lin.forward(&input, &out)?;
            Ok(out)
        };
        let nv = ts_video.stop - ts_video.start;
        let na = ts_audio.stop - ts_audio.start;
        let pw = o.video_c * PATCH * PATCH;
        let hr_all = patchify(hr, o.video_c, sh.t, 2 * sh.h, 2 * sh.w);
        let hr_rows: Vec<f32> = p.hr_index.iter().flat_map(|i| hr_all[i * pw..(i + 1) * pw].iter().copied()).collect();
        let x = &tt.x;
        x.copy_rows(ts_text.start, &self.text, 0, ts_text.stop - ts_text.start)?;
        x.copy_rows(ts_audio.start, &embed(pack_audio(audio, o.audio_c, sh.audio_t), na, &o.audio_patch)?, 0, na)?;
        x.copy_rows(ts_video.start, &embed(patchify(lr, o.video_c, sh.t, sh.h, sh.w), nv, &o.video_patch)?, 0, nv)?;
        // the keyframes' half-res rows (and the sound's), embedded once, as `net` puts them in place
        for (start, rows) in &self.cond_rows {
            x.copy_rows(*start, rows, 0, rows.shape[0])?;
        }
        if nh > 0 {
            x.copy_rows(ts_video.stop, &embed(hr_rows, nh, &o.video_patch)?, 0, nh)?;
        }
        let nc = tt.cond.rows();
        if nc > 0 {
            if tt.cond.patches.len() != nc * pw {
                return Err(Error(format!("the keyframes' full-res rows: {} values for {nc} rows", tt.cond.patches.len())));
            }
            x.copy_rows(ts_video.stop + nh, &embed(tt.cond.patches.clone(), nc, &o.video_patch)?, 0, nc)?;
        }
        for i in 0..self.blocks.blocks.len() {
            between(i)?;
            let staged = match self.lora {
                Some(l) if l.on_host() => l.device_block(&dev, i)?,
                _ => None,
            };
            let lora = staged.as_ref().or_else(|| self.lora.and_then(|l| l.blocks.get(i)));
            if self.taps.as_ref().is_some_and(|(b, _)| *b == i) {
                let mut got = Vec::new();
                let mut keep = |name: &str, t: &Tensor| -> Result<()> {
                    if name == "qkv" || name == "att" {
                        got.push((name.to_string(), t.to_f32()?));
                    }
                    Ok(())
                };
                self.blocks.block_split(i, x, &step, &tt.scratch, lora, Some(&mut keep), Some(tt))?;
                if let Some((_, v)) = self.taps.as_mut() {
                    v.extend(got);
                }
            } else {
                self.blocks.block_split(i, x, &step, &tt.scratch, lora, None, Some(tt))?;
            }
        }
        let (shift, scale) = o.final_tables(&cfg, &t_emb);
        let r = ts.values.len();
        let shift = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&shift))?;
        let scale = Tensor::from_bytes(&dev, DType::F32, &[r, cfg.hidden], &f32_bytes(&scale))?;
        let v = final_head(&dev, o, cfg.hidden, x, ts_video.start, nv, &final_v, &o.video_out, &shift, &scale)?;
        let vh = final_head(&dev, o, cfg.hidden, x, ts_video.stop, nh, &vec![ts.video_index as i32; nh], &o.video_out, &shift, &scale)?;
        let a = final_head(&dev, o, cfg.hidden, x, ts_audio.start, na, &final_a, &o.audio_out, &shift, &scale)?;
        let mut full = vec![0f32; 4 * nv * pw];
        for (k, i) in p.hr_index.iter().enumerate() {
            full[i * pw..(i + 1) * pw].copy_from_slice(&vh[k * pw..(k + 1) * pw]);
        }
        let mut v = unpatchify(&v, o.video_c, sh.t, sh.h, sh.w);
        let mut vh = unpatchify(&full, o.video_c, sh.t, 2 * sh.h, 2 * sh.w);
        let mut a = unpack_audio(&a, o.audio_c, sh.audio_t);
        v.iter_mut().chain(vh.iter_mut()).chain(a.iter_mut()).for_each(|x| *x = -*x);
        Ok((v, vh, a))
    }

    /// `denoised` for a two-track step: (half-res x, full-res x, audio as the sampler carries it) -> their denoised
    /// estimates (the full-res one equal to x outside the region: its velocity is zero there)
    pub fn denoised_two_track(&mut self, tt: &crate::mpeg::TwoTrack, xv: &[f32], xh: &[f32], xa: &[f32], sigma: f32, between: Between)
                              -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let sc = self.schedule;
        let sigma_v = (sigma * 1000.0 / 1000.0).max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
        let carry = sigma_a / sigma_v;
        let audio_in: Vec<f32> = xa.iter().map(|x| x * carry).collect();
        let (out_v, out_h, out_a) = self.net_two_track(tt, xv, xh, &audio_in, sigma, between)?;
        let k = 1.0 + (sc.audio_scale - 1.0) * sigma_a;
        let dv = xv.iter().zip(&out_v).map(|(x, o)| x - o * sigma).collect();
        let dh = xh.iter().zip(&out_h).map(|(x, o)| x - o * sigma).collect();
        let da = xa.iter().zip(audio_in.iter().zip(&out_a)).map(|(x, (ai, o))| x - ((1.0 - sc.audio_scale) * ai + k * o) * sigma).collect();
        Ok((dv, dh, da))
    }

    /// The model as the sampler sees it: x (video, and audio as the sampler carries it) at `sigma` -> the denoised
    /// estimates, in the same spaces.
    pub fn denoised(&mut self, xv: &[f32], xa: &[f32], sigma: f32, between: Between) -> Result<(Vec<f32>, Vec<f32>)> {
        let sc = self.schedule;
        // the model receives sigma as timestep = sigma * 1000 and divides again, in float32
        let sigma_v = (sigma * 1000.0 / 1000.0).max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
        let carry = sigma_a / sigma_v;
        let audio_in: Vec<f32> = xa.iter().map(|x| x * carry).collect();
        let (mut out_v, mut out_a) = self.net(xv, &audio_in, sigma, between)?;
        if let Some(m) = &self.masks {
            // masked rows predict at mask * sigma: their velocity scaled to match the outer conversion
            let n = m.video_px.len();
            out_v.iter_mut().enumerate().for_each(|(i, v)| *v *= m.video_px[i % n]);
            let at = m.audio_px.len();
            out_a.iter_mut().enumerate().for_each(|(i, v)| *v *= m.audio_px[i % at]);
        }
        let k = 1.0 + (sc.audio_scale - 1.0) * sigma_a;
        let dv = xv.iter().zip(&out_v).map(|(x, o)| x - o * sigma).collect();
        let da = xa.iter().zip(audio_in.iter().zip(&out_a)).map(|(x, (ai, o))| x - ((1.0 - sc.audio_scale) * ai + k * o) * sigma).collect();
        Ok((dv, da))
    }
}

/// A masked run (regenerate part of a clip, or extend one): the source latents, and per latent pixel / audio frame
/// whether to generate it (1) or keep the source (0). As the reference does it (ComfyUI's inpainting sampler with
/// H3's `scale_latent_inpaint` and per-token timesteps): the kept parts are put back, almost clean, before every
/// step and in every estimate; the model sees them at the conditioning timestep and its velocity there is zeroed.
pub struct Inpaint {
    /// normalized video latents [24, T, H, W] and audio latents [32, 2, At] (the model's own scale)
    pub source_v: Vec<f32>,
    pub source_a: Vec<f32>,
    /// [T, H, W] and [At], 1 = generate
    pub mask_v: Vec<f32>,
    pub mask_a: Vec<f32>,
}

/// The masks pooled to the tokens: a video token (2x2 latent pixels) generates if any of its pixels does.
pub struct RowMasks {
    /// per video token row, per audio row (channel-major, both channels alike)
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    /// the token mask back on the latent pixels [T, H, W]; per audio frame [At]
    pub video_px: Vec<f32>,
    pub audio_px: Vec<f32>,
}

impl RowMasks {
    pub fn new(inp: &Inpaint, sh: Shape) -> RowMasks {
        let (t, h, w) = (sh.t, sh.h, sh.w);
        let (hp, wp) = (h / PATCH, w / PATCH);
        let mut video_rows = vec![0f32; t * hp * wp];
        let mut video_px = vec![0f32; t * h * w];
        for ti in 0..t {
            for y in 0..hp {
                for x in 0..wp {
                    let mut m = 0f32;
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            m = m.max(inp.mask_v[(ti * h + y * 2 + dy) * w + x * 2 + dx]);
                        }
                    }
                    let m = (m * 256.0).ceil() / 256.0;
                    video_rows[(ti * hp + y) * wp + x] = m;
                    for dy in 0..PATCH {
                        for dx in 0..PATCH {
                            video_px[(ti * h + y * 2 + dy) * w + x * 2 + dx] = m;
                        }
                    }
                }
            }
        }
        let audio_px: Vec<f32> = inp.mask_a.iter().map(|m| (m * 256.0).ceil() / 256.0).collect();
        let audio_rows = (0..2).flat_map(|_| audio_px.iter().copied()).collect();
        RowMasks { video_rows, audio_rows, video_px, audio_px }
    }
}

/// Called after each sampler step with its index and the denoised video and audio.
pub type OnStep<'a> = &'a mut dyn FnMut(usize, &[f32], &[f32]) -> Result<()>;

/// Euler sampling from noise (video [C, T, H, W], audio [C, 2, T]) over `sigmas`. `on_step(i, denoised video,
/// denoised audio)` after each step; `between(step, block)` before each block. Returns the latents, the audio back
/// in the model's own scale.
pub fn sample(
    d: &mut Denoiser,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    sample_masked(d, noise_v, noise_a, sigmas, None, on_step, between)
}

/// `sample`, with a masked run when `inpaint` is given (the denoiser's `masks` must be set from it).
pub fn sample_masked(
    d: &mut Denoiser,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (s0, s0_a) = start_scales(d, sigmas[0]);
    let scale = d.schedule.audio_scale;
    let mut xv: Vec<f32> = noise_v.iter().map(|n| n * s0).collect();
    let mut xa: Vec<f32> = noise_a.iter().map(|n| n * s0_a).collect();
    for i in 0..sigmas.len() - 1 {
        let (s, next) = (sigmas[i], sigmas[i + 1]);
        let (dv, da) = estimate(d, &xv, &xa, s, inpaint, noise_v, &mut |b| between(i, b))?;
        on_step(i, &dv, &da)?;
        for (x, dn) in xv.iter_mut().zip(&dv).chain(xa.iter_mut().zip(&da)) {
            let slope = (*x - dn) / s;
            *x += slope * (next - s);
        }
    }
    xa.iter_mut().for_each(|x| *x /= scale);
    Ok((xv, xa))
}

/// What the starting noise is multiplied by, video and audio as the sampler carries them: the first level (ComfyUI's
/// start, `sigma0 n` in both streams' own spaces), or with `pure_noise` the noise itself in both (LakonLab's) - the audio
/// then carried at `sigma0 / sigma0_audio`, the sampler's audio being the audio latent times sigma / sigma_audio
fn start_scales(d: &Denoiser, s0: f32) -> (f32, f32) {
    if !d.pure_noise {
        return (s0, s0);
    }
    let sc = d.schedule;
    let sa = time_shift_sigma(s0.max(1e-6) as f64, sc.shift_video as f64, sc.shift_audio as f64) as f32;
    (1.0, s0.max(1e-6) / sa)
}

/// The denoised estimates at (x, sigma), as the sampler sees them; with a masked run the kept parts put back (as
/// ComfyUI's inpainting wrapper does around the model) before the model and in its estimates
fn estimate(d: &mut Denoiser, xv: &[f32], xa: &[f32], s: f32, inpaint: Option<&Inpaint>, noise_v: &[f32], between: Between)
            -> Result<(Vec<f32>, Vec<f32>)> {
    let scale = d.schedule.audio_scale;
    match (inpaint, &d.masks) {
        (Some(p), Some(m)) => {
            // the source in the sampler's space (the audio carried x audio_scale)
            let li_a: Vec<f32> = p.source_a.iter().map(|v| v * scale).collect();
            // the kept parts put back almost clean: 0.999 source + 0.001 noise (video), the audio rescaled for the
            // model to see it clean; inside a partly generated token the kept pixels follow x
            let aug = crate::layout::VISUAL_COND_TIMESTEP as f32;
            let (n, at) = (m.video_px.len(), p.mask_a.len());
            let xv2: Vec<f32> = (0..xv.len())
                .map(|j| {
                    let (mk, tok) = (p.mask_v[j % n], m.video_px[j % n]);
                    let mut inj = aug * p.source_v[j] + (1.0 - aug) * noise_v[j];
                    if mk < 1.0 {
                        let wgt = ((tok - mk) / (1.0 - mk).max(1e-6)).clamp(0.0, 1.0);
                        inj += wgt * (xv[j] - inj);
                    }
                    xv[j] * mk + inj * (1.0 - mk)
                })
                .collect();
            let sigma_v = s.max(1e-6);
            let sigma_a = time_shift_sigma(sigma_v as f64, d.schedule.shift_video as f64, d.schedule.shift_audio as f64) as f32;
            let factor = (sigma_v / sigma_a) / scale;
            let xa2: Vec<f32> = (0..xa.len()).map(|j| {
                let mk = p.mask_a[j % at];
                xa[j] * mk + li_a[j] * factor * (1.0 - mk)
            }).collect();
            let (dv, da) = d.denoised(&xv2, &xa2, s, between)?;
            let dv = (0..dv.len()).map(|j| dv[j] * p.mask_v[j % n] + p.source_v[j] * (1.0 - p.mask_v[j % n])).collect::<Vec<f32>>();
            let da = (0..da.len()).map(|j| da[j] * p.mask_a[j % at] + li_a[j] * (1.0 - p.mask_a[j % at])).collect::<Vec<f32>>();
            Ok((dv, da))
        }
        _ => d.denoised(xv, xa, s, between),
    }
}

/// `sample_masked` with any of the shared samplers (ComfyUI's, nextsycl_diffusion::samplers): the video and the
/// carried audio stepped as one vector; `seed` seeds the stochastic samplers' draws. Euler takes the path above.
#[allow(clippy::too_many_arguments)]
pub fn sample_with(
    d: &mut Denoiser,
    sampler: nextsycl_diffusion::Sampler,
    noise_v: &[f32],
    noise_a: &[f32],
    sigmas: &[f32],
    inpaint: Option<&Inpaint>,
    seed: u64,
    on_step: OnStep,
    between: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if sampler == nextsycl_diffusion::Sampler::Euler {
        return sample_masked(d, noise_v, noise_a, sigmas, inpaint, on_step, between);
    }
    let scale = d.schedule.audio_scale;
    let nv = noise_v.len();
    let (s0, s0_a) = start_scales(d, sigmas[0]);
    let x: Vec<f32> = noise_v.iter().map(|n| n * s0).chain(noise_a.iter().map(|n| n * s0_a)).collect();
    let step = std::cell::Cell::new(0usize);
    let last = std::cell::RefCell::new((Vec::new(), Vec::new()));
    let failed = std::cell::RefCell::new(None::<Error>);
    let mut model = |x: &[f32], s: f32| -> std::result::Result<Vec<f32>, String> {
        let i = step.get();
        let (dv, da) = estimate(d, &x[..nv], &x[nv..], s, inpaint, noise_v, &mut |b| between(i, b)).map_err(|e| e.0)?;
        let out = dv.iter().chain(&da).copied().collect();
        *last.borrow_mut() = (dv, da);
        Ok(out)
    };
    let mut rng = crate::rng::Rng::new(seed ^ 0x5eed_5a3d);
    let mut noise = |m: usize| -> Vec<f32> { (0..m).map(|_| rng.normal()).collect() };
    let mut progress = |i: usize| {
        step.set(i + 1);
        if failed.borrow().is_none() {
            let l = last.borrow();
            if let Err(e) = on_step(i, &l.0, &l.1) {
                *failed.borrow_mut() = Some(e);
            }
        }
    };
    let out = nextsycl_diffusion::samplers::sample(sampler, &mut model, x, sigmas, &mut noise, &mut progress).map_err(Error);
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    let out = out?;
    let lastsig = *sigmas.last().unwrap_or(&0.0);
    let k = if lastsig > 0.0 { 1.0 / (1.0 - lastsig) } else { 1.0 };
    let xv = out[..nv].iter().map(|v| v * k).collect();
    let xa = out[nv..].iter().map(|v| v * k / scale).collect();
    Ok((xv, xa))
}

/// The outer parts must fit the blocks they were loaded with.
pub fn check_fits(cfg: &Config, o: &Outer) -> Result<()> {
    if o.video_patch.outputs() != cfg.hidden || o.audio_patch.outputs() != cfg.hidden || o.final_w.len() != 2 * cfg.hidden * cfg.t_dim {
        return Err(Error("the patch projections or the final layer do not fit the blocks".into()));
    }
    if o.inv_freq.len() * 6 != cfg.rot_dim {
        return Err(Error("the rotation frequencies do not fit the blocks".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_round_trip() {
        let (c, t, h, w) = (3, 2, 4, 6);
        let v: Vec<f32> = (0..c * t * h * w).map(|i| i as f32).collect();
        let rows = patchify(&v, c, t, h, w);
        // row 0 is the top-left patch of frame 0; its first four features are channel 0's 2x2
        assert_eq!(&rows[..4], &[0.0, 1.0, 6.0, 7.0]);
        assert_eq!(unpatchify(&rows, c, t, h, w), v);
        let a: Vec<f32> = (0..4 * 2 * 5).map(|i| i as f32).collect();
        let r = pack_audio(&a, 4, 5);
        // row 1 = left channel, frame 1: a[c, 0, 1] for c in 0..4
        assert_eq!(&r[4..8], &[1.0, 11.0, 21.0, 31.0]);
        assert_eq!(unpack_audio(&r, 4, 5), a);
    }

    #[test]
    fn control_residuals_skip_the_sound_and_on_request_the_references() {
        // Ref2VA + ControlNet: three reference pictures (one of another size) and a clip reference with sound, packed
        // between the text and the targets; with on_refs off the residuals reach the text and the target video only
        use crate::layout::RefBlock;
        let refs = [RefBlock::Image { h: 30, w: 52 }, RefBlock::Image { h: 30, w: 52 }, RefBlock::Image { h: 32, w: 32 },
                    RefBlock::Video { t: 2, h: 30, w: 52, audio_t: 5 }];
        let l = Layout::new(40, 3, 30, 52, 25, &[], &refs).unwrap();
        let kept = Denoiser::control_kept(&l, false);
        let covered = |row: usize| kept.iter().any(|(a, n)| (*a..a + n).contains(&row));
        for s in &l.segments {
            let skip = matches!(s.kind, Kind::RefImg | Kind::RefAudio | Kind::Audio | Kind::CondAudio);
            assert!((s.start..s.stop).all(|r| covered(r) == skip), "{:?} rows {}..{}", s.kind, s.start, s.stop);
        }
        let video = l.segment(Kind::Video).unwrap();
        assert_eq!(video.stop, l.tokens(), "the target video is the sequence's tail");
        assert_eq!(kept.iter().filter(|(a, _)| l.segments.iter().any(|s| s.start == *a && s.kind == Kind::RefImg)).count(), 4);
        // the plain model: only the sound kept
        let plain = Layout::new(40, 3, 30, 52, 25, &[], &[]).unwrap();
        assert_eq!(Denoiser::control_kept(&plain, false), vec![(plain.segment(Kind::Audio).unwrap().start, 50)]);
        // on_refs (the default: ComfyUI's and nextcuda's placement): the reference pictures' rows get them too, never the sound's
        let on = Denoiser::control_kept(&l, true);
        assert!(on.iter().all(|(a, _)| l.segments.iter().any(|s| s.start == *a && matches!(s.kind, Kind::RefAudio | Kind::Audio))), "{on:?}");
    }

    #[test]
    fn sigma_schedule_matches_the_reference() {
        // the reference's 8-step schedule at shift 12 (from a run dump)
        let want = [1.0, 0.988_235_3, 0.972_973, 0.952_381, 0.923_076_9, 0.878_048_8, 0.8, 0.631_578_9, 0.0];
        let got = sigmas(8, 12.0);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }

    #[test]
    fn pika_flex_knots_go_through_the_video_shift() {
        // Pika H3 Flex: knots 1000/750/500/250/100/40/0 at video shift 12
        let got: Vec<f32> = [1000.0, 750.0, 500.0, 250.0, 100.0, 40.0, 0.0].iter().map(|k| shifted(k / 1000.0, 12.0)).collect();
        let want = [1.0, 0.972_973, 0.923_076_9, 0.8, 0.571_428_6, 0.333_333_3, 0.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?}");
        }
    }
}
