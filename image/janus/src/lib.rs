//! Janus-Pro-7B (DeepSeek, MIT code / DeepSeek model license) text to image, after deepseek-ai/Janus's
//! generation_inference.py: the language model reads `<|User|>: PROMPT\n\n<|Assistant|>:<begin_of_image>` and writes
//! 24 x 24 picture tokens one at a time - each step's last hidden state through the generation head (a linear, GELU, a
//! linear to the 16,384 codes), classifier-free guidance against the same prompt with its text replaced by padding
//! (logits = uncond + cfg (cond - uncond), cfg 5), a draw at temperature 1; the code's row of the generation embedding
//! (16,384 x 8) through the generation aligner (a linear, GELU, a linear to 4,096) is the next input. LlamaGen's VQ-16
//! decoder makes the 384 x 384 picture of the grid (`vq`).
//!
//! The language model is `lm` (the Q4_K_M GGUF of the LM part expanded to half on the shared diffusion kernels), the
//! conditional and unconditional rows of a picture in one pass. The generation head, aligner, embedding and the VQ
//! decoder come from the release's first checkpoint shard (`pytorch_model-00001-of-00002.bin`, read without Python):
//! the aligner over the whole embedding is computed once at load (a table of 16,384 input rows), the head in float32,
//! the decoder in half.

pub mod check;
mod ffi;
pub mod lm;
pub mod vq;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{Dt, Nsd};
use nextsycl_gguf::Gguf;
use nextsycl_image::{At, Defaults, EngineOption, Error, Gpu, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule,
                     Step};
use nextsycl_tok::Tokenizer;

pub const ARCH: &str = "janus-pro";
const NAME: &str = "Janus-Pro";
/// the roles: the language model's GGUF, the release's checkpoint shard with the generation parts
pub const ROLES: &[&str] = &["lm", "gen"];
/// a picture token covers 16 x 16 pixels; the model was trained on 24 x 24 of them (384 x 384)
const PATCH: u32 = 16;
const NATIVE: u32 = 384;
const CFG: f32 = 5.0;
const PAD: u32 = 100015;
const BEGIN_IMAGE: &str = "<begin_of_image>";

const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "temperature", env: "NS_JANUS_TEMPERATURE", value: "T", help: "the picture tokens' sampling temperature (default 1, the release's)", at: At::Request },
];

pub fn kind() -> ImageKind {
    ImageKind {
        archs: &[ARCH],
        name: "Janus-Pro (DeepSeek's unified model: its 7B language model writes 24 x 24 picture tokens with guidance, LlamaGen's VQ-16 decoder; Rust + SYCL)",
        roles: ROLES,
        load,
        options: OPTIONS,
    }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Ok(Box::new(Janus::load(files, gpus, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// The prompt as Janus's generation reads it (its `deepseek` format with no system prompt, then the picture's start)
pub fn template(prompt: &str) -> String {
    format!("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><|User|>: {prompt}\n\n<|Assistant|>:{BEGIN_IMAGE}")
}

/// A float32 matrix [rows][cols] on the GPU and its bias [rows]
pub(crate) struct Lin {
    w: DevBuf,
    b: DevBuf,
    rows: usize,
    cols: usize,
}

/// What a request's time went to, seconds
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    /// the two prompts through the language model
    pub prefill: f64,
    /// the 576 steps: the language model's one-row passes
    pub lm: f64,
    /// the head's two rows and the draw
    pub head: f64,
    /// the VQ decoder
    pub vq: f64,
    /// the most card memory in use while the tokens were drawn (bytes; the card's own count, sampled once a row)
    pub used: u64,
}

pub struct Janus {
    pub(crate) lm: lm::Lm,
    tok: Tokenizer,
    pub(crate) nsd: Nsd,
    gpu: Arc<Gpu>,
    /// the generation aligner over every code: the input row of each, float32 [codes][n_embd]
    pub(crate) table: DevBuf,
    head1: Lin,
    head2: Lin,
    pub(crate) vq: vq::Vq,
    load_s: f64,
    busy: Mutex<()>,
    last: Mutex<Times>,
    /// the last picture's codes (a check saves them for the reference)
    pub(crate) codes: Mutex<Vec<u32>>,
}

/// xorshift64* from a seed (splitmix64'd so near seeds differ)
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Janus {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Janus> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let f = Gguf::open(role(files, "lm")?).map_err(ge)?;
        let tok = Tokenizer::from_gguf(&f).map_err(Error)?;
        let nsd = Nsd::new(&gpu)?;
        let lm = lm::Lm::load(f, &nsd, log)?;
        let st = nextsycl_gguf::pthst::open(role(files, "gen")?).map_err(ge)?;
        let ne = lm.g.n_embd;
        let lin = |p: &str| -> Result<Lin> {
            let t = st.need(&format!("{p}.weight")).map_err(ge)?;
            let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
            Ok(Lin { w: DevBuf::from_f32(&gpu, &st.f32(&format!("{p}.weight")).map_err(ge)?)?, b: DevBuf::from_f32(&gpu, &st.f32(&format!("{p}.bias")).map_err(ge)?)?,
                     rows, cols })
        };
        let head1 = lin("gen_head.output_mlp_projector")?;
        let head2 = lin("gen_head.vision_head")?;
        let al0 = lin("gen_aligner.layers.0")?;
        let al2 = lin("gen_aligner.layers.2")?;
        let emb = st.need("gen_embed.weight").map_err(ge)?;
        let (codes, edim) = (emb.shape[0] as usize, emb.shape[1] as usize);
        if head1.cols != ne || head2.cols != head1.rows || head2.rows != codes || al0.cols != edim || al2.rows != ne || al2.cols != al0.rows {
            return Err(Error(format!("{ARCH}: the generation head / aligner / embedding do not fit a language model of {ne}")));
        }
        // the aligner over the whole embedding, once: table [codes][ne] = W2 gelu(W0 e + b0) + b2
        let e = DevBuf::from_f32(&gpu, &st.f32("gen_embed.weight").map_err(ge)?)?;
        let mid = DevBuf::f32(&gpu, codes * al0.rows)?;
        nsd.linear(e.ptr(), Dt::F32, codes, edim, al0.w.ptr(), al0.rows, al0.b.ptr(), mid.ptr(), Dt::F32)?;
        nsd.gelu(mid.ptr(), Dt::F32, codes * al0.rows, false)?;
        let table = DevBuf::f32(&gpu, codes * ne)?;
        nsd.linear(mid.ptr(), Dt::F32, codes, al2.cols, al2.w.ptr(), ne, al2.b.ptr(), table.ptr(), Dt::F32)?;
        nsd.wait()?;
        drop((mid, e, al0, al2));
        let vq = vq::Vq::load(&st, &nsd)?;
        if vq.codes() != codes {
            return Err(Error(format!("{ARCH}: a codebook of {} for a head of {codes}", vq.codes())));
        }
        log(format!("janus-pro: generation head, aligner table ({codes} codes) and VQ decoder ({:.0} MB) on {} in {:.1} s", vq.bytes as f64 / 1e6, gpu.name,
                    t0.elapsed().as_secs_f64()));
        Ok(Janus { lm, tok, nsd, gpu, table, head1, head2, vq, load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()), last: Mutex::new(Times::default()), codes: Mutex::new(Vec::new()) })
    }

    /// The generation head over rows h [n][n_embd] on the GPU: logits [n][codes] on the host
    pub(crate) fn head(&self, h: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let nsd = &self.nsd;
        let mid = DevBuf::f32(&self.gpu, n * self.head1.rows)?;
        nsd.linear(h.ptr(), Dt::F32, n, self.head1.cols, self.head1.w.ptr(), self.head1.rows, self.head1.b.ptr(), mid.ptr(), Dt::F32)?;
        nsd.gelu(mid.ptr(), Dt::F32, n * self.head1.rows, false)?;
        let out = DevBuf::f32(&self.gpu, n * self.head2.rows)?;
        nsd.linear(mid.ptr(), Dt::F32, n, self.head2.cols, self.head2.w.ptr(), self.head2.rows, self.head2.b.ptr(), out.ptr(), Dt::F32)?;
        nsd.wait()?;
        out.to_f32()
    }

    /// The conditional prompt's ids and the unconditional's (its text padded out)
    pub fn prompt_ids(&self, prompt: &str) -> Result<(Vec<u32>, Vec<u32>)> {
        let cond = self.tok.encode(&template(prompt));
        if cond.len() < 3 {
            return Err(Error("the prompt's tokens".into()));
        }
        if cond.len() > 600 {
            return Err(Error(format!("the prompt is {} tokens (at most about 570)", cond.len())));
        }
        let mut uncond = cond.clone();
        let last = uncond.len() - 1;
        uncond[1..last].iter_mut().for_each(|t| *t = PAD);
        Ok((cond, uncond))
    }

    /// One draw from softmax((uncond + cfg (cond - uncond)) / temp) over the codes
    fn draw(c: &[f32], u: &[f32], cfg: f32, temp: f32, rng: &mut Rng) -> u32 {
        let l: Vec<f64> = c.iter().zip(u).map(|(c, u)| ((*u + cfg * (*c - *u)) / temp.max(1e-4)) as f64).collect();
        let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = l.iter().map(|v| (v - mx).exp()).collect();
        let sum: f64 = p.iter().sum();
        let mut r = rng.f64() * sum;
        for (j, pj) in p.iter().enumerate() {
            if r < *pj {
                return j as u32;
            }
            r -= pj;
        }
        c.len() as u32 - 1
    }

    /// One picture's grid of side x side codes, sampled with guidance `cfg` at `temp`
    #[allow(clippy::too_many_arguments)]
    fn tokens(&self, prompt: &str, side: usize, cfg: f32, temp: f32, seed: u64, t: &mut Times, progress: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<u32>> {
        let (cond, uncond) = self.prompt_ids(prompt)?;
        let total = side * side;
        let ctx = cond.len() + total + 1;
        let (mut sc, mut su) = (self.lm.session(ctx)?, self.lm.session(ctx)?);
        let ne = self.lm.g.n_embd;
        let codes = self.head2.rows;
        let mut rng = Rng::new(seed);
        let mut out = Vec::with_capacity(total);
        let t0 = Instant::now();
        let all: Vec<u32> = cond.iter().chain(&uncond).copied().collect();
        let x = self.lm.embed(&self.nsd, &all)?;
        let mut h = self.lm.run(&self.nsd, &mut [&mut sc, &mut su], &[cond.len(), uncond.len()], &x, &mut lm::quiet)?;
        self.gpu.sync()?;
        t.prefill += t0.elapsed().as_secs_f64();
        let rows = DevBuf::f32(&self.gpu, 2 * ne)?;
        for k in 0..total {
            let t1 = Instant::now();
            let logits = self.head(&h, 2)?;
            let y = Self::draw(&logits[..codes], &logits[codes..], cfg, temp, &mut rng);
            out.push(y);
            t.head += t1.elapsed().as_secs_f64();
            if (k + 1) % side == 0 {
                if let Ok((total, Some(free))) = self.gpu.memory() {
                    t.used = t.used.max(total.saturating_sub(free));
                }
                progress((k + 1) / side)?;
            }
            if k + 1 < total {
                let t2 = Instant::now();
                for s in 0..2 {
                    rows.copy_within(s * ne * 4, &self.table, y as usize * ne * 4, ne * 4)?;
                }
                h = self.lm.run(&self.nsd, &mut [&mut sc, &mut su], &[1, 1], &rows, &mut lm::quiet)?;
                self.gpu.sync()?;
                t.lm += t2.elapsed().as_secs_f64();
            }
        }
        Ok(out)
    }

    /// The last request's per-stage seconds
    pub fn times(&self) -> Times {
        *self.last.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl ImageEngine for Janus {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: NATIVE, height: NATIVE, steps: (NATIVE / PATCH) * (NATIVE / PATCH), cfg: CFG, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn samplers(&self) -> Vec<Sampler> {
        Vec::new()
    }
    fn schedules(&self) -> Vec<Schedule> {
        Vec::new()
    }
    fn guidance(&self) -> bool {
        true
    }
    fn shift(&self) -> bool {
        false
    }
    fn grid(&self) -> u32 {
        PATCH
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    /// the steps are the picture's tokens, set by its size
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        let s = req.width.unwrap_or(NATIVE) / PATCH;
        s * s
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        if req.edit.is_some() {
            return Err(Error(format!("{NAME} makes pictures from text only here (its picture understanding - SigLIP and its aligner - is not ported)")));
        }
        if req.negative.as_deref().is_some_and(|n| !n.trim().is_empty()) {
            return Err(Error(format!("{NAME} takes no negative prompt: its guidance is against the prompt with its text padded out")));
        }
        if !req.loras.is_empty() {
            return Err(Error(format!("{NAME} takes no LoRAs")));
        }
        if req.rgba {
            return Err(Error(format!("{NAME} makes opaque pictures (RGB): no rgba")));
        }
        let (w, h) = (req.width.unwrap_or(NATIVE), req.height.unwrap_or(NATIVE));
        if w != h || w % PATCH != 0 || !(256..=512).contains(&w) {
            return Err(Error(format!("{w}x{h}: square, a multiple of {PATCH} from 256 to 512 ({NAME} is made for {NATIVE}x{NATIVE}; other sizes are a grid it was not trained on)")));
        }
        let cfg = req.cfg.unwrap_or(CFG);
        if !(0.0..=20.0).contains(&cfg) {
            return Err(Error(format!("cfg {cfg}: 0 to 20 (the release's is {CFG})")));
        }
        let temp: f32 = match req.extra.get("temperature") {
            Some(v) => v.parse().map_err(|_| Error(format!("temperature {v:?}: a number")))?,
            None => std::env::var("NS_JANUS_TEMPERATURE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
        };
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(Error("prompt: what to draw".into()));
        }
        let side = (w / PATCH) as usize;
        let n = req.n.clamp(1, 4);
        let of = (side * side) as u32;
        let tag = |e: Error| e;
        let mut out = Vec::new();
        let mut t = Times::default();
        for p in 0..n {
            progress(Step { picture: p, at: 0, of, seconds: t0.elapsed().as_secs_f64() })?;
            let grid = self.tokens(prompt, side, cfg, temp, req.seed.wrapping_add(p as u64), &mut t, &mut |row| {
                progress(Step { picture: p, at: (row * side) as u32, of, seconds: t0.elapsed().as_secs_f64() })
            }).map_err(tag)?;
            *self.codes.lock().unwrap_or_else(|p| p.into_inner()) = grid.clone();
            let t3 = Instant::now();
            let (rgb, px) = self.vq.decode(&self.nsd, &grid, side).map_err(tag)?;
            t.vq += t3.elapsed().as_secs_f64();
            out.push(Picture { width: px as u32, height: px as u32, channels: 3, data: rgb });
        }
        *self.last.lock().unwrap_or_else(|p| p.into_inner()) = t;
        if std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu") {
            if let Ok(Some(s)) = ffi::silo() {
                let mut ms = 0f64;
                // SAFETY: the engine's GPU; an out-pointer to a local.
                ffi::check(unsafe { (s.profile_report)(self.gpu.raw(), &mut ms) }, "profile")?;
                eprintln!("{ARCH}: the silo's kernels {ms:.1} ms of device time");
            }
        }
        eprintln!("{ARCH}: {n} picture(s) {w}x{h}, {} tokens each, cfg {cfg}, temperature {temp}: prefill {:.2} s, lm steps {:.2} s, head {:.2} s, vq decode {:.2} s, total {:.2} s, card in use {:.2} GiB (0: the driver does not say)",
                  side * side, t.prefill, t.lm, t.head, t.vq, t0.elapsed().as_secs_f64(), t.used as f64 / (1u64 << 30) as f64);
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        let lm = if self.lm.on_silo() { "Q4_K_M blocks on the silo's two-row products" } else { "Q4_K_M expanded to half" };
        vec![format!("{ARCH} in Rust and SYCL on {}: the 7B language model ({lm}, {:.1} GiB), the generation head and aligner in float32, LlamaGen's VQ-16 decoder in half",
                     self.gpu.name, self.lm.bytes as f64 / (1u64 << 30) as f64)]
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_prompt_is_janus_generation_format() {
        assert_eq!(super::template("a cat"), "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><|User|>: a cat\n\n<|Assistant|>:<begin_of_image>");
    }

    #[test]
    fn the_draw_follows_the_guided_logits() {
        // cfg 0: the unconditional row alone; a peaked row is drawn whatever the draw
        let mut rng = super::Rng::new(1);
        let (c, u) = ([0.0, 0.0, 0.0], [0.0, 50.0, 0.0]);
        assert_eq!(super::Janus::draw(&c, &u, 0.0, 1.0, &mut rng), 1);
        // cfg 1: the conditional row
        let (c, u) = ([0.0, 0.0, 60.0], [0.0, 50.0, 0.0]);
        assert_eq!(super::Janus::draw(&c, &u, 1.0, 1.0, &mut rng), 2);
    }
}
