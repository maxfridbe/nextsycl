//! SparseDiT and PixelAttentionDecoder. DreamTechAI/Direct3D-V3 9e5dbb76,
//! direct3d/models/{sparse_dit,sparse_atten,decoder}.py, MIT (docs/direct3d/LICENSE).
use super::{
    w::{ptr, St},
    Ctx, DevBuf, Dt, Error, Result,
};
use std::{collections::BTreeMap, path::Path, ptr::null};
const D: usize = 1536;
const CONTEXT: usize = 5120;
const PATCH: usize = 512;

#[derive(Clone, Copy)]
pub struct Config {
    pub depth: usize,
    pub pixels: usize,
    pub channels: usize,
    dt: Dt,
}
// Match autocast for the time embedding and the SDF scheduler. The texture
// scheduler explicitly promotes clean predictions to float32.
fn rounded(value: f32, dt: Dt) -> f32 {
    match dt {
        Dt::BF16 => {
            let bits = value.to_bits();
            f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
        }
        Dt::F16 => nextsycl_gguf::safetensors::f16_to_f32(nextsycl_gguf::quant::f32_to_f16(value)),
        _ => value,
    }
}
impl Config {
    fn schema(self) -> BTreeMap<String, Vec<usize>> {
        let mut tensors = BTreeMap::new();
        let mut add = |p: &str, n: usize, k: usize, bias: bool| {
            tensors.insert(
                format!("{p}.weight"),
                if k == 0 { vec![n] } else { vec![n, k] },
            );
            if bias {
                tensors.insert(format!("{p}.bias"), vec![n]);
            }
        };
        add("x_embedder", D, PATCH * self.channels, true);
        add("t_embedder.mlp.0", 4 * D, D, true);
        add("t_embedder.mlp.2", D, 4 * D, true);
        add("decoder.input_proj", self.pixels, self.channels, true);
        add(
            "decoder.final_layer.linear",
            self.channels,
            self.pixels,
            true,
        );
        for i in 0..self.depth + 2 {
            let pixel = i >= self.depth;
            let (p, c) = if pixel {
                (
                    format!("decoder.res_blocks.{}", i - self.depth),
                    self.pixels,
                )
            } else {
                (format!("blocks.{i}"), D)
            };
            for n in 1..=if pixel { 2 } else { 3 } {
                add(&format!("{p}.norm{n}"), c, 0, true)
            }
            if pixel {
                add(&format!("{p}.compact_proj"), D, PATCH * c, true);
                add(&format!("{p}.compact_unproj"), PATCH * c, D, true);
            } else if i > self.depth / 2 {
                add(&format!("{p}.skip_norm"), D, 0, true);
                add(&format!("{p}.skip_linear"), D, 2 * D, true);
            }
            add(
                &format!("{p}.adaLN_modulation.1"),
                6 * c * if pixel { PATCH } else { 1 },
                D,
                true,
            );
            add(&format!("{p}.mlp.fc1"), 4 * c, c, true);
            add(&format!("{p}.mlp.fc2"), c, 4 * c, true);
            for a in 1..=if pixel { 1 } else { 2 } {
                let h = format!("{p}.attn{a}");
                for role in ["q", "k", "v"] {
                    add(
                        &format!("{h}.to_{role}"),
                        D,
                        if a == 1 || role == "q" { D } else { CONTEXT },
                        false,
                    );
                }
                for role in ["q", "k"] {
                    add(&format!("{h}.{role}_norm"), 96, 0, false)
                }
                add(&format!("{h}.out_proj"), D, D, true);
            }
        }
        tensors
    }
    fn inspect(f: &St, resolution: usize, texture: bool) -> Result<(Self, &'static str)> {
        if !matches!(resolution, 512 | 1024 | 1536) || texture && resolution != 1024 {
            return Err("Unsupported Direct3D checkpoint resolution".into());
        }
        let pre = ["", "model.", "model.model."]
            .into_iter()
            .find(|p| f.has(&format!("{p}x_embedder.weight")))
            .ok_or_else(|| Error(format!("{}: no Direct3D x_embedder", f.path())))?;
        let v11 = f.has(&format!("{pre}blocks.21.norm1.weight"));
        if texture && !v11 {
            return Err("Direct3D 1.0 has no albedo model".into());
        }
        let cfg = Self {
            depth: if v11 { 22 } else { 17 },
            pixels: if v11 && !texture { 4 } else { 8 },
            channels: if texture { 3 } else { 1 },
            dt: if v11 { Dt::BF16 } else { Dt::F16 },
        };
        let schema = cfg.schema();
        let length = f.0.path.metadata().map_err(|e| Error(e.to_string()))?.len();
        for (name, shape) in schema {
            let key = format!("{pre}{name}");
            let t = f.0.need(&key).map_err(|e| Error(e.0))?;
            let unit = match t.dtype.as_str() {
                "F32" => 4,
                "F16" | "BF16" => 2,
                _ => 0,
            };
            if unit == 0
                || f.shape(&key)? != shape
                || t.bytes != unit * t.elements()
                || t.offset.checked_add(t.bytes).is_none_or(|n| n > length)
            {
                return Err(Error(format!(
                    "{}: {key} expected complete float tensor {shape:?}",
                    f.path()
                )));
            }
        }
        Ok((cfg, pre))
    }
}
struct Window {
    order: DevBuf,
    ranges: Vec<(usize, usize)>,
}
struct Layout {
    phase: DevBuf,
    windows: [Window; 2],
    n: usize,
}

fn partition(coords: &[[i32; 3]], side: i32, shift: i32) -> (Vec<i32>, Vec<(usize, usize)>) {
    let key = |i: &i32| coords[*i as usize].map(|v| (v + shift) / side);
    let mut order: Vec<i32> = (0..coords.len() as i32).collect();
    order.sort_by_key(key);
    let mut start = 0;
    let ranges = order
        .chunk_by(|a, b| key(a) == key(b))
        .map(|chunk| {
            let r = (start, chunk.len());
            start += chunk.len();
            r
        })
        .collect();
    (order, ranges)
}
impl Layout {
    fn new(cx: &Ctx, coords: &[[i32; 3]], res: usize) -> Result<Self> {
        let n = coords.len();
        if n == 0
            || n > i32::MAX as usize
            || coords
                .iter()
                .flatten()
                .any(|&u| u < 0 || u as usize >= res / 8)
        {
            return Err("Direct3D patch coordinates out of bounds".into());
        }
        let side = res as i32 / 16;
        let win = |shift| -> Result<Window> {
            let (p, ranges) = partition(coords, side, shift);
            let order = DevBuf::new(&cx.gpu, n * 4)?;
            order.write(
                0,
                &p.into_iter().flat_map(i32::to_ne_bytes).collect::<Vec<_>>(),
            )?;
            Ok(Window { order, ranges })
        };
        let mut phase = Vec::with_capacity(n * 96);
        for &v in coords.iter().flatten() {
            for j in 0..16 {
                let t = v as f32 / 10000f32.powf(j as f32 / 16.);
                phase.extend([t.cos(), t.sin()]);
            }
        }
        Ok(Self {
            phase: DevBuf::from_f32(&cx.gpu, &phase)?,
            windows: [win(0)?, win(side / 2)?],
            n,
        })
    }
}
struct Weight {
    data: DevBuf,
    shape: Vec<usize>,
}
pub struct Stage<'a> {
    cx: &'a Ctx,
    pub(super) cfg: Config,
    w: BTreeMap<String, Weight>,
    layout: Layout,
}
pub fn inspect(path: &Path, res: usize, texture: bool) -> Result<Config> {
    Ok(Config::inspect(&St::open(path)?, res, texture)?.0)
}
impl<'a> Stage<'a> {
    pub fn load(
        cx: &'a Ctx,
        path: &Path,
        res: usize,
        texture: bool,
        coords: &[[i32; 3]],
    ) -> Result<Self> {
        let f = St::open(path)?;
        let (cfg, pre) = Config::inspect(&f, res, texture)?;
        let mut w = BTreeMap::new();
        // At peak, encoder skips, both attention permutations and the MLP scratch.
        // Pixels run in slabs. Leave headroom for oneDNN and the queue.
        let need = (5u64 << 30) + coords.len() as u64 * 96 * 1024;
        let free = cx.gpu.free_or_guess()?;
        if need > free {
            return Err(Error(format!("no room: Direct3D {res} wants {need} bytes for {} patches, {free} available. Lower max-tokens.",coords.len())));
        }
        let layout = Layout::new(cx, coords, res)?;
        for (name, shape) in cfg.schema() {
            let n = shape.iter().product();
            let key = format!("{pre}{name}");
            let t = f.0.need(&key).map_err(|e| Error(e.0))?;
            // Publisher matrices are F32. Upload the checked tensor bytes directly,
            // avoiding a second full host allocation before the SYCL conversion.
            let src = if t.dtype == "F32" && cfg!(target_endian = "little") {
                let src = DevBuf::new(&cx.gpu, n * 4)?;
                src.write(0, &f.0.read(t).map_err(|e| Error(e.0))?)?;
                src
            } else {
                DevBuf::from_f32(&cx.gpu, &f.vec_n(&key, n)?)?
            };
            let data = if shape.len() == 1 {
                src
            } else {
                cx.cast(&src, Dt::F32, cfg.dt)?
            };
            w.insert(name, Weight { data, shape });
        }
        cx.gpu.sync()?;
        Ok(Self { cx, cfg, w, layout })
    }
    fn buf(&self, n: usize) -> Result<DevBuf> {
        DevBuf::new(&self.cx.gpu, n * 2)
    }
    fn get(&self, name: &str) -> &DevBuf {
        &self.w[name].data
    }
    pub(super) fn upload(&self, v: &[f32]) -> Result<DevBuf> {
        self.cx
            .cast(&DevBuf::from_f32(&self.cx.gpu, v)?, Dt::F32, self.cfg.dt)
    }
    fn linear(&self, name: &str, x: &DevBuf) -> Result<DevBuf> {
        let w = &self.w[&format!("{name}.weight")];
        let (n, k) = (w.shape[0], w.shape[1]);
        if !x.len.is_multiple_of(k * 2) {
            return Err(Error(format!("{name}: input must have width {k}")));
        }
        let m = x.len / (k * 2);
        let out = self.buf(m * n)?;
        let bias = self.w.get(&format!("{name}.bias")).map(|w| &w.data);
        self.cx.nsd.linear(
            x.ptr(),
            self.cfg.dt,
            m,
            k,
            w.data.ptr(),
            n,
            ptr(bias),
            out.ptr(),
            self.cfg.dt,
        )?;
        Ok(out)
    }
    fn norm(&self, name: &str, x: &DevBuf, c: usize) -> Result<DevBuf> {
        let out = self.buf(x.len / 2)?;
        let affine = |suffix: &str| {
            if name.is_empty() {
                null()
            } else {
                self.get(&format!("{name}.{suffix}")).ptr().cast_const()
            }
        };
        self.cx.nsd.layer_norm(
            x.ptr(),
            self.cfg.dt,
            x.len / (2 * c),
            c,
            affine("weight"),
            affine("bias"),
            1e-6,
            out.ptr(),
            self.cfg.dt,
        )?;
        Ok(out)
    }
    fn silu(&self, x: &DevBuf) -> Result<DevBuf> {
        let out = self.buf(x.len / 2)?;
        self.cx.k.modulate(&out, Some(x), None, self.cfg.dt, D, 0)?;
        Ok(out)
    }
    fn mlp(&self, p: &str, x: &DevBuf, first: &str, second: &str) -> Result<DevBuf> {
        let h = self.linear(&format!("{p}.{first}"), x)?;
        self.cx.nsd.gelu(h.ptr(), self.cfg.dt, h.len / 2, false)?;
        self.linear(&format!("{p}.{second}"), &h)
    }
    fn attn(&self, p: &str, x: &DevBuf, context: Option<&DevBuf>) -> Result<DevBuf> {
        let dt = self.cfg.dt;
        let n = self.layout.n;
        let q = self.linear(&format!("{p}.to_q"), x)?;
        let k = self.linear(&format!("{p}.to_k"), context.unwrap_or(x))?;
        let v = self.linear(&format!("{p}.to_v"), context.unwrap_or(x))?;
        let cs = if context.is_none() {
            Some(&self.layout.phase)
        } else {
            None
        };
        self.cx
            .k
            .qk(&q, dt, cs, self.get(&format!("{p}.q_norm.weight")))?;
        self.cx
            .k
            .qk(&k, dt, cs, self.get(&format!("{p}.k_norm.weight")))?;
        let out = self.buf(n * D)?;
        let kv = k.len / (D * 2);
        let width = if context.is_some() { 2048 } else { 1024 };
        let (pq, pk, pv, pa) = (
            self.buf(n * width)?,
            self.buf(kv * width)?,
            self.buf(kv * width)?,
            self.buf(n * width)?,
        );
        let pack = |part, order| -> Result<()> {
            for (src, dst, mode) in [(&q, &pq, 2), (&k, &pk, 0), (&v, &pv, 0)] {
                self.cx.k.heads(src, dst, dt, order, part, mode)?;
            }
            Ok(())
        };
        if context.is_some() {
            pack(2, None)?;
            self.cx.nsd.attention_qk(
                pq.ptr(),
                n,
                width,
                pk.ptr(),
                pv.ptr(),
                kv,
                width,
                Dt::F16,
                16,
                128,
                pa.ptr(),
                Dt::F16,
            )?;
            self.cx.k.heads(&pa, &out, dt, None, 2, 1)?;
        } else {
            for (part, win) in self.layout.windows.iter().enumerate() {
                pack(part, Some(&win.order))?;
                for &(row, len) in &win.ranges {
                    let at = |b: &DevBuf| b.ptr().wrapping_add(row * width * 2);
                    self.cx.nsd.attention_qk(
                        at(&pq),
                        len,
                        width,
                        at(&pk),
                        at(&pv),
                        len,
                        width,
                        Dt::F16,
                        8,
                        128,
                        at(&pa),
                        Dt::F16,
                    )?;
                }
                self.cx.k.heads(&pa, &out, dt, Some(&win.order), part, 1)?;
            }
        }
        self.linear(&format!("{p}.out_proj"), &out)
    }
    fn decode(&self, input: &DevBuf, state: &DevBuf) -> Result<Vec<f32>> {
        let (n, c, dt) = (self.layout.n, self.cfg.pixels, self.cfg.dt);
        let cond = self.silu(state)?;
        let pixels = self.linear("decoder.input_proj", input)?;
        let slab = |x: &DevBuf, start: usize, len: usize, width: usize| {
            x.view(start * width * 2, len * width * 2)
        };
        for i in 0..2 {
            let p = format!("decoder.res_blocks.{i}");
            let compact = self.buf(n * D)?;
            let params = |start, len| {
                self.linear(
                    &format!("{p}.adaLN_modulation.1"),
                    &slab(&cond, start, len, D)?,
                )
            };
            // Keep only compact tokens across slabs. Regenerate modulation in
            // the second pass (at 1536 a complete table can exceed 8 GiB).
            for start in (0..n).step_by(1024) {
                let len = (n - start).min(1024);
                let x = slab(&pixels, start, len, PATCH * c)?;
                let v = self.norm(&format!("{p}.norm1"), &x, c)?;
                self.cx
                    .k
                    .modulate(&v, None, Some(&params(start, len)?), dt, c, 0)?;
                let z = self.linear(&format!("{p}.compact_proj"), &v)?;
                compact.copy_within(start * D * 2, &z, 0, z.len)?;
            }
            let attended = self.attn(&format!("{p}.attn1"), &compact, None)?;
            for start in (0..n).step_by(1024) {
                let len = (n - start).min(1024);
                let x = slab(&pixels, start, len, PATCH * c)?;
                let m = params(start, len)?;
                let add = self.linear(
                    &format!("{p}.compact_unproj"),
                    &slab(&attended, start, len, D)?,
                )?;
                self.cx.k.modulate(&x, Some(&add), Some(&m), dt, c, 2)?;
                let v = self.norm(&format!("{p}.norm2"), &x, c)?;
                self.cx.k.modulate(&v, None, Some(&m), dt, c, 3)?;
                let y = self.mlp(&format!("{p}.mlp"), &v, "fc1", "fc2")?;
                self.cx.k.modulate(&x, Some(&y), Some(&m), dt, c, 5)?;
            }
        }
        let mut result = Vec::with_capacity(n * PATCH * self.cfg.channels);
        for start in (0..n).step_by(1024) {
            let x = slab(&pixels, start, (n - start).min(1024), PATCH * c)?;
            let y = self.linear("decoder.final_layer.linear", &self.norm("", &x, c)?)?;
            let v = self.cx.cast(&y, dt, Dt::F32)?.to_f32()?;
            if !v.iter().all(|f| f.is_finite()) {
                return Err("Non-finite Direct3D prediction".into());
            }
            result.extend(v.into_iter().map(|x| x.clamp(-1., 1.)));
        }
        Ok(result)
    }
    pub fn predict(
        &self,
        input: &[f32],
        t: f32,
        context: &DevBuf,
        mut tap: impl FnMut(usize, &DevBuf) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let (n, dt) = (self.layout.n, self.cfg.dt);
        if input.len() != n * PATCH * self.cfg.channels
            || context.len == 0
            || !context.len.is_multiple_of(2 * CONTEXT)
        {
            return Err("Direct3D latent or context dimensions".into());
        }
        let latent = self.upload(input)?;
        let mut state = self.linear("x_embedder", &latent)?;
        let mut emb = vec![0.; D];
        for j in 0..D / 2 {
            let f = -10000f32.ln() * j as f32 / (D / 2) as f32;
            let a = rounded(rounded(t, dt) * 1000., dt) * f.exp();
            emb[j] = a.sin();
            emb[j + D / 2] = a.cos();
        }
        let time = self.silu(&self.mlp("t_embedder.mlp", &self.upload(&emb)?, "0", "2")?)?;
        let mut skips = Vec::<DevBuf>::new();
        for i in 0..self.cfg.depth {
            let p = format!("blocks.{i}");
            if i > self.cfg.depth / 2 {
                let prev = skips.pop().ok_or("missing skip")?;
                let both = self.buf(n * D * 2)?;
                both.copy_2d(0, 4 * D, &prev, 0, 2 * D, 2 * D, n)?;
                both.copy_2d(2 * D, 4 * D, &state, 0, 2 * D, 2 * D, n)?;
                state = self.norm(
                    &format!("{p}.skip_norm"),
                    &self.linear(&format!("{p}.skip_linear"), &both)?,
                    D,
                )?;
            }
            let m = self.linear(&format!("{p}.adaLN_modulation.1"), &time)?;
            {
                let x = self.norm(&format!("{p}.norm1"), &state, D)?;
                self.cx.k.modulate(&x, None, Some(&m), dt, D, 0)?;
                let y = self.attn(&format!("{p}.attn1"), &x, None)?;
                self.cx.k.modulate(&state, Some(&y), Some(&m), dt, D, 2)?;
            }
            {
                let x = self.norm(&format!("{p}.norm2"), &state, D)?;
                let y = self.attn(&format!("{p}.attn2"), &x, Some(context))?;
                self.cx
                    .nsd
                    .gate_add(state.ptr(), dt, n, D, y.ptr(), dt, null(), null())?;
            }
            {
                let x = self.norm(&format!("{p}.norm3"), &state, D)?;
                self.cx.k.modulate(&x, None, Some(&m), dt, D, 3)?;
                let y = self.mlp(&format!("{p}.mlp"), &x, "fc1", "fc2")?;
                self.cx.k.modulate(&state, Some(&y), Some(&m), dt, D, 5)?;
            }
            tap(i, &state)?;
            if i < self.cfg.depth / 2 {
                let save = self.buf(n * D)?;
                save.copy_within(0, &state, 0, state.len)?;
                skips.push(save);
            }
        }
        self.decode(&latent, &state)
    }
}

pub fn compare(
    gpu: &std::sync::Arc<nextsycl_core::Gpu>,
    path: &Path,
    folder: &Path,
    res: usize,
    texture: bool,
) -> Result<()> {
    let start = std::time::Instant::now();
    let cx = Ctx::new(gpu)?;
    let coords = [
        [1, 1, 2],
        [2, 9, 11],
        [15, 16, 1],
        [17, 17, 1],
        [31, 30, 4],
        [32, 31, 4],
        [61, 40, 35],
    ];
    let model = Stage::load(&cx, path, res, texture, &coords)?;
    let read = |name: &str| -> Result<Vec<f32>> {
        let data =
            std::fs::read(folder.join(format!("{name}.f32"))).map_err(|e| Error(e.to_string()))?;
        Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|s| f32::from_le_bytes(*s))
            .collect())
    };
    let compare = |name: &str, actual: &[f32]| -> Result<()> {
        let reference = read(name)?;
        if actual.len() != reference.len() {
            return Err(Error(format!("bad reference shape {name}")));
        }
        let mut err = 0.;
        let mut norm = 0.;
        let mut max = 0f32;
        for (&x, &y) in actual.iter().zip(&reference) {
            max = max.max((x - y).abs());
            norm += (y as f64).powi(2);
            err += ((x - y) as f64).powi(2);
        }
        let rel = (err / norm).sqrt();
        println!(
            "{name}: count {} rel_l2 {rel:.6} max_abs {max:.6}",
            actual.len()
        );
        if !rel.is_finite() || rel > 0.15 {
            return Err(Error(format!("{name} parity failed")));
        }
        Ok(())
    };
    let context = model.upload(&read("context")?)?;
    println!(
        "{} {res} ({texture}) load {:.3} s free {} MiB",
        gpu.name,
        start.elapsed().as_secs_f64(),
        gpu.free_or_guess()? >> 20
    );
    let t = std::time::Instant::now();
    let y = model.predict(&read("input")?, 0.375, &context, |i, x| {
        if [0, model.cfg.depth / 2, model.cfg.depth - 1].contains(&i) {
            compare(
                &format!("block{i}"),
                &cx.cast(x, model.cfg.dt, Dt::F32)?.to_f32()?,
            )?;
        }
        Ok(())
    })?;
    compare("out", &y)?;
    println!("forward {:.3} s", t.elapsed().as_secs_f64());
    Ok(())
}
/// Clean prediction flow from direct3d/schedulers/x0_prediction_sampler.py.
/// Use the workspace's deterministic host Gaussian stream, continuous across shape stages.
pub struct Sampling {
    pub steps: usize,
    pub guidance: f32,
    pub time_shift: f32,
    pub clamp: [f32; 2],
}
impl Sampling {
    pub fn times(&self) -> Result<Vec<f32>> {
        let [lo, hi] = self.clamp;
        if !lo.is_finite()
            || !hi.is_finite()
            || lo > hi
            || !self.guidance.is_finite()
            || self.guidance < 0.
            || !(1..=1000).contains(&self.steps)
            || self.time_shift <= 0.
            || !self.time_shift.is_finite()
        {
            return Err(
                "Invalid Direct3D steps (1..1000), guidance, time shift or clamp range".into(),
            );
        }
        let mut times = Vec::with_capacity(self.steps + 1);
        for i in 0..self.steps {
            let f = i as f32 / self.steps as f32;
            times.push(f / (self.time_shift * (1. - f) + f));
        }
        times.push(1.);
        if times.windows(2).any(|p| p[1] <= p[0]) {
            return Err("Direct3D time shift collapses timesteps".into());
        }
        Ok(times)
    }
}
impl Stage<'_> {
    pub fn sample(
        &self,
        features: &[f32],
        sampling: &Sampling,
        rng: &mut nextsycl_diffusion::torch_rng::Mt19937,
        occupied: Option<&[bool]>,
        progress: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let times = sampling.times()?;
        let n = self.layout.n * PATCH;
        if occupied.is_some_and(|mask| mask.len() != n)
            || (self.cfg.channels == 3) != occupied.is_some()
        {
            return Err("Direct3D occupancy shape mismatch".into());
        }
        let context = self.upload(features)?;
        // All null caption rows are zero. With bias-free K,V an all-zero value
        // sequence has exactly the same attention output as one zero token.
        let null_context = self.upload(&[0.; CONTEXT])?;
        let mut x = rng.randn(n * self.cfg.channels);
        let mask = |x: &mut [f32]| {
            if let Some(occ) = occupied {
                for (rgb, &keep) in x.as_chunks_mut::<3>().0.iter_mut().zip(occ) {
                    if !keep {
                        rgb.fill(0.)
                    }
                }
            }
        };
        mask(&mut x);
        for (step, pair) in times.windows(2).enumerate() {
            let (t, next) = (pair[0], pair[1]);
            let mut pred = self.predict(&x, t, &context, |_, _| Ok(()))?;
            let guided = t > 0.1 && t < 0.9;
            let calc = |v| {
                if occupied.is_some() {
                    v
                } else {
                    rounded(v, self.cfg.dt)
                }
            };
            if sampling.guidance > 1. && (occupied.is_none() || guided) {
                let scale = if guided { sampling.guidance } else { 1. };
                let off = self.predict(&x, t, &null_context, |_, _| Ok(()))?;
                for (p, u) in pred.iter_mut().zip(off) {
                    *p = calc(u + calc(scale * calc(*p - u)));
                }
            }
            let noise = if occupied.is_none() || next < 1. {
                Some(rng.randn(x.len()))
            } else {
                None
            };
            for (i, (v, p)) in x.iter_mut().zip(pred).enumerate() {
                *v = calc(
                    calc(calc(p.clamp(sampling.clamp[0], sampling.clamp[1])) * next)
                        + calc((1. - next) * calc(noise.as_ref().map_or(0., |z| z[i]))),
                );
            }
            mask(&mut x);
            progress(step + 1)?;
        }
        Ok(x)
    }
}

/// Patches in lexicographic XYZ order. Preserve the input order of the occupied slots.
pub struct Packed {
    pub coords: Vec<[i32; 3]>,
    pub occupied: Vec<bool>,
    slots: Vec<usize>,
}
impl Packed {
    pub fn new(cells: &[[i32; 3]], resolution: usize) -> Result<Self> {
        if cells.is_empty()
            || cells
                .iter()
                .flatten()
                .any(|&c| c < 0 || c as usize >= resolution)
        {
            return Err("Invalid albedo cells".into());
        }
        let mut coords: Vec<_> = cells.iter().map(|xyz| xyz.map(|c| c / 8)).collect();
        coords.sort_unstable();
        coords.dedup();
        let mut occupied = vec![false; coords.len() * PATCH];
        let mut slots = Vec::with_capacity(cells.len());
        for xyz in cells {
            let block = coords
                .binary_search(&xyz.map(|c| c / 8))
                .map_err(|_| Error("missing albedo patch".into()))?;
            let local = xyz.iter().fold(0, |i, &v| 8 * i + v as usize % 8);
            let i = PATCH * block + local;
            occupied[i] = true;
            slots.push(i);
        }
        Ok(Self {
            coords,
            occupied,
            slots,
        })
    }
    pub fn colors(&self, values: &[f32]) -> Result<Vec<[f32; 3]>> {
        if values.len() != 3 * self.occupied.len() || !values.iter().all(|v| v.is_finite()) {
            return Err("Invalid albedo prediction".into());
        }
        Ok(self
            .slots
            .iter()
            .map(|&i| std::array::from_fn(|c| ((values[i * 3 + c] + 1.) * 0.5).clamp(0., 1.)))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shifted_groups() {
        let xyz = [[33, 0, 0], [0, 0, 0], [31, 1, 2], [17, 1, 1]];
        assert_eq!(
            partition(&xyz, 32, 0),
            (vec![1, 2, 3, 0], vec![(0, 3), (3, 1)])
        );
        assert_eq!(
            partition(&xyz, 32, 16),
            (vec![1, 0, 2, 3], vec![(0, 1), (1, 3)])
        );
    }
    #[test]
    fn schemas() {
        for (depth, pixels, channels, count) in [(22, 4, 1, 664), (22, 8, 3, 664), (17, 8, 1, 526)]
        {
            let c = Config {
                depth,
                pixels,
                channels,
                dt: Dt::BF16,
            };
            assert_eq!(c.schema().len(), count);
        }
    }

    #[test]
    fn flow_grid() {
        let mut cfg = Sampling {
            steps: 2,
            guidance: 4.,
            time_shift: 2.,
            clamp: [-1., 1.],
        };
        assert_eq!(cfg.times().unwrap(), [0., 1. / 3., 1.]);
        cfg.time_shift = f32::NAN;
        assert!(cfg.times().is_err());
        cfg.time_shift = 1.;
        cfg.steps = 0;
        assert!(cfg.times().is_err());
    }
    #[test]
    fn albedo_order() {
        let p = Packed::new(&[[8, 1, 0], [0, 0, 7], [7, 0, 0]], 1024).unwrap();
        assert_eq!(p.coords, [[0, 0, 0], [1, 0, 0]]);
        assert_eq!(p.slots, [520, 7, 448]);
        assert_eq!(p.occupied.iter().filter(|x| **x).count(), 3);
        let mut values = vec![0.; 3072];
        values[1560] = 1.;
        values[22] = -1.;
        assert_eq!(
            p.colors(&values).unwrap(),
            [[1., 0.5, 0.5], [0.5, 0., 0.5], [0.5; 3]]
        );
    }
}
