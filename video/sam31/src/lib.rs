//! Native SAM 3.1 segmentation and tracking. All feature maps are channels-last.
mod association;
mod geometry;
mod session;
pub use session::Session;
mod tracker;
pub use detector::Detection;
mod detector;
mod ffi;
mod job;
mod tokenizer;
mod weights;
use ffi::check;
pub use job::{kind, mask, selftest};
use nextsycl_core::{DevBuf as B, Error, Gpu, Result};
use nextsycl_gguf::pth::{PtType, Pth};
use std::{path::Path, ptr::null, sync::Arc};
const V: &str = "detector.backbone.vision_backbone";
const D: &str = "tracker.model.interactive_sam_mask_decoder";
const P: &str = "tracker.model.interactive_sam_prompt_encoder";
pub struct Model {
    gpu: Arc<Gpu>,
    api: ffi::Api,
    w: Pth,
}
fn err(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}
fn read(w: &Pth, name: &str, count: usize) -> Result<Vec<f32>> {
    let t = w.need(name).map_err(err)?;
    if t.dtype != PtType::F32 || t.elements() != count {
        return Err(Error(format!("Unexpected tensor {name} {:?}", t.shape)));
    }
    w.f32(name).map_err(err)
}
impl Model {
    pub fn open(path: &Path, gpu: usize) -> Result<Self> {
        let w = Pth::open(path).map_err(err)?;
        weights::validate_file(&w)?;
        nextsycl_core::use_kind("video");
        Ok(Self {
            w,
            api: ffi::load()?,
            gpu: Gpu::open(gpu)?,
        })
    }
    fn buf(&self, n: usize) -> Result<B> {
        B::f32(&self.gpu, n)
    }
    fn put(&self, x: &[f32]) -> Result<B> {
        B::from_f32(&self.gpu, x)
    }
    fn weight(&self, name: &str, n: usize) -> Result<B> {
        self.put(&read(&self.w, name, n)?)
    }
    fn linear(&self, x: &B, p: &str, k: usize, n: usize) -> Result<B> {
        let w = self.weight(&format!("{p}.weight"), k * n)?;
        let bias = self.weight(&format!("{p}.bias"), n)?;
        self.product(x, &w, Some(&bias), k, n)
    }
    fn product(&self, x: &B, w: &B, bias: Option<&B>, k: usize, n: usize) -> Result<B> {
        let m = x.floats() / k;
        assert_eq!(x.floats(), m * k);
        assert_eq!(w.floats(), k * n);
        let y = self.buf(m * n)?;
        // SAFETY: all buffers are sized for the row-major product and share this queue.
        check(unsafe {
            (self.api.linear)(
                self.gpu.raw(),
                x.fp(),
                w.fp(),
                bias.map_or(null(), |b| b.fp()),
                y.fp(),
                m as _,
                n as _,
                k as _,
            )
        })?;
        Ok(y)
    }
    fn norm(&self, x: &B, p: &str, c: usize) -> Result<B> {
        let w = self.weight(&format!("{p}.weight"), c)?;
        let b = self.weight(&format!("{p}.bias"), c)?;
        let y = self.buf(x.floats())?;
        let eps = if c == 64 || p.contains("maskmem_backbone") || p.contains("mask_downscaling") {
            1e-6
        } else {
            1e-5
        };
        // SAFETY: the row count is derived from x and both affine vectors have c elements.
        check(unsafe {
            (self.api.norm)(
                self.gpu.raw(),
                x.fp(),
                w.fp(),
                b.fp(),
                y.fp(),
                (x.floats() / c) as _,
                c as _,
                eps,
            )
        })?;
        Ok(y)
    }
    fn combine(&self, x: &B, b: Option<&B>, act: i32) -> Result<B> {
        let y = self.buf(x.floats())?;
        // SAFETY: the second operand is broadcast over its full nonempty length.
        check(unsafe {
            (self.api.add)(
                self.gpu.raw(),
                x.fp(),
                b.map_or(null(), |t| t.fp()),
                y.fp(),
                x.floats() as _,
                b.map_or(1, |t| t.floats() as i32),
                act,
            )
        })?;
        Ok(y)
    }
    fn add(&self, x: &B, b: &B) -> Result<B> {
        self.combine(x, Some(b), 0)
    }
    fn attn(&self, q: &B, k: &B, v: &B, side: usize, width: usize) -> Result<B> {
        let (m, n, h, batch) = if side > 0 {
            assert_eq!(q.floats(), 5184 * 3072);
            (side * side, side * side, 16, 16 * 5184 / (side * side))
        } else {
            assert_eq!(k.floats(), v.floats());
            (q.floats() / width, k.floats() / width, 8, 8)
        };
        let d = width / h;
        let tmp = self.buf(batch * (2 * (m + n) * d + m * n))?;
        let y = self.buf(batch * m * d)?;
        // SAFETY: packed ViT or projected decoder heads, with Q,K,V,Z and score scratch.
        check(unsafe {
            (self.api.attention)(
                self.gpu.raw(),
                q.fp(),
                k.fp(),
                v.fp(),
                y.fp(),
                tmp.fp(),
                m as _,
                n as _,
                d as _,
                side as _,
            )
        })?;
        Ok(y)
    }
    fn trunk(&self, rgb: &[u8], step: &mut dyn FnMut(usize) -> Result<()>) -> Result<B> {
        let p = format!("{V}.trunk");
        let mut patches = vec![0.; 5184 * 588];
        for (i, x) in patches.iter_mut().enumerate() {
            let t = i / 588;
            let r = t / 72 * 14 + i % 196 / 14;
            let c = t % 72 * 14 + i % 14;
            *x = rgb[(r * 1008 + c) * 3 + i / 196 % 3] as f32 / 127.5 - 1.;
        }
        let w = self.weight(&format!("{p}.patch_embed.proj.weight"), 588 * 1024)?;
        let mut x = self.product(&self.put(&patches)?, &w, None, 588, 1024)?;
        let pos = read(&self.w, &format!("{p}.pos_embed"), 577 * 1024)?;
        let mut tile = Vec::with_capacity(24 * 72 * 1024);
        for row in pos[1024..].as_chunks::<{ 24 * 1024 }>().0 {
            for _ in 0..3 {
                tile.extend_from_slice(row)
            }
        }
        x = self.norm(
            &self.add(&x, &self.put(&tile)?)?,
            &format!("{p}.ln_pre"),
            1024,
        )?;
        for i in 0..32 {
            step(i)?;
            let l = format!("{p}.blocks.{i}");
            let qkv = self.linear(
                &self.norm(&x, &format!("{l}.norm1"), 1024)?,
                &format!("{l}.attn.qkv"),
                1024,
                3072,
            )?;
            let z = self.attn(&qkv, &qkv, &qkv, if i % 8 == 7 { 72 } else { 24 }, 1024)?;
            x = self.add(&x, &self.linear(&z, &format!("{l}.attn.proj"), 1024, 1024)?)?;
            let h = self.linear(
                &self.norm(&x, &format!("{l}.norm2"), 1024)?,
                &format!("{l}.mlp.fc1"),
                1024,
                4736,
            )?;
            x = self.add(
                &x,
                &self.linear(
                    &self.combine(&h, None, 1)?,
                    &format!("{l}.mlp.fc2"),
                    4736,
                    1024,
                )?,
            )?;
        }
        Ok(x)
    }
    fn spatial(&self, x: &B, side: usize, c: usize, up: bool) -> Result<B> {
        assert_eq!(x.floats(), side * side * c * if up { 4 } else { 1 });
        let y = self.buf(side * side * c * if up { 4 } else { 9 })?;
        // SAFETY: lengths cover the 2x shuffle or padded 3x3 expansion.
        check(unsafe {
            (self.api.spatial)(self.gpu.raw(), x.fp(), y.fp(), side as _, c as _, up as _)
        })?;
        Ok(y)
    }
    fn up(&self, x: &B, p: &str, side: usize, k: usize, c: usize) -> Result<B> {
        // ConvTranspose with stride equal to kernel size is a projection and shuffle.
        let raw = read(&self.w, &format!("{p}.weight"), k * c * 4)?;
        let mut wt = vec![0.; raw.len()];
        for (i, v) in raw.iter().enumerate() {
            wt[i % (4 * c) * k + i / (4 * c)] = *v;
        }
        let z = self.product(x, &self.put(&wt)?, None, k, c * 4)?;
        self.add(
            &self.spatial(&z, side, c, true)?,
            &self.weight(&format!("{p}.bias"), c)?,
        )
    }
    fn neck(&self, x: &B, i: usize) -> Result<B> {
        let z = self.pyramid(x, i, "interactive_convs")?;
        if i == 2 {
            self.add(
                &z,
                &self.weight("tracker.model.interactivity_no_mem_embed", 256)?,
            )
        } else {
            self.linear(&z, &format!("{D}.conv_s{i}"), 256, 32 << i)
        }
    }
    fn pyramid(&self, x: &B, i: usize, branch: &str) -> Result<B> {
        let p = format!("{V}.{branch}.{i}");
        let side = 288 >> i;
        let z = match i {
            0 => {
                let u = self.up(x, &format!("{p}.dconv_2x2_0"), 72, 1024, 512)?;
                self.up(
                    &self.combine(&u, None, 1)?,
                    &format!("{p}.dconv_2x2_1"),
                    144,
                    512,
                    256,
                )?
            }
            1 => self.up(x, &format!("{p}.dconv_2x2"), 72, 1024, 512)?,
            _ => x.view(0, x.len)?,
        };
        let z = self.linear(&z, &format!("{p}.conv_1x1"), 256 << i, 256)?;
        let z = self.linear(
            &self.spatial(&z, side, 256, false)?,
            &format!("{p}.conv_3x3"),
            2304,
            256,
        )?;
        Ok(z)
    }
    fn attention(&self, p: &str, q: &B, k: &B, v: &B, width: usize) -> Result<B> {
        let q = self.linear(q, &format!("{p}.q_proj"), 256, width)?;
        let k = self.linear(k, &format!("{p}.k_proj"), 256, width)?;
        let v = self.linear(v, &format!("{p}.v_proj"), 256, width)?;
        self.linear(
            &self.attn(&q, &k, &v, 0, width)?,
            &format!("{p}.out_proj"),
            width,
            256,
        )
    }
    fn transform(&self, decoder: &str, t: &B, pe: &B, mut x: B) -> Result<(B, B)> {
        let p = format!("{decoder}.transformer");
        let mut q = t.view(0, t.len)?;
        for i in 0..2 {
            let l = format!("{p}.layers.{i}");
            let a = format!("{l}.self_attn");
            q = if i == 0 {
                self.attention(&a, &q, &q, &q, 256)?
            } else {
                let h = self.add(&q, t)?;
                self.add(&q, &self.attention(&a, &h, &h, &q, 256)?)?
            };
            q = self.norm(&q, &format!("{l}.norm1"), 256)?;
            let k = self.add(&x, pe)?;
            let h = self.attention(
                &format!("{l}.cross_attn_token_to_image"),
                &self.add(&q, t)?,
                &k,
                &x,
                128,
            )?;
            q = self.norm(&self.add(&q, &h)?, &format!("{l}.norm2"), 256)?;
            let h = self.linear(&q, &format!("{l}.mlp.lin1"), 256, 2048)?;
            let h = self.linear(
                &self.combine(&h, None, 2)?,
                &format!("{l}.mlp.lin2"),
                2048,
                256,
            )?;
            q = self.norm(&self.add(&q, &h)?, &format!("{l}.norm3"), 256)?;
            let h = self.attention(
                &format!("{l}.cross_attn_image_to_token"),
                &k,
                &self.add(&q, t)?,
                &q,
                128,
            )?;
            x = self.norm(&self.add(&x, &h)?, &format!("{l}.norm4"), 256)?;
        }
        let h = self.attention(
            &format!("{p}.final_attn_token_to_image"),
            &self.add(&q, t)?,
            &self.add(&x, pe)?,
            &x,
            128,
        )?;
        Ok((
            self.norm(&self.add(&q, &h)?, &format!("{p}.norm_final_attn"), 256)?,
            x,
        ))
    }
    fn head(&self, t: &B, row: usize, name: &str, n: usize) -> Result<B> {
        let mut z = t.view(row * 1024, 1024)?;
        for i in 0..3 {
            z = self.linear(
                &z,
                &format!("{D}.{name}.layers.{i}"),
                256,
                if i == 2 { n } else { 256 },
            )?;
            if i < 2 {
                z = self.combine(&z, None, 2)?;
            }
        }
        Ok(z)
    }
    /// Encode one 1008 x 1008 RGB frame once, retaining its pyramid on this GPU.
    pub fn encode(&self, rgb: &[u8], dump: Option<&Path>) -> Result<Frame<'_>> {
        self.encode_with(rgb, dump, &mut |_| Ok(()))
    }
    fn encode_with(
        &self,
        rgb: &[u8],
        dump: Option<&Path>,
        step: &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<Frame<'_>> {
        if rgb.len() != 1008 * 1008 * 3 {
            return Err(Error("Expected 1008-square RGB".into()));
        }
        let trunk = self.trunk(rgb, step)?;
        step(32)?;
        if let Some(dir) = dump {
            save(dir, "trunk", &trunk.to_f32()?)?;
        }
        self.interactive_frame(&trunk, None)
    }
    fn interactive_frame(&self, trunk: &B, prior: Option<&[f32]>) -> Result<Frame<'_>> {
        let hi = self.neck(trunk, 0)?;
        let mid = self.neck(trunk, 1)?;
        let x = self.add(
            &self.neck(trunk, 2)?,
            &match prior {
                Some(v) => self.dense_mask(self.put(v)?)?,
                None => self.weight(&format!("{P}.no_mask_embed.weight"), 256)?,
            },
        )?;
        Ok(Frame {
            model: self,
            hi,
            mid,
            x,
        })
    }

    fn decode(
        &self,
        frame: &Frame<'_>,
        points: &[(f32, f32, bool)],
        bbox: Option<[f32; 4]>,
        dump: Option<&Path>,
    ) -> Result<Prediction> {
        if bbox.is_none() || !points.is_empty() {
            validate(points)?;
        }
        let g = read(
            &self.w,
            &format!("{P}.pe_layer.positional_encoding_gaussian_matrix"),
            256,
        )?;
        let encode = |x: f32, y: f32| {
            let mut a = [0.; 256];
            for j in 0..128 {
                let angle =
                    std::f32::consts::TAU * ((2. * x - 1.) * g[j] + (2. * y - 1.) * g[128 + j]);
                (a[j], a[j + 128]) = angle.sin_cos();
            }
            a
        };
        let pe: Vec<_> = (0..5184)
            .flat_map(|i| encode(((i % 72) as f32 + 0.5) / 72., ((i / 72) as f32 + 0.5) / 72.))
            .collect();
        let mut tokens = Vec::new();
        for (key, count) in [("obj_score_token", 1), ("iou_token", 1), ("mask_tokens", 4)] {
            tokens.extend(read(&self.w, &format!("{D}.{key}.weight"), count * 256)?);
        }
        for &(x, y, fg) in points {
            let bias = read(
                &self.w,
                &format!("{P}.point_embeddings.{}.weight", fg as u8),
                256,
            )?;
            tokens.extend(
                encode((x + 0.5) / 1008., (y + 0.5) / 1008.)
                    .iter()
                    .zip(bias)
                    .map(|(v, b)| v + b),
            );
        }
        if let Some([x, y, r, b]) = bbox {
            for (u, v, label) in [(x, y, 2), (r, b, 3)] {
                let bias = read(
                    &self.w,
                    &format!("{P}.point_embeddings.{label}.weight"),
                    256,
                )?;
                tokens.extend(
                    encode((u + 0.5) / 1008., (v + 0.5) / 1008.)
                        .iter()
                        .zip(bias)
                        .map(|(v, b)| v + b),
                );
            }
        } else {
            tokens.extend(read(
                &self.w,
                &format!("{P}.not_a_point_embed.weight"),
                256,
            )?);
        }
        let (t, x) = self.transform(
            D,
            &self.put(&tokens)?,
            &self.put(&pe)?,
            frame.x.view(0, frame.x.len)?,
        )?;
        let p = format!("{D}.output_upscaling");
        let z = self.add(&self.up(&x, &format!("{p}.0"), 72, 256, 64)?, &frame.mid)?;
        let z = self.combine(&self.norm(&z, &format!("{p}.1"), 64)?, None, 1)?;
        let z = self.combine(
            &self.up(&z, &format!("{p}.3"), 144, 64, 32)?,
            Some(&frame.hi),
            1,
        )?;
        let mut masks = Vec::new();
        for i in 0..4 {
            let h = self.head(&t, 2 + i, &format!("output_hypernetworks_mlps.{i}"), 32)?;
            masks.extend(self.product(&h, &z, None, 32, 288 * 288)?.to_f32()?);
        }
        let scores = self.head(&t, 1, "iou_prediction_head", 4)?.to_f32()?;
        let object = self.head(&t, 0, "pred_obj_score_head", 1)?.to_f32()?[0];
        if !object.is_finite() || scores.iter().chain(&masks).any(|v| !v.is_finite()) {
            return Err(Error("Non-finite SAM prediction".into()));
        }
        if let Some(dir) = dump {
            save(dir, "masks", &masks)?;
        }
        let single = &masks[..288 * 288];
        let inner = single.iter().filter(|&&v| v > 0.05).count();
        let outer = single.iter().filter(|&&v| v > -0.05).count();
        let index = if (points.len() == 1 && bbox.is_none()) || inner * 100 < outer * 98 {
            (1..4)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap()
        } else {
            0
        };
        Ok(Prediction {
            logits: masks[index * 288 * 288..(index + 1) * 288 * 288].to_vec(),
            scores,
            object,
            index,
        })
    }
}
pub struct Prediction {
    pub logits: Vec<f32>,
    pub scores: Vec<f32>,
    pub object: f32,
    pub index: usize,
}
fn save(dir: &Path, key: &str, x: &[f32]) -> Result<()> {
    std::fs::write(
        dir.join(format!("{key}.bin")),
        x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .map_err(err)
}

pub struct Frame<'a> {
    model: &'a Model,
    hi: B,
    mid: B,
    x: B,
}
impl Frame<'_> {
    /// Independent prompts. Each point is (x,y,foreground) in 1008-square coordinates.
    pub fn predict(&self, points: &[(f32, f32, bool)], dump: Option<&Path>) -> Result<Prediction> {
        self.model.decode(self, points, None, dump)
    }
}
fn validate(points: &[(f32, f32, bool)]) -> Result<()> {
    if points.is_empty()
        || points.len() > 256
        || points
            .iter()
            .any(|&(x, y, _)| !(0.0..1008.).contains(&x) || !(0.0..1008.).contains(&y))
    {
        return Err(Error("Expected 1..256 finite in-bounds points".into()));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn point_bounds() {
        assert!(validate(&[]).is_err());
        for v in [-0.1, 1008., f32::INFINITY, f32::NAN] {
            assert!(validate(&[(0., v, true)]).is_err());
            assert!(validate(&[(v, 0., false)]).is_err());
        }
        assert!(validate(&[(0., 1007., true), (1007., 0., false)]).is_ok());
        assert!(validate(&[(1., 1., false); 257]).is_err());
    }
    pub(super) fn compare(dir: &Path, output: &Path, actual: &str, expected: &str, count: usize) {
        let load = |p: std::path::PathBuf| {
            std::fs::read(p)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|a| f32::from_le_bytes(*a) as f64)
                .collect::<Vec<_>>()
        };
        let a = load(output.join(actual));
        let b = load(dir.join(expected));
        assert_eq!(a.len(), count);
        assert_eq!(b.len(), count);
        let rel = (a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum::<f64>()
            / b.iter().map(|x| x * x).sum::<f64>())
        .sqrt();
        let flips = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| (**x > 0.) != (**y > 0.))
            .count();
        eprintln!("{expected} relative L2 {rel}, sign flips {flips}");
        assert!(rel < 1e-4);
        if actual == "selected.bin"
            || actual == "masks.bin"
            || actual == "best.bin"
            || actual == "propagated.bin"
        {
            assert!(flips <= 4);
        }
    }
    #[test]
    #[ignore = "requires CPU text fixture, merges.txt and exclusive GPU access"]
    fn text_parity() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var_os("SAM31_REFERENCE").unwrap());
        let checkpoint = std::path::PathBuf::from(std::env::var_os("SAM31_CHECKPOINT").unwrap());
        let model = Model::open(&checkpoint, 0)?;
        let rgb = image::open(dir.join("input.ppm")).map_err(err)?.to_rgb8();
        let output = dir.join("native");
        std::fs::create_dir_all(&output).map_err(err)?;
        let det = model.detect(
            &rgb,
            &checkpoint.with_file_name("merges.txt"),
            "red circle",
            0.4,
            &mut |_| Ok(()),
            Some(&output),
        )?;
        assert_eq!(det.len(), 1);
        for (name, count) in [
            ("text.bin", 1024),
            ("memory.bin", 5184 * 256),
            ("scores.bin", 200),
            ("best.bin", 288 * 288),
        ] {
            compare(&dir, &output, name, name, count);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires SAM31_CHECKPOINT, SAM31_REFERENCE and exclusive GPU access"]
    fn interactive_parity() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var_os("SAM31_REFERENCE").unwrap());
        let checkpoint = std::env::var_os("SAM31_CHECKPOINT").unwrap();
        let model = Model::open(Path::new(&checkpoint), 0)?;
        let rgb = image::open(dir.join("input.ppm")).map_err(err)?.to_rgb8();
        let output = dir.join("native");
        std::fs::create_dir_all(&output).map_err(err)?;
        let frame = model.encode(&rgb, Some(&output))?;
        compare(&dir, &output, "trunk.bin", "trunk.bin", 5184 * 1024);
        let geo = geometry::Geometry::parse(
            &serde_json::json!({"bounding_boxes":[[0.25,0.25,0.5,0.5]],"example_points":[[0.875,0.125]],"example_labels":[0]}),
        )?;
        let trunk = model.put(
            &std::fs::read(dir.join("trunk.bin"))
                .map_err(err)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|a| f32::from_le_bytes(*a))
                .collect::<Vec<_>>(),
        )?;
        let examples = model.geometry_tokens(&model.pyramid(&trunk, 2, "convs")?, &geo)?;
        save(&output, "examples", &examples.to_f32()?)?;
        compare(&dir, &output, "examples.bin", "examples.bin", 3 * 256);
        let a = frame.predict(&[(480., 500., true)], Some(&output))?;
        assert_eq!(a.index, 2);
        assert!(a.object > 0.);
        compare(&dir, &output, "masks.bin", "masks.bin", 4 * 288 * 288);
        let b = frame.predict(&[(855., 180., true), (480., 500., false)], Some(&output))?;
        save(&output, "selected", &b.logits)?;
        compare(&dir, &output, "selected.bin", "selected.bin", 288 * 288);
        assert!(b.object > 0.);
        compare(&dir, &output, "masks.bin", "second.bin", 4 * 288 * 288);
        Ok(())
    }
}
