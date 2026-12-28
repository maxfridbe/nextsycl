//! Text-only detector in the multiplex checkpoint. Matrices are token-major.
use super::*;
const LANG: &str = "detector.backbone.language_backbone";
const DEC: &str = "detector.transformer.decoder";
const SEG: &str = "detector.segmentation_head";
const QUERY: usize = 200;
const SIZE: usize = 288 * 288;
#[derive(Clone)]
pub struct Detection {
    pub score: f32,
    pub bbox: [f32; 4],
    pub logits: Vec<f32>,
}
pub(super) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub(super) fn sine(coords: impl Iterator<Item = f32>) -> Vec<f32> {
    let freq: Vec<_> = (0..64).map(|j| 10000f32.powf(j as f32 / 64.)).collect();
    let mut out = vec![];
    for x in coords {
        for f in &freq {
            let (s, c) = (x * std::f32::consts::TAU / f).sin_cos();
            out.extend([s, c]);
        }
    }
    out
}
impl Model {
    // PyTorch MultiheadAttention packs Q/K/V projections along the first dimension.
    fn mha(&self, p: &str, q: &B, k: &B, v: &B, c: usize, bias: Option<&B>) -> Result<B> {
        let w = self.weight(&format!("{p}.in_proj_weight"), 3 * c * c)?;
        let b = self.weight(&format!("{p}.in_proj_bias"), 3 * c)?;
        let proj = |x: &B, i: usize| {
            self.product(
                x,
                &w.view(i * c * c * 4, c * c * 4)?,
                Some(&b.view(i * c * 4, c * 4)?),
                c,
                c,
            )
        };
        let (q, k, v) = (proj(q, 0)?, proj(k, 1)?, proj(v, 2)?);
        let (m, n) = (q.floats() / c, k.floats() / c);
        assert_eq!(k.floats(), v.floats());
        let h = if c == 1024 { 16 } else { 8 };
        if let Some(b) = bias {
            assert_eq!((m, n, h, b.floats()), (201, 5184, 8, 2 * 200 * 72 * 8));
        }
        let tmp = self.buf(2 * (m + n) * c + h * m * n)?;
        let z = self.buf(m * c)?;
        // SAFETY: projected lengths and the optional pair of axial tables are checked above.
        check(unsafe {
            (self.api.extended)(
                self.gpu.raw(),
                q.fp(),
                k.fp(),
                v.fp(),
                z.fp(),
                tmp.fp(),
                m as _,
                n as _,
                (c / h) as _,
                0,
                h as _,
                bias.map_or(null(), |t| t.fp()),
            )
        })?;
        self.linear(&z, &format!("{p}.out_proj"), c, c)
    }
    pub(super) fn mlp(&self, x: &B, p: &str, dims: &[usize]) -> Result<B> {
        let mut z = x.view(0, x.len)?;
        for (i, d) in dims.windows(2).enumerate() {
            z = self.linear(&z, &format!("{p}.layers.{i}"), d[0], d[1])?;
            if i + 2 < dims.len() {
                z = self.combine(&z, None, 2)?;
            }
        }
        Ok(z)
    }
    pub(super) fn text(&self, ids: &[usize]) -> Result<B> {
        let p = format!("{LANG}.encoder");
        let vocab = read(
            &self.w,
            &format!("{p}.token_embedding.weight"),
            49408 * 1024,
        )?;
        let mut x = read(&self.w, &format!("{p}.positional_embedding"), 32 * 1024)?;
        x.truncate(ids.len() * 1024);
        for (row, id) in x.chunks_mut(1024).zip(ids) {
            for (a, b) in row.iter_mut().zip(&vocab[id * 1024..]) {
                *a += b;
            }
        }
        let mut x = self.put(&x)?;
        for i in 0..24 {
            let l = format!("{p}.transformer.resblocks.{i}");
            let a = self.norm(&x, &format!("{l}.ln_1"), 1024)?;
            x = self.add(&x, &self.mha(&format!("{l}.attn"), &a, &a, &a, 1024, None)?)?;
            let h = self.linear(
                &self.norm(&x, &format!("{l}.ln_2"), 1024)?,
                &format!("{l}.mlp.c_fc"),
                1024,
                4096,
            )?;
            x = self.add(
                &x,
                &self.linear(
                    &self.combine(&h, None, 1)?,
                    &format!("{l}.mlp.c_proj"),
                    4096,
                    1024,
                )?,
            )?;
        }
        self.linear(
            &self.norm(&x, &format!("{p}.ln_final"), 1024)?,
            &format!("{LANG}.resizer"),
            1024,
            256,
        )
    }
    fn ffn(&self, x: &B, l: &str) -> Result<B> {
        let h = self.linear(x, &format!("{l}.linear1"), 256, 2048)?;
        self.linear(
            &self.combine(&h, None, 2)?,
            &format!("{l}.linear2"),
            2048,
            256,
        )
    }
    fn fusion(&self, img: B, pos: &B, text: &B, geo: &mut geometry::Geometry) -> Result<(B, B)> {
        let g = "detector.geometry_encoder";
        let key = self.add(&img, pos)?;
        let encode = |mut x: B, mem: &B, k: &B, p: &str, count: usize, geo: bool| -> Result<B> {
            for i in 0..count {
                let l = format!("{p}.{i}");
                let a = self.norm(&x, &format!("{l}.norm1"), 256)?;
                let q = if geo {
                    a.view(0, a.len)?
                } else {
                    self.add(&a, pos)?
                };
                x = self.add(
                    &x,
                    &self.mha(&format!("{l}.self_attn"), &q, &q, &a, 256, None)?,
                )?;
                let q = self.norm(&x, &format!("{l}.norm2"), 256)?;
                x = self.add(
                    &x,
                    &self.mha(&format!("{l}.cross_attn_image"), &q, k, mem, 256, None)?,
                )?;
                x = self.add(
                    &x,
                    &self.ffn(&self.norm(&x, &format!("{l}.norm3"), 256)?, &l)?,
                )?;
            }
            Ok(x)
        };
        let mut prompt = text.to_f32()?;
        if let Some(cached) = &geo.cached {
            prompt.extend_from_slice(cached);
        } else {
            let x = self.geometry_tokens(&img, geo)?;
            let x = self.norm(
                &self.linear(&x, &format!("{g}.final_proj"), 256, 256)?,
                &format!("{g}.norm"),
                256,
            )?;
            let cls = encode(x, &img, &key, &format!("{g}.encode"), 3, true)?;
            let tokens = self
                .norm(&cls, &format!("{g}.encode_norm"), 256)?
                .to_f32()?;
            prompt.extend_from_slice(&tokens);
            if !geo.empty() {
                geo.cached = Some(tokens);
            }
        }
        let prompt = self.put(&prompt)?;
        let img = encode(
            img,
            &prompt,
            &prompt,
            "detector.transformer.encoder.layers",
            6,
            false,
        )?;
        Ok((img, prompt))
    }
    fn box_bias(&self, boxes: &[f32]) -> Result<B> {
        let mut bias = vec![];
        for (axis, name) in ["x", "y"].iter().enumerate() {
            let mut delta = vec![];
            for b in boxes.as_chunks::<4>().0 {
                for i in 0..72 {
                    for sign in [-0.5, 0.5] {
                        let d = (i as f32 / 72. - (b[axis] + sign * b[axis + 2])) * 8.;
                        delta.push(d.signum() * (d.abs() + 1.).log2() / 3.);
                    }
                }
            }
            bias.extend(
                self.mlp(
                    &self.put(&delta)?,
                    &format!("{DEC}.boxRPB_embed_{name}"),
                    &[2, 256, 8],
                )?
                .to_f32()?,
            );
        }
        self.put(&bias)
    }
    fn queries(&self, img: &B, pos: &B, prompt: &B) -> Result<(B, Vec<f32>, Vec<f32>)> {
        let mut q = read(&self.w, &format!("{DEC}.presence_token.weight"), 256)?;
        q.extend(read(
            &self.w,
            &format!("{DEC}.query_embed.weight"),
            QUERY * 256,
        )?);
        let mut q = self.put(&q)?;
        let mut boxes = read(
            &self.w,
            &format!("{DEC}.reference_points.weight"),
            QUERY * 4,
        )?;
        boxes.iter_mut().for_each(|b| *b = sigmoid(*b));
        let key = self.add(img, pos)?;
        for i in 0..6 {
            let l = format!("{DEC}.layers.{i}");
            let coords = sine(
                boxes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|b| [b[1], b[0], b[2], b[3]]),
            );
            let mut p = vec![0.; 256];
            p.extend(
                self.mlp(
                    &self.put(&coords)?,
                    &format!("{DEC}.ref_point_head"),
                    &[512, 256, 256],
                )?
                .to_f32()?,
            );
            let p = self.put(&p)?;
            let a = self.add(&q, &p)?;
            let h = self.mha(&format!("{l}.self_attn"), &a, &a, &q, 256, None)?;
            q = self.norm(&self.add(&q, &h)?, &format!("{l}.norm2"), 256)?;
            let h = self.mha(
                &format!("{l}.ca_text"),
                &self.add(&q, &p)?,
                prompt,
                prompt,
                256,
                None,
            )?;
            q = self.norm(&self.add(&q, &h)?, &format!("{l}.catext_norm"), 256)?;
            let h = self.mha(
                &format!("{l}.cross_attn"),
                &self.add(&q, &p)?,
                &key,
                img,
                256,
                Some(&self.box_bias(&boxes)?),
            )?;
            q = self.norm(&self.add(&q, &h)?, &format!("{l}.norm1"), 256)?;
            q = self.norm(
                &self.add(&q, &self.ffn(&q, &l)?)?,
                &format!("{l}.norm3"),
                256,
            )?;
            let z = self.norm(&q.view(1024, QUERY * 1024)?, &format!("{DEC}.norm"), 256)?;
            let delta = self
                .mlp(&z, &format!("{DEC}.bbox_embed"), &[256, 256, 256, 4])?
                .to_f32()?;
            for (b, d) in boxes.iter_mut().zip(delta) {
                *b = sigmoid((b.max(0.001) / (1. - *b).max(0.001)).ln() + d);
            }
        }
        let presence = self.norm(
            &q.view(0, 1024)?,
            &format!("{DEC}.presence_token_out_norm"),
            256,
        )?;
        let presence = self
            .mlp(
                &presence,
                &format!("{DEC}.presence_token_head"),
                &[256, 256, 256, 1],
            )?
            .to_f32()?[0];
        let z = self.norm(&q.view(1024, QUERY * 1024)?, &format!("{DEC}.norm"), 256)?;
        let s = "detector.dot_prod_scoring";
        let a = self.mlp(prompt, &format!("{s}.prompt_mlp"), &[256, 2048, 256])?;
        let a = self
            .norm(
                &self.add(prompt, &a)?,
                &format!("{s}.prompt_mlp.out_norm"),
                256,
            )?
            .to_f32()?;
        let mut pooled = vec![0.; 256];
        for (i, v) in a.iter().enumerate() {
            pooled[i % 256] += v;
        }
        for v in &mut pooled {
            *v /= (a.len() / 256) as f32;
        }
        let a = self.linear(&self.put(&pooled)?, &format!("{s}.prompt_proj"), 256, 256)?;
        let h = self.linear(&z, &format!("{s}.hs_proj"), 256, 256)?;
        let mut scores = self.product(&h, &a, None, 256, 1)?.to_f32()?;
        for v in &mut scores {
            *v = sigmoid((*v / 16.).clamp(-12., 12.)) * sigmoid(presence.clamp(-10., 10.));
        }
        Ok((z, boxes, scores))
    }
    fn pixels(&self, trunk: &B, img: &B, prompt: &B) -> Result<B> {
        let a = self.norm(img, &format!("{SEG}.cross_attn_norm"), 256)?;
        let mut x = self.add(
            img,
            &self.mha(
                &format!("{SEG}.cross_attend_prompt"),
                &a,
                prompt,
                prompt,
                256,
                None,
            )?,
        )?;
        for i in 0..2 {
            let side = 144 << i;
            let skip = self.pyramid(trunk, 1 - i, "convs")?;
            let y = self.buf(side * side * 256)?;
            // SAFETY: skip is a square feature map twice the side of x.
            assert_eq!(skip.len, y.len);
            assert_eq!(4 * x.len, y.len);
            check(unsafe { (self.api.fpn)(self.gpu.raw(), x.fp(), skip.fp(), y.fp(), side as _) })?;
            let p = format!("{SEG}.pixel_decoder");
            let a = self.linear(
                &self.spatial(&y, side, 256, false)?,
                &format!("{p}.conv_layers.{i}"),
                2304,
                256,
            )?;
            let w = self.weight(&format!("{p}.norms.{i}.weight"), 256)?;
            let b = self.weight(&format!("{p}.norms.{i}.bias"), 256)?;
            // SAFETY: both feature maps have side squared rows and 256 channels.
            check(unsafe {
                (self.api.group)(
                    self.gpu.raw(),
                    a.fp(),
                    w.fp(),
                    b.fp(),
                    y.fp(),
                    (side * side) as _,
                )
            })?;
            x = y;
        }
        self.linear(&x, &format!("{SEG}.instance_seg_head"), 256, 256)
    }
    pub fn detect(
        &self,
        rgb: &[u8],
        merges: &Path,
        concept: &str,
        threshold: f32,
        step: &mut dyn FnMut(usize) -> Result<()>,
        dump: Option<&Path>,
    ) -> Result<Vec<Detection>> {
        if rgb.len() != 1008 * 1008 * 3 || !(0.0..=1.0).contains(&threshold) {
            return Err(Error("invalid SAM frame or threshold".into()));
        }
        let trunk = self.trunk(rgb, step)?;
        let text = self.text(&tokenizer::tokens(merges, concept)?)?;
        self.detect_encoded(
            &trunk,
            &text,
            &mut geometry::Geometry::default(),
            threshold,
            step,
            dump,
        )
    }
    pub(super) fn detect_encoded(
        &self,
        trunk: &B,
        text: &B,
        geo: &mut geometry::Geometry,
        threshold: f32,
        step: &mut dyn FnMut(usize) -> Result<()>,
        dump: Option<&Path>,
    ) -> Result<Vec<Detection>> {
        if let Some(dir) = dump {
            save(dir, "text", &text.to_f32()?)?;
        }

        step(32)?;
        let pos =
            self.put(&sine((0..5184).flat_map(|i| {
                [(i / 72 + 1) as f32 / 72., (i % 72 + 1) as f32 / 72.]
            })))?;
        let (img, prompt) = self.fusion(self.pyramid(trunk, 2, "convs")?, &pos, text, geo)?;
        let (q, boxes, scores) = self.queries(&img, &pos, &prompt)?;
        if scores.iter().chain(&boxes).any(|s| !s.is_finite()) {
            return Err(Error("nonfinite detector output".into()));
        }
        if let Some(dir) = dump {
            save(dir, "memory", &img.to_f32()?)?;
            save(dir, "scores", &scores)?;
        }
        step(33)?;
        let mut order: Vec<_> = (0..QUERY).filter(|i| scores[*i] >= threshold).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        if order.is_empty() {
            return Ok(vec![]);
        }
        let pixels = self.pixels(trunk, &img, &prompt)?;
        let mask = self.mlp(
            &q,
            &format!("{SEG}.mask_predictor.mask_embed"),
            &[256, 256, 256, 256],
        )?;
        let mut out: Vec<Detection> = vec![];
        for i in order {
            let logits = self
                .product(&mask.view(i * 1024, 1024)?, &pixels, None, 256, SIZE)?
                .to_f32()?;
            if logits.iter().any(|x| !x.is_finite()) {
                return Err(Error("nonfinite mask".into()));
            }
            let area = logits.iter().filter(|x| **x > 0.).count();
            if area == 0 {
                continue;
            }
            // The multiplex detector suppresses duplicate queries by intersection over minimum area.
            if out.iter().any(|old| {
                let other = old.logits.iter().filter(|x| **x > 0.).count();
                let common = logits
                    .iter()
                    .zip(&old.logits)
                    .filter(|(a, b)| **a > 0. && **b > 0.)
                    .count();
                common * 10 > area.min(other)
            }) {
                continue;
            }
            let b = &boxes[i * 4..];
            let bbox = [
                b[0] - b[2] / 2.,
                b[1] - b[3] / 2.,
                b[0] + b[2] / 2.,
                b[1] + b[3] / 2.,
            ]
            .map(|x| x.clamp(0., 1.));
            out.push(Detection {
                score: scores[i],
                bbox,
                logits,
            });
        }
        if let (Some(dir), Some(best)) = (dump, out.first()) {
            save(dir, "best", &best.logits)?;
        }
        Ok(out)
    }
}
