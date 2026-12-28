//! Forward propagation in one 16-slot SAM 3.1 multiplex bucket.
use super::*;
use detector::{sigmoid, sine};
const M: &str = "tracker.model.sam_mask_decoder";
const MEM: &str = "tracker.model.maskmem_backbone";
const ENC: &str = "tracker.model.transformer.encoder";
const N: usize = 5184;
const SLOTS: usize = 16;
struct Memory {
    index: usize,
    image: Vec<f32>,
    masks: Vec<f32>,
    pointers: Vec<f32>,
}
#[derive(Default)]
pub(super) struct Tracker {
    history: Vec<Memory>,
    count: usize,
}
impl Model {
    fn down(&self, x: &B, side: usize, c: usize, k: usize, out: usize, p: &str) -> Result<B> {
        let stride = if k == 3 { 2 } else { k };
        assert_eq!(x.floats(), side * side * stride * stride * c);
        let y = self.buf(side * side * c * k * k)?;
        // SAFETY: the input stride is checked above and y holds every patch.
        check(unsafe {
            (self.api.down)(self.gpu.raw(), x.fp(), y.fp(), side as _, c as _, k as _)
        })?;
        self.linear(&y, p, c * k * k, out)
    }
    fn pack_masks(&self, masks: &[Detection], mode: i32) -> Result<B> {
        assert!(
            (1..=SLOTS).contains(&masks.len()) && masks.iter().all(|m| m.logits.len() == 288 * 288)
        );
        let x = self.put(
            &masks
                .iter()
                .flat_map(|m| m.logits.iter().copied())
                .collect::<Vec<_>>(),
        )?;
        let y = self.buf(1008 * 1008 * masks.len())?;
        // SAFETY: input planes and packed output dimensions match the selected mode.
        check(unsafe { (self.api.mux)(self.gpu.raw(), x.fp(), y.fp(), masks.len() as _, mode) })?;
        Ok(y)
    }
    fn remember(&self, img: &B, masks: &[Detection], first: bool) -> Result<Vec<f32>> {
        let planes = self.pack_masks(masks, first as i32)?;
        let mut x = self.buf(1152 * 1152 * 32)?;
        // SAFETY: every valid slot has a 1008-square plane, x includes all 16 condition channels.
        check(unsafe {
            (self.api.pack)(
                self.gpu.raw(),
                planes.fp(),
                x.fp(),
                masks.len() as _,
                first as _,
            )
        })?;
        let p = format!("{MEM}.mask_downsampler.encoder");
        let mut c = 32;
        for (i, n) in [16, 64, 256, 1024].into_iter().enumerate() {
            x = self.down(&x, 576 >> i, c, 3, n, &format!("{p}.{}", 3 * i))?;
            x = self.combine(&self.norm(&x, &format!("{p}.{}", 3 * i + 1), n)?, None, 1)?;
            c = n;
        }
        x = self.add(
            &self.linear(&x, &format!("{p}.12"), 1024, 256)?,
            &self.linear(img, &format!("{MEM}.pix_feat_proj"), 256, 256)?,
        )?;
        for i in 0..2 {
            let l = format!("{MEM}.fuser.layers.{i}");
            let w = self.weight(&format!("{l}.dwconv.weight"), 49 * 256)?;
            let b = self.weight(&format!("{l}.dwconv.bias"), 256)?;
            let y = self.buf(N * 256)?;
            // SAFETY: 72-square 256-channel maps and one 7-square filter per channel.
            check(unsafe { (self.api.depth)(self.gpu.raw(), x.fp(), w.fp(), b.fp(), y.fp()) })?;
            let y = self.norm(&y, &format!("{l}.norm"), 256)?;
            let y = self.linear(&y, &format!("{l}.pwconv1"), 256, 1024)?;
            let y = self.linear(
                &self.combine(&y, None, 1)?,
                &format!("{l}.pwconv2"),
                1024,
                256,
            )?;
            let gamma = self.weight(&format!("{l}.gamma"), 256)?;
            // SAFETY: y has N rows with 256 scales each.
            check(unsafe { (self.api.scale)(self.gpu.raw(), y.fp(), gamma.fp()) })?;
            x = self.add(&x, &y)?;
        }
        let mut bias = [0.; 256];
        for (i, row) in read(&self.w, "tracker.model.no_obj_embed_spatial", SLOTS * 256)?
            .as_chunks::<256>()
            .0
            .iter()
            .enumerate()
        {
            if masks.get(i).is_none_or(|m| m.score <= 0.5 && !first) {
                for (a, b) in bias.iter_mut().zip(row) {
                    *a += b;
                }
            }
        }
        self.add(&x, &self.put(&bias)?)?.to_f32()
    }
    fn dense_pe(&self, p: &str) -> Result<B> {
        let g = read(
            &self.w,
            &format!("{p}.positional_encoding_gaussian_matrix"),
            256,
        )?;
        let mut pe = vec![0.; N * 256];
        for (i, row) in pe.as_chunks_mut::<256>().0.iter_mut().enumerate() {
            let x = ((i % 72) as f32 + 0.5) / 36. - 1.;
            let y = ((i / 72) as f32 + 0.5) / 36. - 1.;
            for j in 0..128 {
                (row[j], row[j + 128]) =
                    (std::f32::consts::TAU * (x * g[j] + y * g[128 + j])).sin_cos();
            }
        }
        self.put(&pe)
    }
    pub(super) fn dense_mask(&self, mut x: B) -> Result<B> {
        let p = format!("{P}.mask_downscaling");
        for (i, c) in [1, 4].into_iter().enumerate() {
            x = self.down(&x, 144 >> i, c, 2, c * 4, &format!("{p}.{}", 3 * i))?;
            x = self.combine(
                &self.norm(&x, &format!("{p}.{}", 3 * i + 1), 4 * c)?,
                None,
                1,
            )?;
        }
        self.linear(&x, &format!("{p}.6"), 16, 256)
    }
    fn initial_pointers(&self, trunk: &B, masks: &[Detection]) -> Result<Vec<f32>> {
        let img = self.neck(trunk, 2)?;
        let pe = self.dense_pe(&format!("{P}.pe_layer"))?;
        let mut tokens = vec![];
        for (key, count) in [("obj_score_token", 1), ("iou_token", 1), ("mask_tokens", 4)] {
            tokens.extend(read(&self.w, &format!("{D}.{key}.weight"), count * 256)?);
        }
        tokens.extend(read(&self.w, &format!("{P}.not_a_point_embed.weight"), 256)?.repeat(2));
        let tokens = self.put(&tokens)?;
        let mut ptrs = vec![];
        for mask in masks {
            let x = self.pack_masks(std::slice::from_ref(mask), 2)?;
            let low = self.down(
                &x,
                252,
                1,
                4,
                1,
                "tracker.model.interactive_mask_downsample",
            )?;
            let x = self.buf(288 * 288)?;
            // SAFETY: mode 3 resizes one downsampled plane from 252 to 288.
            check(unsafe { (self.api.mux)(self.gpu.raw(), low.fp(), x.fp(), 1, 3) })?;
            let x = self.add(&img, &self.dense_mask(x)?)?;
            let (t, _) = self.transform(D, &tokens, &pe, x)?;
            ptrs.extend(
                self.mlp(
                    &t.view(2 * 1024, 1024)?,
                    "tracker.model.interactive_obj_ptr_proj",
                    &[256; 4],
                )?
                .to_f32()?,
            );
        }
        ptrs.resize(SLOTS * 256, 0.);
        Ok(ptrs)
    }
    fn rotate(&self, x: &B, rows: usize) -> Result<()> {
        assert!(x.floats() >= rows * 256);
        // SAFETY: only the spatial prefix of this projection is rotated.
        check(unsafe { (self.api.rope)(self.gpu.raw(), x.fp(), rows as _) })
    }
    fn observe(&self, img: &B, history: &[Memory], index: usize, total: usize) -> Result<B> {
        let pos = sine((0..N).flat_map(|i| [(i / 72 + 1) as f32 / 72., (i % 72 + 1) as f32 / 72.]));
        let tpos = read(&self.w, "tracker.model.maskmem_tpos_enc", 7 * 256)?;
        let mut images = vec![];
        let mut masks = vec![];
        let mut positions = vec![];
        let mut times = vec![];
        for (i, m) in history.iter().enumerate() {
            let age = index - m.index;
            if i == 0 || age <= 6 {
                images.extend_from_slice(&m.image);
                masks.extend_from_slice(&m.masks);

                let row = if m.index == history[0].index {
                    if age <= 6 {
                        6 - age
                    } else {
                        6
                    }
                } else {
                    age - 1
                };
                positions.extend(
                    pos.iter()
                        .enumerate()
                        .map(|(i, v)| v + tpos[row * 256 + i % 256]),
                );
            }
            let time = age as f32 / (total.min(16) - 1) as f32;
            let mut ts = [0.; 256];
            for j in 0..128 {
                (ts[j], ts[j + 128]) = (time / 10000f32.powf((j / 2) as f32 / 64.)).sin_cos();
            }
            times.extend(ts);
        }
        let times = self
            .linear(
                &self.put(&times)?,
                "tracker.model.obj_ptr_tpos_proj",
                256,
                256,
            )?
            .to_f32()?;
        for (m, t) in history.iter().zip(times.as_chunks::<256>().0.iter()) {
            images.resize(images.len() + SLOTS * 256, 0.);
            masks.extend_from_slice(&m.pointers);
            positions.extend(t.repeat(SLOTS));
        }
        let (mi, mm, mp) = (self.put(&images)?, self.put(&masks)?, self.put(&positions)?);
        let mut x = self.add(
            img,
            &self.put(&pos.iter().map(|v| v * 0.1).collect::<Vec<_>>())?,
        )?;
        for i in 0..4 {
            let p = format!("{ENC}.layers.{i}");
            let proj = |v: &B, k: &str| self.linear(v, &format!("{p}.{k}_proj"), 256, 256);
            let a = self.norm(&x, &format!("{p}.norm1"), 256)?;
            let q = proj(&a, "self_attn_q")?;
            let k = proj(&a, "self_attn_k")?;
            self.rotate(&q, N)?;
            self.rotate(&k, N)?;
            let y = self.attn(&q, &k, &proj(&a, "self_attn_v")?, 0, 256)?;
            x = self.add(&x, &proj(&y, "self_attn_out")?)?;
            let a = self.norm(&x, &format!("{p}.norm2"), 256)?;
            let q = self.add(
                &proj(&a, "cross_attn_q")?,
                &proj(img, "image_cross_attn_q")?,
            )?;
            let k = self.add(
                &self.add(
                    &proj(&mm, "cross_attn_k")?,
                    &proj(&mi, "image_cross_attn_k")?,
                )?,
                &mp,
            )?;
            self.rotate(&q, N)?;
            self.rotate(&k, N * history.len().min(7))?;
            let y = self.attn(&q, &k, &proj(&mm, "cross_attn_v")?, 0, 256)?;
            x = self.add(&x, &proj(&y, "cross_attn_out")?)?;
            let a = self.norm(&x, &format!("{p}.norm3"), 256)?;
            let a = self.linear(&a, &format!("{p}.linear1"), 256, 2048)?;
            x = self.add(
                &x,
                &self.linear(
                    &self.combine(&a, None, 1)?,
                    &format!("{p}.linear2"),
                    2048,
                    256,
                )?,
            )?;
        }
        self.norm(&x, &format!("{ENC}.norm"), 256)
    }
    fn propagate(&self, trunk: &B, x: B, count: usize) -> Result<(Vec<Detection>, Vec<f32>)> {
        let mut tokens = vec![];
        for (key, n) in [
            ("obj_score_token", 16),
            ("iou_token", 16),
            ("mask_tokens", 48),
        ] {
            tokens.extend(read(&self.w, &format!("{M}.{key}.weight"), n * 256)?);
        }
        let valid = read(&self.w, "tracker.model.output_valid_embed", SLOTS * 256)?;
        let invalid = read(&self.w, "tracker.model.output_invalid_embed", SLOTS * 256)?;
        for (i, v) in tokens[32 * 256..].iter_mut().enumerate() {
            let slot = i / (3 * 256);
            *v += if slot < count { &valid } else { &invalid }[slot * 256 + i % 256];
        }
        let (t, x) = self.transform(
            M,
            &self.put(&tokens)?,
            &self.dense_pe("tracker.model.image_pe_layer")?,
            x,
        )?;
        let skip = |i| {
            self.linear(
                &self.pyramid(trunk, i, "propagation_convs")?,
                &format!("{M}.conv_s{i}"),
                256,
                32 << i,
            )
        };
        let p = format!("{M}.output_upscaling");
        let z = self.add(&self.up(&x, &format!("{p}.0"), 72, 256, 64)?, &skip(1)?)?;
        let z = self.combine(&self.norm(&z, &format!("{p}.1"), 64)?, None, 1)?;
        let z = self.combine(
            &self.up(&z, &format!("{p}.3"), 144, 64, 32)?,
            Some(&skip(0)?),
            1,
        )?;
        let mut pointers = vec![];
        let mut objects = vec![];
        for i in 0..count {
            let head = |row: usize, key: &str, n| {
                self.mlp(
                    &t.view(row * 1024, 1024)?,
                    &format!("{M}.{key}"),
                    &[256, 256, 256, n],
                )
            };
            let score = sigmoid(head(i, "pred_obj_score_head", 1)?.to_f32()?[0]);
            let ious = head(16 + i, "iou_prediction_head", 3)?.to_f32()?;
            let j = (0..3).max_by(|&a, &b| ious[a].total_cmp(&ious[b])).unwrap();
            let row = 32 + 3 * i + j;
            let mut ptr = self.mlp(
                &t.view(row * 1024, 1024)?,
                "tracker.model.obj_ptr_proj",
                &[256; 4],
            )?;
            let logits = if score > 0.5 {
                let h = head(row, &format!("output_hypernetworks_mlps.{j}"), 32)?;
                self.product(&h, &z, None, 32, 288 * 288)?.to_f32()?
            } else {
                ptr = self.linear(&ptr, "tracker.model.no_obj_ptr_linear", 256, 256)?;
                vec![-1024.; 288 * 288]
            };
            if !score.is_finite() || logits.iter().chain(&ious).any(|v| !v.is_finite()) {
                return Err(Error("nonfinite tracker output".into()));
            }
            pointers.extend(ptr.to_f32()?);
            objects.push(Detection::from_mask(logits, score));
        }
        pointers.resize(SLOTS * 256, 0.);
        Ok((objects, pointers))
    }
}
impl Detection {
    pub(super) fn from_mask(logits: Vec<f32>, score: f32) -> Self {
        let mut b = [288, 288, 0, 0];
        for (i, &v) in logits.iter().enumerate() {
            if v > 0. {
                b = [
                    b[0].min(i % 288),
                    b[1].min(i / 288),
                    b[2].max(i % 288 + 1),
                    b[3].max(i / 288 + 1),
                ];
            }
        }
        Self {
            logits,
            score,
            bbox: if b[2] == 0 {
                [0.; 4]
            } else {
                b.map(|v| v as f32 / 288.)
            },
        }
    }
}
impl Tracker {
    pub(super) fn seed(
        &mut self,
        model: &Model,
        trunk: &B,
        masks: &[Detection],
        index: usize,
    ) -> Result<()> {
        if !(1..=SLOTS).contains(&masks.len()) {
            return Err(Error("expected 1..16 initial tracks".into()));
        }
        self.count = masks.len();
        let img = model.pyramid(trunk, 2, "propagation_convs")?;
        self.history.push(Memory {
            index,
            image: img.to_f32()?,
            masks: model.remember(&img, masks, true)?,
            pointers: model.initial_pointers(trunk, masks)?,
        });
        Ok(())
    }
    pub(super) fn next(
        &mut self,
        model: &Model,
        trunk: &B,
        index: usize,
        total: usize,
    ) -> Result<Vec<Detection>> {
        let img = model.pyramid(trunk, 2, "propagation_convs")?;
        let x = model.observe(&img, &self.history, index, total)?;
        let (masks, pointers) = model.propagate(trunk, x, self.count)?;
        if index + 1 < total {
            if self.history.len() == 16 {
                self.history.remove(1);
            }
            if self.history.len() >= 7 {
                let old = self.history.len() - 6;
                self.history[old].image = vec![];
                self.history[old].masks = vec![];
            }
            self.history.push(Memory {
                index,
                image: img.to_f32()?,
                masks: model.remember(&img, &masks, false)?,
                pointers,
            });
        }
        Ok(masks)
    }
}
#[test]
#[ignore = "requires CPU temporal fixture and exclusive GPU access"]
fn temporal_parity() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("SAM31_REFERENCE").unwrap());
    let checkpoint = std::path::PathBuf::from(std::env::var_os("SAM31_CHECKPOINT").unwrap());
    let model = Model::open(&checkpoint, 0)?;
    let output = dir.join("native");
    std::fs::create_dir_all(&output).map_err(err)?;
    let data = |name: &str| -> Result<Vec<f32>> {
        Ok(std::fs::read(dir.join(name))
            .map_err(err)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|a| f32::from_le_bytes(*a))
            .collect())
    };
    let trunk = model.put(&data("trunk.bin")?)?;
    let candidates = data("masks.bin")?;
    let mask = Detection::from_mask(candidates[2 * 288 * 288..3 * 288 * 288].to_vec(), 1.);
    let mut tracker = Tracker::default();
    tracker.seed(&model, &trunk, &[mask], 0)?;
    let first = &tracker.history[0];
    save(&output, "spatial", &first.masks)?;
    save(&output, "pointers", &first.pointers)?;
    let x = model.observe(&model.put(&first.image)?, &tracker.history, 1, 2)?;
    save(&output, "observed", &x.to_f32()?)?;
    let (masks, _) = model.propagate(&trunk, x, 1)?;
    save(&output, "propagated", &masks[0].logits)?;
    for (name, n) in [
        ("spatial.bin", N * 256),
        ("pointers.bin", 16 * 256),
        ("observed.bin", N * 256),
        ("propagated.bin", 288 * 288),
    ] {
        tests::compare(&dir, &output, name, name, n);
    }
    Ok(())
}
