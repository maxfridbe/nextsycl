//! Visual concept tokens. Pool the source image once and reuse its descriptors
//! across frames, so an example follows appearance rather than a fixed location.
use super::*;
use serde_json::Value;

#[derive(Default)]
pub(super) struct Geometry {
    points: Vec<([f32; 2], bool)>,
    boxes: Vec<([f32; 4], bool)>,
    pub cached: Option<Vec<f32>>,
}
impl Geometry {
    pub fn parse(spec: &Value) -> Result<Self> {
        let mut geo = Self::default();
        for (name, labels, is_box) in [
            ("bounding_boxes", "bounding_box_labels", true),
            ("example_points", "example_labels", false),
        ] {
            let Some(values) = spec.get(name) else {
                continue;
            };
            let values = values
                .as_array()
                .filter(|a| (1..=256).contains(&a.len()))
                .ok_or_else(|| Error(format!("invalid {name}")))?;
            let labels = spec
                .get(labels)
                .map(|v| {
                    v.as_array()
                        .filter(|a| a.len() == values.len())
                        .ok_or_else(|| Error("label count mismatch".into()))
                })
                .transpose()?;
            for (i, value) in values.iter().enumerate() {
                let positive = match labels.map(|a| &a[i]) {
                    None => true,
                    Some(v) => v
                        .as_bool()
                        .or_else(|| v.as_u64().filter(|&n| n <= 1).map(|n| n == 1))
                        .ok_or_else(|| Error("expected binary label".into()))?,
                };
                if is_box {
                    let [x, y, w, h]: [f32; 4] =
                        serde_json::from_value(value.clone()).map_err(err)?;
                    if !(x >= 0.
                        && y >= 0.
                        && w > 0.
                        && h > 0.
                        && x + w <= 1.000001
                        && y + h <= 1.000001)
                    {
                        return Err(Error("expected normalized xywh examples".into()));
                    }
                    geo.boxes.push(([x + w / 2., y + h / 2., w, h], positive));
                } else {
                    let xy: [f32; 2] = serde_json::from_value(value.clone()).map_err(err)?;
                    if xy.iter().any(|x| !(0.0..=1.0).contains(x)) {
                        return Err(Error("expected normalized xy examples".into()));
                    }
                    geo.points.push((xy, positive));
                }
            }
        }
        Ok(geo)
    }
    pub fn empty(&self) -> bool {
        self.points.is_empty() && self.boxes.is_empty()
    }
}
const G: &str = "detector.geometry_encoder";
impl Model {
    fn examples<const C: usize>(
        &self,
        img: &B,
        items: &[([f32; C], bool)],
        tokens: &mut Vec<f32>,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let boxes = C == 4;
        let p = if boxes { "boxes" } else { "points" };
        let mut coords = vec![];
        let mut positions = vec![];
        let mut types = vec![];
        let labels = read(&self.w, &format!("{G}.label_embed.weight"), 512)?;
        for (a, label) in items {
            coords.extend_from_slice(a);
            if boxes {
                positions.extend(detector::sine([a[1], a[0]].into_iter()));
                positions.extend([a[3], a[2]]);
            } else {
                positions.extend(detector::sine(a.iter().copied()));
            }
            let k = *label as usize * 256;
            types.extend_from_slice(&labels[k..k + 256]);
        }
        let coords = self.put(&coords)?;
        let width = if boxes { 49 * 256 } else { 256 };
        let pooled = self.buf(items.len() * width)?;
        // SAFETY: normalized coordinates, 72x72x256 image and one C-major ROI per item.
        check(unsafe {
            (self.api.sample)(
                self.gpu.raw(),
                img.fp(),
                coords.fp(),
                pooled.fp(),
                items.len() as _,
                boxes as _,
            )
        })?;
        let project =
            |x: &B, kind: &str, k| self.linear(x, &format!("{G}.{p}_{kind}_project"), k, 256);
        let y = self.add(
            &project(&coords, "direct", C)?,
            &project(&pooled, "pool", width)?,
        )?;
        let y = self.add(&y, &project(&self.put(&positions)?, "pos_enc", 254 + C)?)?;
        tokens.extend(self.add(&y, &self.put(&types)?)?.to_f32()?);
        Ok(())
    }
    pub(super) fn geometry_tokens(&self, img: &B, geo: &Geometry) -> Result<B> {
        let mut tokens = vec![];
        if !geo.empty() {
            let x = self.norm(img, &format!("{G}.img_pre_norm"), 256)?;
            self.examples(&x, &geo.points, &mut tokens)?;
            self.examples(&x, &geo.boxes, &mut tokens)?;
        }
        tokens.extend(read(&self.w, &format!("{G}.cls_embed.weight"), 256)?);
        self.put(&tokens)
    }
}
#[test]
fn examples_validate_coordinates_and_labels() {
    use serde_json::json;
    for invalid in [
        json!({"example_points":[[-0.01,0.5]]}),
        json!({"bounding_boxes":[[0.8,0.8,0.4,0.4]]}),
        json!({"bounding_boxes":[[0.,0.,1.,1.]],"bounding_box_labels":[]}),
        json!({"example_points":[[0.2,0.1]],"example_labels":[2]}),
    ] {
        assert!(Geometry::parse(&invalid).is_err());
    }
}
