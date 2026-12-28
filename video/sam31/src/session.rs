//! One editable sequence. The caller owns its lifetime and the frame reader.
use super::*;
use association::{Ids, Objects, Policy};
use geometry::Geometry;
use image::{
    imageops::{resize, FilterType},
    RgbImage,
};
use nextsycl_video::JobCtl;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::atomic::Ordering,
};

struct Concept {
    text: B,
    geo: Geometry,
    threshold: f32,
}
type Reader<'a> = dyn Fn(usize) -> Result<RgbImage> + 'a;
type Emit<'a> = dyn FnMut(Value) -> Result<()> + 'a;
pub struct Session<'a> {
    len: usize,
    read: Box<Reader<'a>>,
    size: Option<(u32, u32)>,
    concept: Option<Concept>,
    anchor: Option<usize>,
    edits: BTreeMap<usize, Objects>,
    clicks: BTreeMap<(usize, u64), Vec<job::Point>>,
    cache: VecDeque<(usize, Objects)>,
    manual: Ids,
    removed: Vec<Detection>,
    next: u64,
    closed: bool,
}
fn index(v: &Value, default: usize, len: usize) -> Result<usize> {
    let i = if v.is_null() {
        default
    } else {
        v.as_u64()
            .ok_or_else(|| Error("invalid frame index".into()))? as usize
    };
    if i >= len {
        return Err(Error("frame index out of range".into()));
    }
    Ok(i)
}
fn threshold(v: &Value, default: f32) -> Result<f32> {
    if v.is_null() {
        return Ok(default);
    }
    v.as_f64()
        .filter(|n| (0.0..=1.).contains(n))
        .map(|n| n as f32)
        .ok_or_else(|| Error("expected probability in [0,1]".into()))
}
fn object_id(spec: &Value) -> Result<u64> {
    spec["obj_id"]
        .as_u64()
        .filter(|&v| v <= u32::MAX as u64)
        .ok_or_else(|| Error("expected object ID".into()))
}
fn check_cancel(ctl: &JobCtl) -> Result<()> {
    if ctl.cancel.load(Ordering::Relaxed) {
        Err(Error("cancelled".into()))
    } else {
        Ok(())
    }
}
fn response(i: usize, objects: Objects, size: (u32, u32), min: f32) -> Result<Value> {
    let mut value = job::output(
        objects
            .into_iter()
            .filter(|(_, m)| m.score >= min)
            .collect(),
        size.0,
        size.1,
    )?;
    value["frame_index"] = json!(i);
    Ok(value)
}
fn mask_input(data: &Value, size: (u32, u32)) -> Result<Detection> {
    let mask = if let Some(rows) = data.as_array() {
        if rows.len() != size.1 as usize {
            return Err(Error("wrong mask height".into()));
        }
        let mut mask = image::GrayImage::new(size.0, size.1);
        for (y, row) in rows.iter().enumerate() {
            for (x, v) in row
                .as_array()
                .filter(|r| r.len() == size.0 as usize)
                .ok_or_else(|| Error("wrong mask width".into()))?
                .iter()
                .enumerate()
            {
                mask[(x as _, y as _)] = image::Luma([if v == true || v == 1 || v == 255 {
                    255
                } else if v == false || v == 0 {
                    0
                } else {
                    return Err(Error("invalid binary mask".into()));
                }]);
            }
        }
        mask
    } else {
        let rgb = job::image(data)?;
        if rgb.dimensions() != size {
            return Err(Error("mask size does not match frame".into()));
        }
        image::GrayImage::from_fn(size.0, size.1, |x, y| image::Luma([rgb[(x, y)][0]]))
    };
    let logits = resize(&mask, 288, 288, FilterType::Triangle)
        .iter()
        .map(|&v| if v >= 128 { 10. } else { -10. })
        .collect::<Vec<_>>();
    if !logits.iter().any(|v| *v > 0.) {
        return Err(Error("empty mask prompt".into()));
    }
    Ok(Detection::from_mask(logits, 1.))
}
impl<'a> Session<'a> {
    pub fn frame_count(&self) -> usize {
        self.len
    }
    pub fn new(len: usize, read: impl Fn(usize) -> Result<RgbImage> + 'a) -> Result<Self> {
        if len == 0 {
            return Err(Error("empty video".into()));
        }
        Ok(Self {
            len,
            read: Box::new(read),
            size: None,
            concept: None,
            anchor: None,
            edits: BTreeMap::new(),
            clicks: BTreeMap::new(),
            cache: VecDeque::new(),
            manual: Ids::new(),
            removed: vec![],
            next: 1,
            closed: false,
        })
    }
    pub(super) fn inline(spec: &'a Value) -> Result<Self> {
        if spec["kind"] == "segment" || (spec["kind"] == "session" && spec.get("png").is_some()) {
            Self::new(1, |_| job::image(&spec["png"]))
        } else {
            let frames = spec["frames"]
                .as_array()
                .ok_or_else(|| Error("expected inline PNG frames".into()))?;
            Self::new(frames.len(), |i| job::image(&frames[i]))
        }
    }
    fn reset(&mut self) {
        self.concept = None;
        self.anchor = None;
        self.edits.clear();
        self.clicks.clear();
        self.cache.clear();
        self.manual.clear();
        self.removed.clear();
        self.next = 1;
    }
    fn rgb(&mut self, i: usize) -> Result<RgbImage> {
        let rgb = (self.read)(i)?;
        let (w, h) = rgb.dimensions();
        if w == 0 || h == 0 || w > 4096 || h > 4096 || *self.size.get_or_insert((w, h)) != (w, h) {
            return Err(Error("inconsistent or invalid frame size".into()));
        }
        Ok(rgb)
    }
    fn at(&self, i: usize) -> Objects {
        let mut objects = self
            .cache
            .iter()
            .rev()
            .find(|(j, _)| *j == i)
            .map(|(_, o)| o.clone())
            .unwrap_or_default();
        if let Some(edits) = self.edits.get(&i) {
            objects.extend(edits.clone());
        }
        objects
    }
    fn remember(&mut self, i: usize, masks: &Objects) {
        self.cache.retain(|(j, _)| *j != i);
        self.cache.push_back((i, masks.clone()));
        while self.cache.len() > 16 || self.cache.iter().map(|(_, o)| o.len()).sum::<usize>() > 256
        {
            self.cache.pop_front();
        }
    }
    pub fn request(
        &mut self,
        model: &Model,
        merges: Option<&Path>,
        spec: &Value,
        ctl: &mut JobCtl,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        if self.closed {
            return Err(Error("session closed".into()));
        }
        let value = match spec["type"].as_str() {
            Some("add_prompt" | "add_mask") => self.apply(model, merges, spec, ctl)?,
            Some("propagate_in_video") => return self.propagate(model, spec, ctl, emit),
            Some("remove_object") => {
                let id = object_id(spec)?;
                let i = index(&spec["frame_index"], self.anchor.unwrap_or(0), self.len)?;
                let mut last = None;
                for (_, o) in &mut self.cache {
                    if let Some(mask) = o.remove(&id) {
                        last = Some(mask);
                    }
                }
                for o in self.edits.values_mut() {
                    if let Some(mask) = o.remove(&id) {
                        last = Some(mask);
                    }
                }
                let last = last.ok_or_else(|| Error("unknown object ID".into()))?;
                if self.concept.is_some() {
                    self.removed.push(last);
                }
                self.manual.remove(&id);
                self.clicks.retain(|(_, k), _| *k != id);
                response(i, self.at(i), self.size.unwrap(), 0.)?
            }
            Some("reset_session") => {
                self.reset();
                json!({"reset":true})
            }
            Some("close_session") => {
                self.reset();
                self.closed = true;
                json!({"closed":true})
            }
            Some("cancel_propagation") => {
                ctl.cancel.store(true, Ordering::Relaxed);
                json!({"cancelled":true})
            }
            _ => return Err(Error("unknown session action".into())),
        };
        emit(value)
    }
    pub(super) fn apply(
        &mut self,
        model: &Model,
        merges: Option<&Path>,
        spec: &Value,
        ctl: &mut JobCtl,
    ) -> Result<Value> {
        check_cancel(ctl)?;
        let idx = index(
            spec.get("frame_index")
                .unwrap_or(&spec["start_frame_index"]),
            0,
            self.len,
        )?;
        let rgb = self.rgb(idx)?;
        let size = rgb.dimensions();
        let mut geo = Geometry::parse(spec)?;
        let concept = spec
            .get("prompt")
            .or_else(|| spec.get("text"))
            .filter(|v| !v.is_null());
        let semantic = concept.is_some() || !geo.empty();
        let prior = spec.get("mask_png").or_else(|| spec.get("mask"));
        let explicit = spec.get("obj_id").map(|_| object_id(spec)).transpose()?;
        let has_points = spec.get("points").is_some() || spec.get("box_xyxy").is_some();
        if [
            semantic,
            has_points,
            prior.is_some(),
            spec.get("objects").is_some(),
        ]
        .into_iter()
        .filter(|x| *x)
        .count()
            != 1
        {
            return Err(Error(
                "choose one concept, selection, mask or object list".into(),
            ));
        }
        let min = threshold(&spec["output_prob_thresh"], 0.)?;
        // Reconstruct an evicted correction frame by walking from the closest anchor.
        if !semantic && !self.edits.contains_key(&idx) && !self.cache.iter().any(|(i, _)| *i == idx)
        {
            if let Some(&from) = self.edits.keys().min_by_key(|i| i.abs_diff(idx)) {
                let dir = if from < idx { "forward" } else { "backward" };
                self.propagate(model,&json!({"start_frame_index":from,"propagation_direction":dir,"max_frame_num_to_track":from.abs_diff(idx),"hotstart":false}),ctl,&mut |_|Ok(()))?;
            }
        }
        let mut current = self.at(idx);
        let mut edits = Objects::new();
        let len = self.len;
        let mut step = |j| {
            check_cancel(ctl)?;
            if let Some(f) = &mut ctl.progress {
                f(j, 34 * len);
            }
            Ok(())
        };
        let mut trunk = || model.trunk(&resize(&rgb, 1008, 1008, FilterType::Triangle), &mut step);
        if semantic {
            let text = match concept {
                Some(v) => v.as_str().ok_or_else(|| Error("expected text".into()))?,
                None => "visual",
            };
            let merges =
                merges.ok_or_else(|| Error("concept prompts require merges.txt".into()))?;
            let threshold = threshold(&spec["threshold"], 0.4)?;
            let text = model.text(&tokenizer::tokens(merges, text)?)?;
            let x = trunk()?;
            let det = model.detect_encoded(&x, &text, &mut geo, threshold, &mut step, None)?;
            self.reset();
            self.concept = Some(Concept {
                text,
                geo,
                threshold,
            });
            current.clear();
            for d in det {
                if self.len > 1 && !association::inside(&d) {
                    continue;
                }
                edits.insert(self.next, d);
                self.next += 1;
            }
        } else if let Some(data) = prior {
            edits.insert(explicit.unwrap_or(self.next), mask_input(data, size)?);
        } else {
            let groups = if let Some(a) = spec.get("objects") {
                a.as_array()
                    .filter(|a| (1..=200).contains(&a.len()))
                    .ok_or_else(|| Error("expected 1..200 selections".into()))?
                    .as_slice()
            } else {
                std::slice::from_ref(spec)
            };
            let x = trunk()?;
            let mut new_clicks = vec![];
            let mut next = self.next;
            let mut shared = None;
            for group in groups {
                step(33)?;
                let id = if group.get("obj_id").is_some() {
                    object_id(group)?
                } else {
                    next
                };
                next = next.max(id + 1);
                if edits.contains_key(&id) {
                    return Err(Error("duplicate object ID".into()));
                }
                let mut selection = if let Some(labels) = group.get("point_labels") {
                    let coords = group["points"]
                        .as_array()
                        .ok_or_else(|| Error("missing points".into()))?;
                    let labels = labels
                        .as_array()
                        .filter(|a| a.len() == coords.len())
                        .ok_or_else(|| Error("point label mismatch".into()))?;
                    let mut pts = vec![];
                    for (p, l) in coords.iter().zip(labels) {
                        let [mut u, mut v]: [f32; 2] =
                            serde_json::from_value(p.clone()).map_err(err)?;
                        if group["rel_coordinates"] != false {
                            u *= size.0 as f32;
                            v *= size.1 as f32;
                        }
                        let label = match l.as_u64() {
                            Some(0) => false,
                            Some(1) => true,
                            _ => return Err(Error("expected point labels 0 or 1".into())),
                        };
                        pts.push((u, v, label));
                    }
                    job::selection(&json!({"points":pts}), &rgb)?
                } else {
                    job::selection(group, &rgb)?
                };
                if let Some(old) = self
                    .clicks
                    .get(&(idx, id))
                    .filter(|_| group["clear_old_points"] == false)
                {
                    selection.points.splice(..0, old.iter().copied());
                }
                let previous = current.get(&id).map(|d| d.logits.as_slice());
                let refined;
                let frame = if previous.is_some() {
                    refined = model.interactive_frame(&x, previous)?;
                    &refined
                } else {
                    if shared.is_none() {
                        shared = Some(model.interactive_frame(&x, None)?);
                    }
                    shared.as_ref().unwrap()
                };
                let mut pred = model.decode(frame, &selection.points, selection.bbox, None)?;
                if pred.object <= 0. {
                    pred.logits.fill(-1024.);
                }
                edits.insert(
                    id,
                    Detection::from_mask(pred.logits, detector::sigmoid(pred.object)),
                );
                new_clicks.push(((idx, id), selection.points));
            }
            self.clicks.extend(new_clicks);
        }
        if !semantic {
            self.manual.extend(edits.keys().copied());
        }
        if let Some(id) = edits.keys().last() {
            self.next = self.next.max(id + 1);
        }
        current.extend(edits.clone());
        if current.len() > 200 {
            return Err(Error("too many objects".into()));
        }
        // Preserve all IDs at an anchor even after its decoded frames are evicted.
        self.edits.insert(idx, current.clone());
        self.cache.clear();
        self.anchor = Some(idx);
        self.remember(idx, &current);
        response(idx, current, size, min)
    }
    pub(super) fn propagate(
        &mut self,
        model: &Model,
        spec: &Value,
        ctl: &mut JobCtl,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        let anchor = self
            .anchor
            .ok_or_else(|| Error("add a prompt before propagation".into()))?;
        let start = index(&spec["start_frame_index"], anchor, self.len)?;
        let direction =
            spec["propagation_direction"]
                .as_str()
                .unwrap_or(if spec["kind"] == "track" {
                    "forward"
                } else {
                    "both"
                });
        let directions: &[bool] = match direction {
            "forward" => &[false],
            "backward" | "reverse" => &[true],
            "both" => &[false, true],
            _ => return Err(Error("expected forward, backward or both".into())),
        };
        let limit = spec["max_frame_num_to_track"]
            .as_u64()
            .unwrap_or(self.len as u64) as usize;
        let min = threshold(&spec["output_prob_thresh"], 0.)?;
        let size = self.size.unwrap();
        let initial = self.at(start);
        if initial.is_empty() && self.concept.is_none() && !self.edits.contains_key(&start) {
            return Err(Error("start at a prompted or cached frame".into()));
        }
        let semantic = self.concept.is_some() && spec["force_tracker_propagation"] != true;
        let delay = if semantic && self.len > 1 && spec["hotstart"] != false {
            15
        } else {
            0
        };
        for (pass, &reverse) in directions.iter().enumerate() {
            let count = limit.min(if reverse { start } else { self.len - start - 1 }) + 1;
            let mut policy = Policy::default();
            let mut queue = VecDeque::new();
            let mut buckets: Vec<(Vec<u64>, tracker::Tracker)> = vec![];
            for t in 0..count {
                let i = if reverse { start - t } else { start + t };
                let len = self.len;
                let mut step = |j| {
                    check_cancel(ctl)?;
                    if let Some(f) = &mut ctl.progress {
                        f((pass * len + t) * 34 + j, len * 34 * directions.len());
                    }
                    Ok(())
                };
                step(0)?;
                let rgb = self.rgb(i)?;
                let trunk =
                    model.trunk(&resize(&rgb, 1008, 1008, FilterType::Triangle), &mut step)?;
                let mut masks = Objects::new();
                let mut refresh = Ids::new();
                if t == 0 {
                    masks = initial.clone();
                    if let Some(c) = self
                        .concept
                        .as_mut()
                        .filter(|_| masks.is_empty() && start != anchor)
                    {
                        for det in model.detect_encoded(
                            &trunk,
                            &c.text,
                            &mut c.geo,
                            c.threshold,
                            &mut step,
                            None,
                        )? {
                            masks.insert(self.next, det);
                            self.next += 1;
                        }
                    }
                    for (&id, d) in &masks {
                        policy.start(id, t, d, self.manual.contains(&id));
                    }
                } else {
                    for (ids, tracker) in &mut buckets {
                        step(32)?;
                        masks.extend(
                            ids.iter()
                                .copied()
                                .zip(tracker.next(model, &trunk, t, count)?),
                        );
                    }
                    if let Some(c) = self.concept.as_mut().filter(|_| semantic) {
                        let mut det = model.detect_encoded(
                            &trunk,
                            &c.text,
                            &mut c.geo,
                            c.threshold,
                            &mut step,
                            None,
                        )?;
                        det.retain(|m| !self.removed.iter().any(|old| association::same(m, old)));
                        refresh =
                            policy.update(t, i, &mut masks, det, &mut self.next, &self.manual);
                    }
                    if let Some(changes) = self.edits.get(&i) {
                        for (&id, d) in changes {
                            masks.insert(id, d.clone());
                            refresh.insert(id);
                            policy.start(id, t, d, true);
                            policy.hidden.remove(&id);
                        }
                    }
                }
                if masks.len() > 200 {
                    return Err(Error("more than 200 active objects".into()));
                }
                if t + 1 < count {
                    buckets.retain(|(ids, _)| !ids.iter().any(|id| refresh.contains(id)));
                    let stable = buckets
                        .iter()
                        .flat_map(|(ids, _)| ids.iter().copied())
                        .collect::<Ids>();
                    let new = masks
                        .keys()
                        .filter(|id| !stable.contains(id))
                        .copied()
                        .collect::<Vec<_>>();
                    for ids in new.chunks(16) {
                        step(33)?;
                        let mut tracker = tracker::Tracker::default();
                        let selected = ids.iter().map(|id| masks[id].clone()).collect::<Vec<_>>();
                        tracker.seed(model, &trunk, &selected, t)?;
                        buckets.push((ids.to_vec(), tracker));
                    }
                }
                if spec["evict_cached_frame_outputs"] != true {
                    self.remember(i, &masks);
                }
                if pass == 0 || t != 0 {
                    masks.retain(|id, _| !policy.hidden.contains(id));
                    queue.push_back((t, i, masks));
                }
                while !queue.is_empty() && (t + 1 == count || queue.len() >= delay) {
                    let (when, frame, mut result) = queue.pop_front().unwrap();
                    if delay > 0 {
                        result.retain(|&id, _| policy.visible(id, when));
                    }
                    emit(response(frame, result, size, min)?)?;
                }
                step(34)?;
            }
        }
        if let Some(f) = &mut ctl.progress {
            f(
                self.len * 34 * directions.len(),
                self.len * 34 * directions.len(),
            );
        }
        Ok(())
    }
}
