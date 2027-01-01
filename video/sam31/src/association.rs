//! Per-direction tracking policy from sam3_multiplex_base.py. Time is measured
//! in propagation steps, including when the caller walks the video backwards.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
pub(super) type Objects = BTreeMap<u64, Detection>;
pub(super) type Ids = BTreeSet<u64>;

#[derive(Default)]
struct Track {
    born: usize,
    misses: usize,
    life: i32,
    streak: usize,
    confirmed: Option<usize>,
    occluded: Option<usize>,
    last: Option<Detection>,
    duplicates: BTreeMap<u64, usize>,
}
#[derive(Default)]
pub(super) struct Policy {
    tracks: BTreeMap<u64, Track>,
    removed: Ids,
    pub hidden: Ids,
}
fn overlap(a: &Detection, b: &Detection) -> (f32, f32) {
    let [x, y, r, t] = a.bbox;
    let [x2, y2, r2, t2] = b.bbox;
    if x >= r2 || x2 >= r || y >= t2 || y2 >= t {
        return (0., 0.);
    }
    let (mut na, mut nb, mut common) = (0usize, 0usize, 0usize);
    for (&u, &v) in a.logits.iter().zip(&b.logits) {
        na += usize::from(u > 0.);
        nb += usize::from(v > 0.);
        common += usize::from(u > 0. && v > 0.);
    }
    (
        common as f32 / (na + nb - common).max(1) as f32,
        common as f32 / na.min(nb).max(1) as f32,
    )
}
impl Policy {
    pub fn start(&mut self, id: u64, t: usize, mask: &Detection, manual: bool) {
        self.removed.remove(&id);
        self.tracks.insert(
            id,
            Track {
                born: t,
                streak: 1,
                confirmed: manual.then_some(t),
                last: Some(mask.clone()),
                ..Default::default()
            },
        );
    }
    pub fn visible(&self, id: u64, t: usize) -> bool {
        !self.removed.contains(&id)
            && self
                .tracks
                .get(&id)
                .is_some_and(|s| s.confirmed.is_some_and(|c| c <= t + 2))
    }
    pub fn update(
        &mut self,
        t: usize,
        frame: usize,
        objects: &mut Objects,
        detections: Vec<Detection>,
        next: &mut u64,
        manual: &Ids,
    ) -> Ids {
        let mut matched = Ids::new();
        let mut strong = Ids::new();
        let mut refresh = Ids::new();
        self.hidden.clear();
        for det in detections {
            if !inside(&det) {
                continue;
            }
            let mut hits = vec![];
            for (&id, mask) in objects.iter() {
                let (iou, iom) = overlap(mask, &det);
                if iou > 0.1 {
                    matched.insert(id);
                    hits.push((id, iou, iom));
                }
                if iou >= 0.5 {
                    strong.insert(id);
                }
            }
            if hits.is_empty() {
                if det.score < 0.65 {
                    continue;
                }
                // Recover a recently absent object at the last visible location.
                let old = self
                    .tracks
                    .iter()
                    .filter(|(id, s)| {
                        !manual.contains(id)
                            && !matched.contains(id)
                            && s.occluded.is_some_and(|last| t - last <= 15)
                            && objects.get(id).is_some_and(|m| m.bbox == [0.; 4])
                    })
                    .filter_map(|(&id, s)| Some((id, overlap(s.last.as_ref()?, &det).0)))
                    .filter(|(_, v)| *v > 0.5)
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                let id = if let Some((id, _)) = old {
                    id
                } else {
                    let id = *next;
                    *next += 1;
                    self.start(id, t, &det, false);
                    id
                };
                objects.insert(id, det);
                matched.insert(id);
                strong.insert(id);
                refresh.insert(id);
                continue;
            }
            hits.sort_by_key(|(id, _, _)| (self.tracks[id].born, *id));
            let oldest = hits[0].0;
            for &(id, _, _) in hits.iter().skip(1) {
                if let Some(s) = self.tracks.get_mut(&id) {
                    let count = s.duplicates.entry(oldest).or_default();
                    *count += 1;
                    if t - s.born < 15 && *count >= 8 && !manual.contains(&id) {
                        self.removed.insert(id);
                    }
                }
            }
            if frame.is_multiple_of(16) && det.score >= 0.8 {
                let (id, _, iom) = hits.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                if iom >= 0.5 && objects[&id].score > 0.8 && !manual.contains(&id) {
                    let old = objects.get_mut(&id).unwrap();
                    for (a, b) in old.logits.iter_mut().zip(det.logits) {
                        if (*a > 0.) != (b > 0.) {
                            *a = b;
                        }
                    }
                    old.bbox = det.bbox;
                    refresh.insert(id);
                }
            }
        }
        let mut prior = vec![];
        for (&id, mask) in objects.iter() {
            let s = self.tracks.get_mut(&id).unwrap();
            if s.born != t {
                if matched.contains(&id) {
                    s.streak += 1;
                } else {
                    s.streak = 0;
                }
                if s.streak >= 3 {
                    s.confirmed.get_or_insert(t);
                }
                if strong.contains(&id) {
                    s.life = (s.life + 1).min(8);
                } else if mask.bbox != [0.; 4] && !manual.contains(&id) {
                    s.life = (s.life - 1).max(-4);
                    s.misses += 1;
                    if s.life <= 0 {
                        self.hidden.insert(id);
                    }
                    if t - s.born < 15 && s.misses >= 8 {
                        self.removed.insert(id);
                    }
                }
            }
            if mask.bbox == [0.; 4] {
                s.occluded = Some(t);
                self.hidden.insert(id);
            } else {
                if let Some(last) = s.occluded {
                    for &(other, prev) in &prior {
                        if last != prev && overlap(mask, &objects[&other]).0 >= 0.7 {
                            self.hidden.insert(if last > prev { id } else { other });
                        }
                    }
                    prior.push((id, last));
                }
                s.last = Some(mask.clone());
            }
        }
        for &id in &self.removed {
            if objects.remove(&id).is_some() {
                self.tracks.remove(&id);
                refresh.insert(id);
            }
        }
        refresh
    }
}
pub(super) fn same(a: &Detection, b: &Detection) -> bool {
    overlap(a, b).0 > 0.5
}

pub(super) fn inside(m: &Detection) -> bool {
    let [x, y, r, b] = m.bbox;
    [x + r, y + b].iter().all(|v| *v > 0.05 && *v < 1.95)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mask(values: &[f32]) -> Detection {
        Detection {
            score: 0.99,
            bbox: [0.1, 0.1, 0.9, 0.9],
            logits: values.to_vec(),
        }
    }
    #[test]
    fn confirm_recover_and_recondition() {
        let mut policy = Policy::default();
        let mut objects = Objects::new();
        let mut next = 1;
        let m = mask(&[1., 1., -1.]);
        for t in 0..3 {
            policy.update(t, t, &mut objects, vec![m.clone()], &mut next, &Ids::new());
            assert_eq!(policy.visible(1, 0), t == 2);
        }
        objects.insert(1, Detection::from_mask(vec![-10.; 3], 0.));
        policy.update(3, 3, &mut objects, vec![], &mut next, &Ids::new());
        assert!(policy.hidden.contains(&1));
        policy.update(4, 4, &mut objects, vec![m], &mut next, &Ids::new());
        assert_eq!(next, 2);
        assert!(policy.hidden.is_empty());
        let refresh = policy.update(
            16,
            16,
            &mut objects,
            vec![mask(&[1., 1., 1.])],
            &mut next,
            &Ids::new(),
        );
        assert!(refresh.contains(&1));
        assert_eq!(objects[&1].logits[2], 1.);
    }
    #[test]
    fn hotstart_removes_duplicates_and_unmatched() {
        let mut policy = Policy::default();
        let mut objects = Objects::new();
        let mut next = 4;
        for id in 1..=3 {
            let m = if id == 3 {
                mask(&[-1., 1.])
            } else {
                mask(&[1., -1.])
            };
            policy.start(id, 0, &m, false);
            objects.insert(id, m);
        }
        for t in 1..=8 {
            policy.update(
                t,
                t,
                &mut objects,
                vec![mask(&[1., -1.])],
                &mut next,
                &Ids::new(),
            );
        }
        assert_eq!(objects.keys().copied().collect::<Vec<_>>(), vec![1]);
        assert!(!policy.visible(2, 0) && !policy.visible(3, 0));
    }
}
