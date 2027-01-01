//! Fixed-window CorridorKey graph. Validate the entire schedule before allocation.
use super::{err, ffi};
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Deserialize)]
pub struct Node {
    pub op: String,
    pub n: usize,
    args: Vec<usize>,
    pub dims: Vec<usize>,
    pub scalar: f32,
}

#[derive(Deserialize)]
struct Outputs {
    alpha: usize,
    fg: usize,
    baton: usize,
    rvm_state: usize,
}
#[derive(Deserialize)]
pub struct Graph {
    format: String,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    sha256: String,
    nodes: Vec<Node>,
    outputs: Outputs,
}
fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error(
            "Invalid CorridorKey graph or tensor dimensions".into(),
        ))
    }
}

impl Node {
    fn valid(&self, prior: &[Node]) -> bool {
        let n = self.n;
        if !(1..=536870912).contains(&n)
            || self.args.len() > 3
            || self.dims.len() > 11
            || self.args.iter().any(|&i| i >= prior.len())
            || self.dims.iter().any(|&x| x > 1048576)
            || !self.scalar.is_finite()
        {
            return false;
        }
        let lens: Vec<_> = self.args.iter().map(|&i| prior[i].n).collect();
        let dims = self.dims.as_slice();
        let a = lens.as_slice();
        match (self.op.as_str(), a, dims) {
            ("weight" | "index", [], []) => true,
            ("map", [table, _, ..], []) => *table == n && prior[self.args[0]].op == "index",
            ("add" | "sub" | "mul" | "div", [x, y], []) => {
                n.is_multiple_of(*x) && n.is_multiple_of(*y)
            }
            (
                "silu" | "neg" | "square" | "rsqrt" | "gelu" | "gelu_tanh" | "tanh" | "sigmoid",
                [x],
                [],
            ) => n == *x,
            ("mm", [x, y], [batch, m, cols, k]) => {
                batch * m * k == *x && batch * k * cols == *y && batch * m * cols == n
            }
            ("mean", [x], [c]) => n * c == *x,
            ("norm", [x, y, z], [c]) => {
                *x == n && y == c && z == c && n.is_multiple_of(*c) && self.scalar > 0.
            }
            ("softmax", [x, y], [c]) => {
                *x == n && *c > 0 && n.is_multiple_of(*c) && n.is_multiple_of(*y)
            }
            (
                "conv" | "deconv",
                [x, y, z],
                [batch, ci, h, w, co, oh, ow, k, stride, pad, groups],
            ) => {
                if dims.iter().any(|&i| i > 16384)
                    || *groups == 0
                    || *stride == 0
                    || *k > 64
                    || !ci.is_multiple_of(*groups)
                    || !co.is_multiple_of(*groups)
                {
                    return false;
                }
                let axis = |a: usize, b: usize| {
                    if self.op == "conv" {
                        a + 2 * pad >= *k && (a + 2 * pad - k) / stride + 1 == b
                    } else {
                        (a - 1) * stride + k == b + 2 * pad
                    }
                };
                batch * ci * h * w == *x
                    && batch * co * oh * ow == n
                    && *co == *z
                    && ci / groups * co * k * k == *y
                    && axis(*h, *oh)
                    && axis(*w, *ow)
            }
            _ => false,
        }
    }
}

impl Graph {
    fn validate(&self) -> Result<()> {
        let (w, h, t) = (self.width, self.height, self.frames);
        require(
            self.format == "CorridorKey-2.0-f32-v1"
                && (1..=16).contains(&t)
                && (128..=8192).contains(&w)
                && (128..=8192).contains(&h)
                && w % 128 == 0
                && h % 128 == 0
                && w * h * t <= 2097152
                && (6..=100000).contains(&self.nodes.len()),
        )?;
        let p = w * h * t;
        let state = (w * h / 4096 + 1) * 384;
        for (i, (op, size)) in [
            ("rgb", p * 3),
            ("radio", p * 3 / 16),
            ("moge", p * 3 * 49 / 1024),
            ("rvm", p * 3 / 16),
            ("state", state),
        ]
        .iter()
        .enumerate()
        {
            let node = &self.nodes[i];
            require(
                node.op == *op && node.n == *size && node.args.is_empty() && node.dims.is_empty(),
            )?;
        }
        for (i, node) in self.nodes.iter().enumerate().skip(5) {
            if !node.valid(&self.nodes[..i]) {
                return Err(Error(format!("Invalid CorridorKey node {i} ({})", node.op)));
            }
        }
        let o = &self.outputs;
        for (i, n) in [
            (o.alpha, p),
            (o.fg, 3 * p),
            (o.baton, p * 2),
            (o.rvm_state, state),
        ] {
            require(
                self.nodes
                    .get(i)
                    .is_some_and(|v| v.n == n && !v.args.is_empty()),
            )?;
        }
        Ok(())
    }
}

pub struct Model {
    pub graph: Graph,
    api: ffi::Api,
    gpu: Arc<Gpu>,
    constants: Vec<Option<DevBuf>>,
}
pub struct Prediction {
    pub alpha: Vec<f32>,
    pub fg: Vec<f32>,
    pub baton: Vec<f32>,
    pub state: Vec<f32>,
}

impl Model {
    pub fn open(gpu: &Arc<Gpu>, manifest: &Path, weights: &Path) -> Result<Self> {
        let api = ffi::Api::load()?;
        let mut data = Vec::new();
        File::open(manifest)
            .map_err(err)?
            .take(32 << 20)
            .read_to_end(&mut data)
            .map_err(err)?;
        let graph: Graph = serde_json::from_slice(&data).map_err(err)?;
        graph.validate()?;
        let mut file = File::open(weights).map_err(err)?;
        let bytes: usize = graph
            .nodes
            .iter()
            .filter(|n| matches!(n.op.as_str(), "weight" | "index"))
            .map(|n| 4 * n.n)
            .sum();
        require(file.metadata().map_err(err)?.len() == bytes as u64)?;
        let mut constants = Vec::new();
        let mut sha = Sha256::new();
        for node in &graph.nodes {
            if matches!(node.op.as_str(), "weight" | "index") {
                data.resize(node.n * 4, 0);
                file.read_exact(&mut data).map_err(err)?;
                sha.update(&data);
                let buf = DevBuf::new(gpu, data.len())?;
                buf.write(0, &data)?;
                constants.push(Some(buf));
            } else {
                constants.push(None);
            }
        }
        if format!("{:x}", sha.finalize()) != graph.sha256 {
            return Err(Error("CorridorKey weights SHA-256 mismatch".into()));
        }
        Ok(Self {
            graph,
            api,
            gpu: gpu.clone(),
            constants,
        })
    }
    pub fn eval(&self, inputs: [&[f32]; 5], cancel: &AtomicBool) -> Result<Prediction> {
        let g = &self.graph;
        let o = &g.outputs;
        let mut uses = vec![0; g.nodes.len()];
        for &i in
            g.nodes
                .iter()
                .flat_map(|n| &n.args)
                .chain([&o.alpha, &o.fg, &o.baton, &o.rvm_state])
        {
            uses[i] += 1;
        }
        // A queue-local free list keeps allocations alive until sync even across cancellation.
        let mut live: Vec<Option<DevBuf>> = (0..g.nodes.len()).map(|_| None).collect();
        let mut spare = std::collections::HashMap::<usize, Vec<DevBuf>>::new();
        for (i, x) in inputs.iter().enumerate() {
            require(x.len() == g.nodes[i].n)?;
            live[i] = Some(DevBuf::from_f32(&self.gpu, x)?);
        }
        let result = (|| {
            for (i, node) in g.nodes.iter().enumerate().skip(5) {
                // Bound the amount of submitted work ahead of cancellation.
                if i % 128 == 0 {
                    self.gpu.sync()?;
                }
                if self.constants[i].is_some() {
                    continue;
                }
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("CorridorKey cancelled".into()));
                }
                live[i] = Some(match spare.entry(node.n).or_default().pop() {
                    Some(v) => v,
                    None => DevBuf::f32(&self.gpu, node.n)?,
                });
                let args: Vec<_> = node
                    .args
                    .iter()
                    .map(|&j| self.constants[j].as_ref().or(live[j].as_ref()).unwrap())
                    .collect();
                self.api
                    .run(&self.gpu, node, live[i].as_ref().unwrap(), &args)?;
                for &j in &node.args {
                    uses[j] -= 1;
                    if uses[j] == 0 {
                        if let Some(buf) = live[j].take() {
                            spare.entry(buf.floats()).or_default().push(buf);
                        }
                    }
                }
            }
            Ok(())
        })();
        self.gpu.sync()?;
        result?;
        let read = |i: usize| live[i].as_ref().unwrap().to_f32();
        let y = Prediction {
            alpha: read(o.alpha)?,
            fg: read(o.fg)?,
            baton: read(o.baton)?,
            state: read(o.rvm_state)?,
        };
        require(
            y.alpha
                .iter()
                .chain(&y.fg)
                .chain(&y.baton)
                .chain(&y.state)
                .all(|x| x.is_finite()),
        )?;
        Ok(y)
    }
}

/// Exercise the same pointwise path used to gate attention heads.
pub fn selftest(gpu: &Arc<Gpu>) -> Result<()> {
    let api = ffi::Api::load()?;
    let x = DevBuf::from_f32(gpu, &[1., 2., 3., 4.])?;
    let gate = DevBuf::from_f32(gpu, &[0.5, 0.25])?;
    let y = DevBuf::f32(gpu, 4)?;
    let node = Node {
        op: "mul".into(),
        n: 4,
        args: vec![0, 1],
        dims: vec![],
        scalar: 0.,
    };
    api.run(gpu, &node, &y, &[&x, &gate])?;
    require(y.to_f32()? == [0.5, 0.5, 1.5, 1.])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn node(op: &str, n: usize, args: &[usize], dims: &[usize]) -> Node {
        Node {
            op: op.into(),
            n,
            args: args.to_vec(),
            dims: dims.to_vec(),
            scalar: 1.,
        }
    }
    #[test]
    fn bounds_check_schedule() {
        let inputs = [
            node("weight", 6, &[], &[]),
            node("weight", 12, &[], &[]),
            node("index", 8, &[], &[]),
        ];
        assert!(node("mm", 8, &[0, 1], &[1, 2, 4, 3]).valid(&inputs));
        assert!(!node("mm", 8, &[0, 1], &[1, 2, 4, 4]).valid(&inputs));
        assert!(!node("mm", 8, &[0, 3], &[1, 2, 4, 3]).valid(&inputs));
        assert!(node("map", 8, &[2, 0, 1], &[]).valid(&inputs));
        assert!(!node("map", 9, &[2, 0], &[]).valid(&inputs));
        assert!(!node("map", 6, &[0, 1], &[]).valid(&inputs));
        assert!(!node("softmax", 6, &[0, 1], &[0]).valid(&inputs));
    }
    #[test]
    fn validate_convolution() {
        let inputs = [
            node("weight", 32, &[], &[]),
            node("weight", 36, &[], &[]),
            node("weight", 4, &[], &[]),
        ];
        let mut op = node("conv", 16, &[0, 1, 2], &[1, 2, 4, 4, 4, 2, 2, 3, 1, 0, 2]);
        assert!(op.valid(&inputs));
        op.dims[8] = 0;
        assert!(!op.valid(&inputs));
        op.dims[8] = 1;
        op.dims[10] = 3;
        assert!(!op.valid(&inputs));
    }
}
