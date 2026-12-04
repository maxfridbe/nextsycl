//! A minimal reader of an ONNX file (protocol buffers): the graph's nodes (operator, name, inputs, outputs, integer and
//! float attributes) and its float tensors (initializers and Constant nodes' values). All the speaker model needs.

use std::collections::HashMap;

use nextsycl_audio::{Error, Result};

pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Default)]
pub struct Node {
    pub op: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub ints: HashMap<String, Vec<i64>>,
    pub floats: HashMap<String, f32>,
}

pub struct Graph {
    pub nodes: Vec<Node>,
    pub tensors: HashMap<String, Tensor>,
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

enum Val<'a> {
    Var(u64),
    Fix32(u32),
    Bytes(&'a [u8]),
}

impl<'a> Rd<'a> {
    fn varint(&mut self) -> Result<u64> {
        let (mut v, mut s) = (0u64, 0);
        loop {
            let c = *self.b.get(self.at).ok_or_else(|| Error("onnx: truncated".into()))?;
            self.at += 1;
            v |= ((c & 0x7f) as u64) << s;
            if c & 0x80 == 0 {
                return Ok(v);
            }
            s += 7;
            if s > 63 {
                return Err(Error("onnx: bad varint".into()));
            }
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or_else(|| Error("onnx: truncated".into()))?;
        self.at += n;
        Ok(s)
    }

    fn next(&mut self) -> Result<Option<(u64, Val<'a>)>> {
        if self.at >= self.b.len() {
            return Ok(None);
        }
        let tag = self.varint()?;
        let v = match tag & 7 {
            0 => Val::Var(self.varint()?),
            1 => {
                self.take(8)?;
                Val::Var(0)
            }
            2 => {
                let n = self.varint()? as usize;
                Val::Bytes(self.take(n)?)
            }
            5 => Val::Fix32(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes"))),
            w => return Err(Error(format!("onnx: wire type {w}"))),
        };
        Ok(Some((tag >> 3, v)))
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn packed_varints(b: &[u8]) -> Result<Vec<i64>> {
    let mut r = Rd { b, at: 0 };
    let mut v = Vec::new();
    while r.at < b.len() {
        v.push(r.varint()? as i64);
    }
    Ok(v)
}

/// A TensorProto: (name, tensor) when it holds floats
fn tensor(b: &[u8]) -> Result<Option<(String, Tensor)>> {
    let mut r = Rd { b, at: 0 };
    let (mut dims, mut dtype, mut name, mut raw, mut fl) = (Vec::new(), 0u64, String::new(), None, Vec::new());
    while let Some((f, v)) = r.next()? {
        match (f, v) {
            (1, Val::Var(d)) => dims.push(d as usize),
            (1, Val::Bytes(p)) => dims.extend(packed_varints(p)?.into_iter().map(|d| d as usize)),
            (2, Val::Var(t)) => dtype = t,
            (4, Val::Bytes(p)) => fl.extend(p.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
            (4, Val::Fix32(x)) => fl.push(f32::from_bits(x)),
            (8, Val::Bytes(p)) => name = text(p),
            (9, Val::Bytes(p)) => raw = Some(p),
            _ => {}
        }
    }
    if dtype != 1 {
        return Ok(None);
    }
    let data = match raw {
        Some(p) => p.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        None => fl,
    };
    Ok(Some((name, Tensor { dims, data })))
}

fn node(b: &[u8], tensors: &mut HashMap<String, Tensor>) -> Result<Node> {
    let mut r = Rd { b, at: 0 };
    let mut n = Node::default();
    let mut constant: Option<Tensor> = None;
    while let Some((f, v)) = r.next()? {
        match (f, v) {
            (1, Val::Bytes(p)) => n.inputs.push(text(p)),
            (2, Val::Bytes(p)) => n.outputs.push(text(p)),
            (3, Val::Bytes(p)) => n.name = text(p),
            (4, Val::Bytes(p)) => n.op = text(p),
            (5, Val::Bytes(p)) => {
                let mut a = Rd { b: p, at: 0 };
                let (mut name, mut ints, mut fv) = (String::new(), Vec::new(), None);
                while let Some((af, av)) = a.next()? {
                    match (af, av) {
                        (1, Val::Bytes(s)) => name = text(s),
                        (2, Val::Fix32(x)) => fv = Some(f32::from_bits(x)),
                        (3, Val::Var(i)) | (8, Val::Var(i)) => ints.push(i as i64),
                        (8, Val::Bytes(s)) => ints.extend(packed_varints(s)?),
                        (5, Val::Bytes(s)) if name == "value" => constant = tensor(s)?.map(|t| t.1),
                        _ => {}
                    }
                }
                if let Some(x) = fv {
                    n.floats.insert(name.clone(), x);
                }
                if !ints.is_empty() {
                    n.ints.insert(name, ints);
                }
            }
            _ => {}
        }
    }
    if let (Some(t), Some(o)) = (constant, n.outputs.first()) {
        tensors.insert(o.clone(), t);
    }
    Ok(n)
}

pub fn parse(b: &[u8]) -> Result<Graph> {
    let mut r = Rd { b, at: 0 };
    let mut graph = None;
    while let Some((f, v)) = r.next()? {
        if let (7, Val::Bytes(p)) = (f, v) {
            graph = Some(p);
        }
    }
    let g = graph.ok_or_else(|| Error("onnx: no graph".into()))?;
    let mut r = Rd { b: g, at: 0 };
    let (mut nodes, mut tensors) = (Vec::new(), HashMap::new());
    while let Some((f, v)) = r.next()? {
        match (f, v) {
            (1, Val::Bytes(p)) => nodes.push(node(p, &mut tensors)?),
            (5, Val::Bytes(p)) => {
                if let Some((n, t)) = tensor(p)? {
                    tensors.insert(n, t);
                }
            }
            _ => {}
        }
    }
    Ok(Graph { nodes, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64) -> Vec<u8> {
        let mut o = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                o.push(b);
                return o;
            }
            o.push(b | 0x80);
        }
    }

    fn field(f: u64, bytes: &[u8]) -> Vec<u8> {
        let mut o = varint(f << 3 | 2);
        o.extend(varint(bytes.len() as u64));
        o.extend_from_slice(bytes);
        o
    }

    #[test]
    fn reads_a_tiny_graph() {
        // a tensor [2] of floats named w, a Conv node with a strides attribute
        let mut t = Vec::new();
        t.extend(varint(1 << 3));
        t.extend(varint(2));
        t.extend(varint(2 << 3));
        t.extend(varint(1));
        t.extend(field(8, b"w"));
        t.extend(field(9, &[0, 0, 128, 63, 0, 0, 0, 64]));
        let mut attr = field(1, b"strides");
        attr.extend(field(8, &[2, 1]));
        let mut n = field(1, b"x");
        n.extend(field(1, b"w"));
        n.extend(field(2, b"y"));
        n.extend(field(3, b"c0"));
        n.extend(field(4, b"Conv"));
        n.extend(field(5, &attr));
        let mut g = field(1, &n);
        g.extend(field(5, &t));
        let m = field(7, &g);
        let gr = parse(&m).unwrap();
        assert_eq!(gr.nodes.len(), 1);
        assert_eq!((gr.nodes[0].op.as_str(), gr.nodes[0].name.as_str()), ("Conv", "c0"));
        assert_eq!(gr.nodes[0].ints["strides"], vec![2, 1]);
        assert_eq!(gr.tensors["w"].data, vec![1.0, 2.0]);
        assert_eq!(gr.tensors["w"].dims, vec![2]);
    }
}
