//! Stanford PLY 1.0. Read scalar vertex data and polygon lists in either byte
//! order or ASCII. Skip additional properties without allocating their lists.
use nextsycl_model3d::{Error, Mesh, Result};

#[derive(Clone, Copy)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return Err(Error(format!("PLY: unsupported scalar {s}"))),
        })
    }
    fn integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }
}

enum Data<'a> {
    Text(std::str::SplitAsciiWhitespace<'a>),
    Binary(&'a [u8], bool),
}

impl Data<'_> {
    fn scalar(&mut self, ty: Scalar) -> Result<f64> {
        macro_rules! number {
            ($T:ty) => {
                (match self {
                    Self::Text(it) => it
                        .next()
                        .and_then(|s| s.parse::<$T>().ok())
                        .ok_or_else(|| Error("PLY: invalid or missing number".into()))?,
                    Self::Binary(rest, little) => {
                        let (bytes, tail) =
                            rest.split_first_chunk().ok_or_else(|| Error("PLY: truncated data".into()))?;
                        *rest = tail;
                        if *little {
                            <$T>::from_le_bytes(*bytes)
                        } else {
                            <$T>::from_be_bytes(*bytes)
                        }
                    }
                }) as f64
            };
        }
        Ok(match ty {
            Scalar::I8 => number!(i8),
            Scalar::U8 => number!(u8),
            Scalar::I16 => number!(i16),
            Scalar::U16 => number!(u16),
            Scalar::I32 => number!(i32),
            Scalar::U32 => number!(u32),
            Scalar::F32 => number!(f32),
            Scalar::F64 => number!(f64),
        })
    }
    fn index(&mut self, ty: Scalar) -> Result<u32> {
        if !ty.integer() {
            return Err(Error("PLY: expected integer count or index".into()));
        }
        let value = self.scalar(ty)?;
        if value < 0.0 {
            return Err(Error("PLY: negative count or index".into()));
        }
        Ok(value as u32)
    }
}

struct Property<'a> {
    name: &'a str,
    count: Option<Scalar>,
    ty: Scalar,
}
struct Element<'a> {
    name: &'a str,
    count: usize,
    properties: Vec<Property<'a>>,
}

fn component(name: &str) -> Option<usize> {
    Some(match name {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        "nx" => 3,
        "ny" => 4,
        "nz" => 5,
        "s" | "u" | "texture_u" => 6,
        "t" | "v" | "texture_v" => 7,
        _ => return None,
    })
}

pub(super) fn read(bytes: &[u8]) -> Result<Mesh> {
    let mut lines = bytes.split_inclusive(|b| *b == b'\n');
    let mut rest = bytes;
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    let malformed = || Error("PLY: invalid header".into());
    loop {
        let line = lines.next().ok_or_else(malformed)?;
        rest = &rest[line.len()..];
        let line = std::str::from_utf8(line).map_err(|_| malformed())?;
        let fields: Vec<_> = line.split_ascii_whitespace().collect();
        match fields.as_slice() {
            ["ply"] | ["comment" | "obj_info", ..] | [] => (),
            ["format", kind, "1.0"] if format.is_none() => format = Some(*kind),
            ["element", name, count] => {
                let count = count.parse::<u32>().map_err(|_| malformed())? as usize;
                if count > bytes.len() {
                    return Err(malformed());
                }
                elements.push(Element { name, count, properties: Vec::new() });
            }
            ["property", ty, name] => elements.last_mut().ok_or_else(malformed)?.properties.push(Property {
                name,
                count: None,
                ty: Scalar::parse(ty)?,
            }),
            ["property", "list", n, ty, name] => elements.last_mut().ok_or_else(malformed)?.properties.push(Property {
                name,
                count: Some(Scalar::parse(n)?),
                ty: Scalar::parse(ty)?,
            }),
            ["end_header"] => break,
            _ => return Err(malformed()),
        }
    }
    let mut data = match format {
        Some("ascii") => Data::Text(
            std::str::from_utf8(rest).map_err(|_| Error("PLY: non-ASCII body".into()))?.split_ascii_whitespace(),
        ),
        Some("binary_little_endian") => Data::Binary(rest, true),
        Some("binary_big_endian") => Data::Binary(rest, false),
        _ => return Err(malformed()),
    };
    let mut out = Mesh::default();
    for element in elements {
        let vertex = element.name == "vertex";
        let face = element.name == "face";
        if element.properties.is_empty() && element.count != 0 {
            return Err(malformed());
        }
        let mut present = [false; 8];
        let mut corners = false;
        for p in &element.properties {
            if let Some(i) = component(p.name).filter(|_| vertex) {
                if p.count.is_some() || present[i] {
                    return Err(malformed());
                }
                present[i] = true;
            }
            if face && matches!(p.name, "vertex_indices" | "vertex_index") {
                if p.count.is_none() || corners {
                    return Err(malformed());
                }
                corners = true;
            }
        }
        if vertex && (!out.positions.is_empty() || !present[..3].iter().all(|b| *b)) {
            return Err(Error("PLY: expected one vertex element with x y z".into()));
        }
        if face && !corners {
            return Err(Error("PLY: missing face vertex_indices list".into()));
        }
        for _ in 0..element.count {
            let mut v = [0.0; 8];
            for p in &element.properties {
                if let Some(count) = p.count {
                    let n = data.index(count)?;
                    if face && matches!(p.name, "vertex_indices" | "vertex_index") {
                        if n < 3 {
                            return Err(Error("PLY: face has fewer than three vertices".into()));
                        }
                        let a = data.index(p.ty)?;
                        let mut b = data.index(p.ty)?;
                        for _ in 2..n {
                            let c = data.index(p.ty)?;
                            out.indices.extend([a, b, c]);
                            b = c;
                        }
                    } else {
                        for _ in 0..n {
                            data.scalar(p.ty)?;
                        }
                    }
                } else {
                    let value = data.scalar(p.ty)?;
                    if let Some(i) = component(p.name).filter(|_| vertex) {
                        v[i] = value as f32;
                    }
                }
            }
            if vertex {
                out.positions.push([v[0], v[1], v[2]]);
                if present[3..6].iter().all(|b| *b) {
                    out.normals.push([v[3], v[4], v[5]]);
                }
                if present[6] && present[7] {
                    out.uvs.push([v[6], 1.0 - v[7]]);
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn write(m: &Mesh) -> Vec<u8> {
    let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n",m.positions.len());
    if !m.normals.is_empty() {
        header.push_str("property float nx\nproperty float ny\nproperty float nz\n");
    }
    if !m.uvs.is_empty() {
        header.push_str("property float s\nproperty float t\n");
    }
    header.push_str(&format!("element face {}\nproperty list uchar uint vertex_indices\nend_header\n", m.triangles()));
    let mut bytes = header.into_bytes();
    for (i, p) in m.positions.iter().enumerate() {
        for v in p.iter().chain(m.normals.get(i).into_iter().flatten()) {
            bytes.extend(v.to_le_bytes());
        }
        if let Some([u, v]) = m.uvs.get(i) {
            bytes.extend(u.to_le_bytes());
            bytes.extend((1.0 - v).to_le_bytes());
        }
    }
    for tri in m.indices.as_chunks::<3>().0 {
        bytes.push(3);
        for i in tri {
            bytes.extend(i.to_le_bytes());
        }
    }
    bytes
}
