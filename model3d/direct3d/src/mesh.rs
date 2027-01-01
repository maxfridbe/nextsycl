//! Static mesh I/O and Direct3D-V3 albedo baking. The geometry stays in the
//! input's coordinate system. Only UV chart boundaries split mesh vertices.
//! Source for the bake and atlas algorithms: DreamTechAI/Direct3D-V3,
//! direct3d/texture/bake.py at 9e5dbb7604f8e641735939c6b53a68f8d451c610.
//! Copyright (c) 2026 Direct3D-V3 contributors, MIT (mesh/LICENSE).

mod atlas;
mod bake;
mod ply;
pub use bake::bake;

use nextsycl_model3d::{
    mesh::{glb, obj},
    Error, Mesh, Result,
};

fn validate(m: &Mesh) -> Result<()> {
    m.validate().map_err(Error)?;
    if m.indices.is_empty() || m.positions.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error("Direct3D requires a nonempty triangle mesh with finite positions".into()));
    }
    Ok(())
}

/// Coarse or final static mesh. OBJ and GLB are decoded by the same readers as
/// the other native engines. All UVs have their origin at the top left.
pub fn read(bytes: &[u8]) -> Result<Mesh> {
    let mut m = if bytes.starts_with(b"glTF") {
        glb::read(bytes).map_err(Error)?
    } else if bytes.starts_with(b"ply\n") || bytes.starts_with(b"ply\r\n") {
        ply::read(bytes)?
    } else {
        let s = std::str::from_utf8(bytes).map_err(|_| Error("Expected OBJ, PLY or GLB mesh".into()))?;
        obj::read(s).map_err(Error)?
    };
    validate(&m)?;
    if m.normals.iter().flatten().any(|x| !x.is_finite()) {
        m.normals.clear();
    }
    if m.uvs.iter().flatten().any(|x| !x.is_finite()) {
        m.uvs.clear();
    }
    Ok(m)
}

/// Emulate the publisher's double-sided albedo material. The shared GLB
/// writer encodes single-sided materials. Shrinking false to true and padding
/// with whitespace keeps both chunk sizes and the binary payload unchanged.
fn albedo_glb(m: &Mesh) -> Result<Vec<u8>> {
    let mut out = glb::write(m).map_err(Error)?;
    let (mut json, _) = glb::chunks(&out).map_err(Error)?;
    json["materials"][0]["doubleSided"] = true.into();
    let js = json.to_string().into_bytes();
    let len = u32::from_le_bytes(out[12..16].try_into().unwrap()) as usize;
    if js.len() > len {
        return Err(Error("Unexpected GLB material layout".into()));
    }
    out[20..20 + js.len()].copy_from_slice(&js);
    out[20 + js.len()..20 + len].fill(b' ');
    Ok(out)
}

/// Output formats accepted by Direct3D-V3 infer.py.
pub fn write(m: &Mesh, extension: &str) -> Result<Vec<u8>> {
    validate(m)?;
    let textured = m.material.as_ref().is_some_and(|p| p.base_color.is_some());
    match extension.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "glb" if textured => albedo_glb(m),
        "glb" => glb::write(m).map_err(Error),
        _ if textured => Err(Error("Choose .glb to embed the albedo texture".into())),
        "obj" => Ok(obj::write(m).into_bytes()),
        "ply" => Ok(ply::write(m)),
        _ => Err(Error("Choose .glb, .obj or .ply".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextsycl_model3d::{mesh::Material, Texture};

    const ASCII: &str = "ply\r\nformat ascii 1.0\ncomment example\nelement vertex 4\nproperty float z\nproperty uchar red\nproperty double x\nproperty float y\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0 0\n0 255 1 0\n0 255 1 1\n0 0 0 1\n4 0 1 2 3\n";

    #[test]
    fn geometry_formats() {
        let mut m = read(ASCII.as_bytes()).unwrap();
        assert_eq!(m.indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(m.positions[2], [1., 1., 0.]);
        m.uvs = vec![[0., 1.], [1., 1.], [1., 0.], [0., 0.]];
        m.compute_normals();
        for format in ["OBJ", ".ply", "glb"] {
            let back = read(&write(&m, format).unwrap()).unwrap();
            assert_eq!(back.positions, m.positions);
            assert_eq!(back.uvs, m.uvs);
            assert_eq!(back.normals, m.normals);
            assert_eq!(back.indices, m.indices);
        }
        m.material = Some(Material { base_color: Some(Texture::new(1, 1)), ..Material::default() });
        let bytes = write(&m, "glb").unwrap();
        assert_eq!(glb::chunks(&bytes).unwrap().0["materials"][0]["doubleSided"], true);
        assert_eq!(read(&bytes).unwrap().material, m.material);
        assert!(write(&m, "ply").is_err());
        assert!(write(&m, "obj").is_err());
    }

    #[test]
    fn big_endian_and_malformed_ply() {
        let mut bytes = b"ply\nformat binary_big_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar ushort vertex_index\nend_header\n".to_vec();
        for v in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            bytes.extend(v.to_be_bytes());
        }
        bytes.extend([3, 0, 0, 0, 1, 0, 2]);
        let m = read(&bytes).unwrap();
        assert_eq!(m.positions[2], [0., 1., 0.]);
        bytes.pop();
        assert!(read(&bytes).is_err());
        for bad in ["4 0 1 2 4", "3 -1 0 1", "255 0", "2 0 1"] {
            assert!(read(ASCII.replace("4 0 1 2 3", bad).as_bytes()).is_err());
        }
        assert!(read(ASCII.replace("0 255 1 0", "0 255 NaN 0").as_bytes()).is_err());
    }
}
