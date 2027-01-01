"""Check NextSYCL's synthetic Direct3D outputs. Requires NumPy and Pillow.

Usage: python3 -IB reference/direct3d/meshes.py OUT [--guided]
Reads only the single-primitive GLB and binary PLY layouts written by this port.
"""
import argparse
import io
import json
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image


def glb(data, textured):
    magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    doc = json.loads(data[20:20 + length])
    n, kind = struct.unpack_from("<I4s", data, 20 + length)
    assert kind == b"BIN\0" and length + 28 + n == size

    def view(i):
        v = doc["bufferViews"][i]
        start = length + 28 + v.get("byteOffset", 0)
        assert "byteStride" not in v and v["buffer"] == 0
        return memoryview(data)[start:start + v["byteLength"]]

    def values(i):
        a = doc["accessors"][i]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        return np.frombuffer(view(a["bufferView"]), dtype, count=width * a["count"],
                             offset=a.get("byteOffset", 0)).reshape(-1, width)

    primitive, = doc["meshes"][0]["primitives"]
    attrs = primitive["attributes"]
    xyz = values(attrs["POSITION"])
    if textured:
        material = doc["materials"][primitive["material"]]
        assert material["doubleSided"]
        tex = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = doc["images"][doc["textures"][tex]["source"]]
        with Image.open(io.BytesIO(view(image["bufferView"]))) as im:
            assert im.size == (2048, 2048)
            assert any(lo < hi for lo, hi in im.convert("RGB").getextrema())
            print("embedded albedo", im.size, im.format)
        uv = values(attrs["TEXCOORD_0"])
        assert uv.shape == (len(xyz), 2) and np.isfinite(uv).all()
        assert uv.min() >= -1e-6 and uv.max() <= 1 + 1e-6
    return xyz, values(primitive["indices"]).reshape(-1, 3)


def ply(data):
    header, raw = data.split(b"end_header\n", 1)
    assert b"binary_little_endian" in header
    nv, nf = map(int, re.findall(b"element [a-z]+ ([0-9]+)", header))
    cols = header.count(b"property float ")
    xyz = np.frombuffer(raw, "<f4", count=nv * cols).reshape(nv, cols)[:, :3]
    faces = np.frombuffer(raw, [("n", "u1"), ("tri", "<u4", 3)], offset=4 * nv * cols)
    assert len(faces) == nf and (faces["n"] == 3).all()
    return xyz, faces["tri"]


def check(path):
    data = path.read_bytes()
    xyz, faces = ply(data) if path.suffix == ".ply" else glb(data, path.name == "bear.glb")
    assert len(xyz) and len(faces) and faces.max() < len(xyz)
    assert np.isfinite(xyz).all() and (np.ptp(xyz, axis=0) > 0).all()
    for start in range(0, len(faces), 100000):
        a, b, c = xyz[faces[start:start + 100000]].astype("float64").transpose(1, 0, 2)
        assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0).all()

    # Identify UV seam duplicates by exact position. Count undirected edges.
    positions, index = np.unique(xyz, axis=0, return_inverse=True)
    src = index.reshape(-1)[faces].astype(np.uint64)
    dst = src[:, [1, 2, 0]]
    keys = np.minimum(src, dst) * np.uint64(len(positions)) + np.maximum(src, dst)
    _, counts = np.unique(keys, return_counts=True)
    print(path.name, len(xyz), "vertices", len(faces), "triangles",
          np.count_nonzero(counts == 1), "boundary edges",
          np.count_nonzero(counts > 2), "edges with more than two faces")
    assert (counts == 2).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--guided", action="store_true")
    args = parser.parse_args()
    check(args.out / "bear.glb")
    check(args.out / "original.ply")
    if args.guided:
        check(args.out / "guided.glb")
