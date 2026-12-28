"""Generate synthetic video jobs and check their results. Requires NumPy and Pillow."""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
y, x = np.mgrid[:1008, :1008]


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def shapes(i):
    i = (0, 1, 2, 3, 2, 1)[i % 6]
    return (
        (x - 320 - i * 85) ** 2 + (y - 420 - i * 65) ** 2 < 190**2,
        (y >= 100) & (y < 300) & (x >= 800 - i * 70) & (x < 950 - i * 70),
    )


def frame(i, blank=False):
    a = np.full((1008, 1008, 3), 48, np.uint8)
    circle, rectangle = shapes(i)
    if not blank:
        a[circle] = [226, 70, 33]
    a[rectangle] = 210
    return png(a)


frames = [frame(i) for i in range(6)] * 3
jobs = {
    "segment": dict(png=frames[0], prompt="red circle"),
    "box": dict(png=frames[0], box_xyxy=[800, 100, 950, 300]),
    "track": dict(
        frames=frames[:4],
        objects=[[[320, 420, True]], dict(box_xyxy=[800, 100, 950, 300])],
    ),
    "text": dict(frames=[frame(0, True)] + frames[1:4], prompt="red circle"),
    "memory": dict(frames=frames, mask_png=png(shapes(0)[0].astype(np.uint8) * 255)),
}
for name, job in jobs.items():
    (out / f"{name}.json").write_text(json.dumps(job))
    if "--check" not in sys.argv:
        continue
    result = json.loads((out / f"{name}-result.json").read_text())
    outputs = result.get("frames", [result])
    assert len(outputs) == len(job.get("frames", [None]))
    for i, data in enumerate(outputs):
        ids = [m["id"] for m in data["instances"]]
        expected = (
            [] if name == "text" and i == 0 else [1, 2] if name == "track" else [1]
        )
        assert ids == expected, (name, i, ids)
        union = np.zeros_like(x, dtype=bool)
        for j, m in enumerate(data["instances"]):
            mask = (
                np.asarray(Image.open(io.BytesIO(base64.b64decode(m["mask_png"])))) > 0
            )
            union |= mask
            truth = shapes(i)[1 if name == "box" else j]
            iou = (mask & truth).sum() / (mask | truth).sum()
            print(name, i, m["id"], round(iou, 4))
            assert iou > 0.85, (name, i, j, iou)
        merged = (
            np.asarray(Image.open(io.BytesIO(base64.b64decode(data["mask_png"])))) > 0
        )
        assert np.array_equal(union, merged)
