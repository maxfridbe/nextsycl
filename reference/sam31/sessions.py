"""Create and verify the synthetic example, edit and local movie jobs."""

import base64
import json
import subprocess
import sys
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
frames = json.loads((out / "track.json").read_text())["frames"][:3]
examples = dict(
    png=frames[0], bounding_boxes=[[0.13, 0.23, 0.375, 0.375]], bounding_box_labels=[1]
)
actions = [
    dict(
        type="add_prompt",
        frame_index=1,
        points=[[405, 485]],
        point_labels=[1],
        rel_coordinates=False,
        obj_id=42,
    ),
    dict(
        type="add_prompt",
        frame_index=1,
        points=[[0.775, 0.18]],
        point_labels=[0],
        obj_id=42,
        clear_old_points=False,
    ),
    dict(type="add_prompt", frame_index=1, box_xyxy=[730, 100, 880, 300], obj_id=7),
    dict(type="propagate_in_video"),
    dict(type="remove_object", obj_id=7, frame_index=1),
    dict(type="reset_session"),
    dict(
        type="add_mask",
        obj_id=12,
        frame_index=0,
        mask_png=json.loads((out / "memory.json").read_text())["mask_png"],
    ),
    dict(type="close_session"),
]
if "--check" not in sys.argv:
    occluded = json.loads((out / "memory.json").read_text())["frames"]
    occluded[5] = json.loads((out / "text.json").read_text())["frames"][0]
    occluded[6] = occluded[2]
    for name, data in [
        ("occlusion", dict(prompt="red circle", frames=occluded)),
        ("visual", examples),
        (
            "combo",
            dict(
                **examples,
                prompt="red circle",
                example_points=[[0.85, 0.18]],
                example_labels=[0],
            ),
        ),
        ("session", dict(frames=frames, actions=actions)),
    ]:
        (out / (name + ".json")).write_text(json.dumps(data))
    (out / "requests.jsonl").write_text("".join(json.dumps(v) + "\n" for v in actions))
    for i, frame in enumerate(frames):
        (out / f"seq{i}.png").write_bytes(base64.b64decode(frame))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "3",
            "-i",
            str(out / "seq%d.png"),
            "-c:v",
            "ffv1",
            str(out / "movie.mkv"),
        ],
        check=True,
    )
    sys.exit(0)


def mask(m):
    return np.asarray(Image.open(BytesIO(base64.b64decode(m["mask_png"])))) > 0


for name in ["visual", "combo"]:
    data = json.loads((out / f"{name}-result.json").read_text())
    target = mask(data)
    assert target[420, 320] and not target[180, 855]
    print(name, len(data["instances"]), data["instances"][0]["score"])
data = json.loads((out / "session-result.json").read_text())["outputs"]
for frame, ids in zip(
    data,
    [[42], [42], [7, 42], [7, 42], [7, 42], [7, 42], [42], [], [12], []],
    strict=True,
):
    assert [v["id"] for v in frame.get("instances", [])] == ids
assert [v["frame_index"] for v in data[3:6]] == [1, 2, 0]
for frame in data[3:6]:
    i = frame["frame_index"]
    a, b = map(mask, frame["instances"])
    assert a[180, 855 - 70 * i] and b[420 + 65 * i, 320 + 85 * i] and not (a & b).any()
assert data[7]["reset"] and data[-1]["closed"]
stream = [json.loads(line) for line in (out / "stream.jsonl").read_text().splitlines()]
assert stream[0]["frames"] == 3
assert [item for item in stream[1:] if item.get("type") != "done"] == data
video = [json.loads(line) for line in (out / "movie.jsonl").read_text().splitlines()]
assert [f["frame_index"] for f in video] == [0, 1, 2]
assert all(mask(frame)[420 + 65 * i, 320 + 85 * i] for i, frame in enumerate(video))
print(
    "Session, forward/reverse propagation, edits, removal, reset, mask seed and movie passed"
)


lost = json.loads((out / "occlusion-result.json").read_text())["frames"]
assert len(lost) == 18
for i, frame in enumerate(lost):
    ids = [item["id"] for item in frame["instances"]]
    assert ids == ([] if i == 5 else [1]), (i, ids)
print("18-frame concept tracking retained the ID across disappearance")
