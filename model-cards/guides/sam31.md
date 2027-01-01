# SAM 3.1 segmentation and tracking

Give the `segment` job one base64 PNG and a list of pixel positions. Each point is
`[x, y, true]` for the object or `[x, y, false]` for a region to exclude. Coordinates
start at the top left of the original frame. Start inside the object and add a
negative point inside a neighboring object if necessary. This is local guidance.

The included 112 × 112 synthetic fixture places a positive point at (53, 56) inside
a circle. Run from the source root with the model installed.

```sh
dist/nextsycl video job segment --model sam3.1-interactive --gpu 0 --json @reference/sam31/segment.json --here > result.json
jq -er .mask_png result.json | base64 -d > mask.png
```

White selects the foreground. For text, use a short noun phrase such as
`red circle` or `ropes`. The following examples use the same synthetic image.

```sh
jq '{png,prompt:"red circle"}' reference/sam31/segment.json > concept.json
dist/nextsycl video job segment --model sam3.1-interactive --gpu 0 --here --json @concept.json > result.json
jq '{frames:[.png,.png,.png],prompt}' concept.json > track.json
dist/nextsycl video job track --model sam3.1-interactive --gpu 0 --here --json @track.json > tracked.json
```

Use `instances` for individual masks or `mask_png` for their union. Tracking returns
one result per frame under `frames`, with IDs starting at one. To select a specific
object, give `box_xyxy` in original pixels, optionally with points. Use `objects`
for multiple selections, for example `[{"points":[[53,56,true]]},{"box_xyxy":[89,11,106,34]}]`.
You can also seed tracking with a same-size grayscale `mask_png`.

To find similar objects, use `bounding_boxes` with normalized left, top, width
and height. Use `bounding_box_labels` for positive (1) and negative (0) examples.
For example, `{"text":"red circle","bounding_boxes":[[0.21,0.23,0.53,0.53]],"bounding_box_labels":[1]}`
can be combined with the fixture's `png` field. Without text the example defines the concept.

For interactive edits, send a `session` job. This example adds a point to frame
one and propagates to both ends of the sequence.

```sh
jq '{frames,actions:[{type:"add_prompt",frame_index:1,obj_id:7,points:[[53,56,true]]},{type:"propagate_in_video",propagation_direction:"both"}]}' track.json > edits.json
dist/nextsycl video job session --model sam3.1-interactive --gpu 0 --here --json @edits.json > edited.json
```

Object IDs connect results across frames. Text tracks normally require three
consecutive detections. Use `"hotstart":false` for shorter clips. Results include
`frame_index` and normalized `box_xywh`. The standalone SAM CLI also supports
local movies with FFmpeg and live JSON-line sessions with `--session`. Keep
local paths out of remote jobs.

Meta's [example notebook](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/examples/sam3.1_video_predictor_example.ipynb)
demonstrates video prompts. The [official model card](https://huggingface.co/facebook/sam3.1)
explains checkpoint access.
