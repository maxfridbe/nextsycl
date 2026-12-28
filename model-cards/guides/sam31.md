# SAM 3.1 interactive frame segmentation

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

White selects the foreground. Each call starts a new selection. This port accepts
pixel coordinates and JSON booleans. It covers single frames only. Meta's
[example notebook](https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/examples/sam3.1_video_predictor_example.ipynb)
also covers text and tracking, which are outside this job. The
[official model card](https://huggingface.co/facebook/sam3.1) explains checkpoint access.
