# Unlimited-SVG

A picture redrawn as a structured, editable SVG: groups with ids, paths, text as `<text>` - diagrams, charts, CAD
drawings, logos, and photos as layered strokes. The SVG often runs past 10,000 tokens; the model keeps them all in view.

- **image.svg** `{image, temperature?, max_tokens?, seed?, render?, render_size?}`: the SVG (`svg`), closed and checked as
  XML on every answer - `valid` and, when not, `parse_error` (the parser's message, line and column). `truncated` says
  `max_tokens` (default 30000; the model has 32768 positions, the picture and prompt take 1060) stopped it before
  `</svg>`: what it wrote is cut back to its last whole element and closed. `render: true` adds `png`, the SVG drawn on
  the server (resvg, the server's fonts) at `render_size` (default 1024) - a preview without a browser.
- **Temperature** (the model's own advice): 0 (the default, greedy - the same SVG every time) to 0.3 for diagrams,
  CAD and charts, where geometry and text must be exact; 0.5 - 0.8 for photos and natural scenes, where greedy writing
  can fall into a loop and sampling gives more varied strokes. `seed` repeats a sampled run.
- The picture is seen whole at 2048 x 2048 (transparency flattened on white, the picture padded with grey to a square);
  the SVG's coordinates are those of that square at 1024 (`viewBox="0 0 1024 1024"`), the picture centred in it.
- While it writes, the SVG so far is in the job's progress (`image.status`), and the model's page (`/open/unlimited-svg/`)
  draws it live beside the picture.
- A job like the other image jobs: `image.cancel {label}` stops it within a token; dropping the call does not.
- image.vectorize takes it too (StarVector's method; `max_length` counts the picture and prompt).
