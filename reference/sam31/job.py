"""Write the synthetic single-click CLI job from check.py's PPM to stdout."""
import base64
import io
import json
import sys

from PIL import Image

png = io.BytesIO()
with Image.open(sys.argv[1]) as image:
    image.save(png, format="PNG")
print(json.dumps({"png": base64.b64encode(png.getvalue()).decode(), "points": [[480, 500, True]]}))
