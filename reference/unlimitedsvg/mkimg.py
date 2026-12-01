# Test pictures for Unlimited-SVG (tests/api/test-svg.py makes the same ones): a diagram, a logo (with transparency),
# a chart. The photo is any picture you have.   python -I mkimg.py OUT_DIR
import sys, math
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1]


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default(size=sz)


# diagram: a flow chart
im = Image.new("RGB", (1200, 800), "white")
d = ImageDraw.Draw(im)
for t, x, y in [("Upload", 100, 100), ("Encode", 500, 100), ("Decode", 900, 100), ("Validate", 500, 450), ("Render", 900, 450)]:
    d.rounded_rectangle((x - 20, y, x + 200, y + 120), radius=18, outline=(30, 60, 140), width=5, fill=(220, 232, 255))
    d.text((x + 90, y + 60), t, fill=(20, 20, 60), font=font(36), anchor="mm")


def arrow(x1, y1, x2, y2):
    d.line((x1, y1, x2, y2), fill=(60, 60, 60), width=5)
    a = math.atan2(y2 - y1, x2 - x1)
    d.polygon([(x2, y2), (x2 - 24 * math.cos(a - 0.4), y2 - 24 * math.sin(a - 0.4)), (x2 - 24 * math.cos(a + 0.4), y2 - 24 * math.sin(a + 0.4))],
              fill=(60, 60, 60))


arrow(300, 160, 475, 160)
arrow(700, 160, 875, 160)
arrow(1000, 220, 610, 445)
arrow(700, 510, 875, 510)
d.text((600, 720), "Figure 1: the pipeline", fill="black", font=font(32), anchor="mm")
im.save(f"{out}/diagram.png")

# logo: transparent, flat colours
im = Image.new("RGBA", (800, 800), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.ellipse((100, 100, 700, 700), fill=(232, 76, 61, 255))
d.ellipse((220, 220, 580, 580), fill=(255, 255, 255, 255))
d.polygon([(400, 250), (540, 520), (260, 520)], fill=(44, 62, 80, 255))
d.text((400, 760), "NEXTSYCL", fill=(44, 62, 80, 255), font=font(56), anchor="mm")
im.save(f"{out}/logo.png")

# chart: bars with axes and labels
im = Image.new("RGB", (1000, 700), "white")
d = ImageDraw.Draw(im)
d.text((500, 40), "Tokens a second by card", fill="black", font=font(34), anchor="mm")
d.line((120, 600, 920, 600), fill="black", width=3)
d.line((120, 600, 120, 100), fill="black", width=3)
for i, (n, v, c) in enumerate([("B70", 410, (52, 152, 219)), ("B65", 330, (46, 204, 113)), ("CPU", 60, (231, 126, 34)), ("Ref", 220, (155, 89, 182))]):
    x = 200 + i * 180
    d.rectangle((x, 600 - v, x + 110, 600), fill=c)
    d.text((x + 55, 625), n, fill="black", font=font(28), anchor="mm")
    d.text((x + 55, 585 - v), str(v), fill="black", font=font(24), anchor="mm")
for t in range(0, 501, 100):
    d.line((110, 600 - t, 120, 600 - t), fill="black", width=2)
    d.text((100, 600 - t), str(t), fill="black", font=font(20), anchor="rm")
im.save(f"{out}/chart.png")
print("ok")
