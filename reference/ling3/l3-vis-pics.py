# l3-vis-pics.py OUTDIR: the pictures of the ling3 vision checks (docs/ports/ling33-vision.md), drawn with PIL - nothing downloaded
import sys
from PIL import Image, ImageDraw, ImageFont
out = sys.argv[1]
BOLD = "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf"
def font(p, s): return ImageFont.truetype(p, s)

# 1. a red apple on a wooden table, 640 x 480 (20 x 15 positions, no resize)
im = Image.new("RGB", (640, 480), (235, 240, 245))
d = ImageDraw.Draw(im)
d.rectangle([0, 330, 640, 480], fill=(150, 100, 60))
for y in range(340, 480, 18):
    d.line([0, y, 640, y + 6], fill=(130, 85, 50), width=2)
d.ellipse([235, 150, 405, 320], fill=(200, 20, 30))
d.ellipse([265, 175, 300, 215], fill=(240, 120, 120))
d.line([320, 160, 330, 110], fill=(90, 60, 20), width=8)
d.polygon([(332, 125), (385, 105), (350, 145)], fill=(40, 150, 40))
d.ellipse([230, 315, 410, 335], fill=(120, 80, 45))
im.save(f"{out}/apple.png")

# 2. a yellow sign with words, 1024 x 320 (32 x 10 positions, no resize)
im = Image.new("RGB", (1024, 320), (250, 210, 20))
d = ImageDraw.Draw(im)
d.rectangle([12, 12, 1011, 307], outline=(20, 20, 20), width=10)
d.text((512, 115), "NO PARKING", font=font(BOLD, 110), fill=(15, 15, 15), anchor="mm")
d.text((512, 235), "8 AM - 6 PM", font=font(BOLD, 80), fill=(15, 15, 15), anchor="mm")
im.save(f"{out}/sign.png")

# 3. tall: a blue square above a green triangle, 384 x 768 (12 x 24 positions, no resize)
im = Image.new("RGB", (384, 768), (255, 255, 255))
d = ImageDraw.Draw(im)
d.rectangle([92, 90, 292, 290], fill=(30, 60, 220))
d.polygon([(192, 450), (322, 680), (62, 680)], fill=(30, 170, 60))
im.save(f"{out}/tall.png")

# 4. a red car on a road, 500 x 375 (resized to 512 x 384: 16 x 12 positions)
im = Image.new("RGB", (500, 375), (140, 200, 250))
d = ImageDraw.Draw(im)
d.rectangle([0, 250, 500, 375], fill=(70, 70, 75))
for x in range(0, 500, 80):
    d.rectangle([x + 10, 305, x + 50, 315], fill=(240, 240, 240))
d.rectangle([90, 170, 410, 255], fill=(210, 25, 25))
d.polygon([(160, 170), (200, 115), (320, 115), (360, 170)], fill=(200, 20, 20))
d.polygon([(175, 165), (207, 124), (255, 124), (255, 165)], fill=(180, 220, 250))
d.polygon([(265, 165), (265, 124), (313, 124), (345, 165)], fill=(180, 220, 250))
for cx in (160, 340):
    d.ellipse([cx - 38, 220, cx + 38, 296], fill=(20, 20, 20))
    d.ellipse([cx - 16, 242, cx + 16, 274], fill=(160, 160, 160))
d.ellipse([390, 185, 410, 205], fill=(255, 240, 150))
im.save(f"{out}/car.png")

# 5. the long prompt's picture: a street, a house, a red car and a green street sign MAPLE STREET, 1280 x 960 (40 x 30 positions)
im = Image.new("RGB", (1280, 960), (150, 205, 250))
d = ImageDraw.Draw(im)
d.rectangle([0, 620, 1280, 960], fill=(75, 75, 80))
for x in range(0, 1280, 160):
    d.rectangle([x + 20, 780, x + 110, 800], fill=(245, 245, 245))
d.rectangle([60, 300, 380, 620], fill=(180, 140, 100))
d.polygon([(40, 300), (220, 170), (400, 300)], fill=(120, 60, 40))
d.rectangle([180, 480, 260, 620], fill=(90, 50, 30))
d.rectangle([840, 180, 860, 640], fill=(110, 110, 110))
d.rectangle([700, 150, 1200, 260], fill=(20, 120, 50))
d.rectangle([700, 150, 1200, 260], outline=(255, 255, 255), width=6)
d.text((950, 205), "MAPLE STREET", font=font(BOLD, 72), fill=(255, 255, 255), anchor="mm")
d.rectangle([420, 560, 900, 700], fill=(210, 25, 25))
d.polygon([(520, 560), (580, 470), (760, 470), (820, 560)], fill=(200, 20, 20))
d.polygon([(540, 555), (590, 482), (665, 482), (665, 555)], fill=(180, 220, 250))
d.polygon([(675, 555), (675, 482), (750, 482), (800, 555)], fill=(180, 220, 250))
for cx in (520, 800):
    d.ellipse([cx - 55, 650, cx + 55, 760], fill=(20, 20, 20))
    d.ellipse([cx - 22, 683, cx + 22, 727], fill=(160, 160, 160))
im.save(f"{out}/street.png")
print("ok")
