from PIL import Image, ImageEnhance, ImageFilter

SRC = "images.jpg"
OUT = "cartoon_pixel_200.png"
BLOCK = 40       # pixel grid: 32 = chunkier, 50 = more detail
COLORS = 12      # fewer colors = flatter, more cartoon-like
OUTLINE = True   # dark outlines around shapes
SIZE = 200

img = Image.open(SRC).convert("RGB")

# Center-crop to a square (shift left/top if the head is off-center)
w, h = img.size
side = min(w, h)
left, top = (w - side) // 2, (h - side) // 2
img = img.crop((left, top, left + side, top + side))

# Smooth out skin texture, then boost color and contrast
img = img.filter(ImageFilter.MedianFilter(5))
img = ImageEnhance.Color(img).enhance(1.4)
img = ImageEnhance.Contrast(img).enhance(1.2)

# Shrink to the pixel grid and flatten to a small palette
small = img.resize((BLOCK, BLOCK), Image.BILINEAR)
small = small.quantize(colors=COLORS, method=Image.MEDIANCUT).convert("RGB")

# Add dark outlines where colors change sharply
if OUTLINE:
    edges = small.convert("L").filter(ImageFilter.FIND_EDGES)
    mask = edges.point(lambda p: 255 if p > 40 else 0)
    dark = Image.new("RGB", small.size, (25, 20, 30))
    small = Image.composite(dark, small, mask)

# Scale up with hard edges to get crisp pixels
small.resize((SIZE, SIZE), Image.NEAREST).save(OUT)