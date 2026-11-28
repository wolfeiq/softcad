"""Generate the small, repeatable grain tile used by the landing page."""

from pathlib import Path
from random import Random

from PIL import Image


size = 256
noise = Random(43)
pixels = []
for _ in range(size * size):
    value = round(max(0, min(255, noise.gauss(128, 52))))
    pixels.append((value, value, value))

image = Image.new("RGB", (size, size))
image.putdata(pixels)
image.save(Path(__file__).parent / "dist" / "assets" / "grain.png", optimize=True)
