"""Convert rendered turntable PNGs to small transparent WebP assets."""

from pathlib import Path

from PIL import Image


folder = Path(__file__).resolve().parent / "dist" / "assets" / "turntable"
sources = sorted(folder.glob("frame_*.png"))
if len(sources) != 36:
    raise RuntimeError(f"Expected 36 rendered frames, found {len(sources)}")

for source in sources:
    destination = source.with_suffix(".webp")
    with Image.open(source) as image:
        image.save(destination, "WEBP", quality=82, method=6, exact=True)
    print(destination.name, destination.stat().st_size)
