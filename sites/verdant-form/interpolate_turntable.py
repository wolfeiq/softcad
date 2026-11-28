"""Create crisp motion-compensated frames between Blender turntable renders."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dist" / "assets" / "turntable"
OUTPUT = ROOT / "dist" / "assets" / "turntable_smooth"
OUTPUT.mkdir(parents=True, exist_ok=True)
MOBILE_OUTPUT = ROOT / "dist" / "assets" / "turntable_smooth_mobile"
MOBILE_OUTPUT.mkdir(parents=True, exist_ok=True)

source_paths = [SOURCE / f"frame_{i:02d}.webp" for i in range(36)]
if not all(path.is_file() for path in source_paths):
    raise RuntimeError("The 36 Blender turntable frames are required")

background = np.array([11, 19, 15], dtype=np.float32)
flow_solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def composed_gray(image):
    alpha = image[:, :, 3:4].astype(np.float32) / 255
    color = image[:, :, :3].astype(np.float32) * alpha + background * (1 - alpha)
    return cv2.cvtColor(color.astype(np.uint8), cv2.COLOR_RGB2GRAY)


def warp(image, flow, fraction, grid):
    return cv2.remap(
        image,
        grid - flow * fraction,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)


def interpolate(first, second, forward, backward, fraction, grid):
    left = warp(first, forward, fraction, grid)
    right = warp(second, backward, 1 - fraction, grid)
    left_weight = left[:, :, 3:4] / 255 * (1 - fraction)
    right_weight = right[:, :, 3:4] / 255 * fraction
    total_weight = left_weight + right_weight
    result = np.zeros_like(left)
    result[:, :, :3] = (
        left[:, :, :3] * left_weight + right[:, :, :3] * right_weight
    ) / np.maximum(total_weight, 1e-5)
    result[:, :, 3:4] = np.clip(total_weight, 0, 1) * 255
    return np.clip(result, 0, 255).astype(np.uint8)


for source_index, source_path in enumerate(source_paths):
    with Image.open(source_path) as image:
        first = np.array(image.convert("RGBA"))
    with Image.open(source_paths[(source_index + 1) % len(source_paths)]) as image:
        second = np.array(image.convert("RGBA"))
    height, width = first.shape[:2]
    grid = np.mgrid[0:height, 0:width][::-1].transpose(1, 2, 0).astype(np.float32)
    forward = flow_solver.calc(composed_gray(first), composed_gray(second), None)
    backward = flow_solver.calc(composed_gray(second), composed_gray(first), None)

    for subframe in range(3):
        result = first if subframe == 0 else interpolate(
            first, second, forward, backward, subframe / 3, grid
        )
        name = f"frame_{source_index * 3 + subframe:03d}.webp"
        full_image = Image.fromarray(result, "RGBA")
        full_image.save(
            OUTPUT / name, "WEBP", quality=84, method=3, exact=True
        )
        full_image.resize((512, 512), Image.Resampling.LANCZOS).save(
            MOBILE_OUTPUT / name, "WEBP", quality=84, method=3, exact=True
        )
    print(f"Generated {source_index + 1}/36 angles", flush=True)
