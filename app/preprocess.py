"""Real-world image preprocessing utilities for handheld food photos."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def center_crop_ratio(img: Image.Image, ratio: float = 0.80) -> Image.Image:
    """Keep the central `ratio` portion along both axes to reduce cluttered table background."""
    if not 0.3 <= ratio <= 1.0:
        raise ValueError("ratio must be in [0.3, 1.0]")
    w, h = img.size
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left = (w - nw) // 2
    top = (h - nh) // 2
    return img.crop((left, top, left + nw, top + nh))


def gray_world_white_balance(img: Image.Image) -> Image.Image:
    """Correct warm/cool restaurant lighting tint via clamped Gray-World scaling."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    means = arr.mean(axis=(0, 1))
    gray = float(means.mean())
    if gray < 8.0:
        return img.copy()
    gains = np.clip(gray / np.maximum(means, 1.0), 0.65, 1.45)
    balanced = np.clip(arr * gains, 0, 255).astype(np.uint8)
    return Image.fromarray(balanced, mode="RGB")


def auto_contrast(img: Image.Image, cutoff: float = 1.0) -> Image.Image:
    """Stretch luminance range (1% tail clipping) to rescue dim or flat backlit photos."""
    return ImageOps.autocontrast(img.convert("RGB"), cutoff=cutoff)


def sharpen_light(img: Image.Image) -> Image.Image:
    """Mild unsharp mask to recover edge crispness from handheld camera softness."""
    return img.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.2, percent=90, threshold=3))


def apply_real_world_preprocess(
    img: Image.Image,
    *,
    tight_crop: bool = False,
    white_balance: bool = False,
    contrast: bool = False,
    sharpen: bool = False,
) -> tuple[Image.Image, list[str]]:
    """Apply selected real-world image cleanup steps in physical-first order."""
    out = img.convert("RGB")
    steps: list[str] = []
    if tight_crop:
        out = center_crop_ratio(out, ratio=0.80)
        steps.append("Cắt giữa 80%")
    if white_balance:
        out = gray_world_white_balance(out)
        steps.append("Cân bằng trắng")
    if contrast:
        out = auto_contrast(out, cutoff=1.0)
        steps.append("Cân bằng sáng")
    if sharpen:
        out = sharpen_light(out)
        steps.append("Làm nét nhẹ")
    return out, steps


def model_input_crop(img: Image.Image, img_size: int = 288) -> Image.Image:
    """Match evaluation transform in src/data.py: Resize(int(size/0.875)) + CenterCrop(size)."""
    out = img.convert("RGB")
    short_target = int(img_size / 0.875)
    w, h = out.size
    scale = short_target / min(w, h)
    nw, nh = max(img_size, round(w * scale)), max(img_size, round(h * scale))
    out = out.resize((nw, nh), Image.BICUBIC)
    left = (nw - img_size) // 2
    top = (nh - img_size) // 2
    return out.crop((left, top, left + img_size, top + img_size))


def image_diagnostics(img: Image.Image) -> dict:
    """Measure basic exposure, contrast, and color-cast indicators on an RGB image."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    brightness = float(luma.mean())
    contrast = float(luma.std())
    r_mean, _, b_mean = rgb.mean(axis=(0, 1))
    warmth = float(r_mean / max(b_mean, 1.0))
    w, h = img.size
    aspect = max(w, h) / max(1, min(w, h))

    hints: list[str] = []
    if brightness < 75:
        hints.append("ảnh hơi tối (nên thử Cân bằng sáng)")
    elif contrast < 35:
        hints.append("tương phản thấp (nên thử Cân bằng sáng)")
    if warmth > 1.35:
        hints.append("hơi ám vàng (nên thử Cân bằng trắng)")
    if aspect > 1.65:
        hints.append("khung hình rộng (nên thử Cắt giữa 80%)")

    return {
        "width": w,
        "height": h,
        "brightness": brightness,
        "contrast": contrast,
        "warmth": warmth,
        "hints": hints,
    }
