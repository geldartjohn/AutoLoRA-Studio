"""Bucket geometry for crops in normalized upright image coordinates."""
from __future__ import annotations

import math
from functools import lru_cache

ASPECTS: dict[str, tuple[int, int]] = {
    "1:1": (1, 1), "4:5": (4, 5), "3:4": (3, 4), "2:3": (2, 3), "9:16": (9, 16),
    "5:4": (5, 4), "4:3": (4, 3), "3:2": (3, 2), "16:9": (16, 9),
}

RESOLUTIONS = (512, 768, 1024, 1280, 1536)


def aspect_value(key: str) -> float:
    w, h = ASPECTS[key]
    return w / h


@lru_cache(maxsize=len(ASPECTS) * len(RESOLUTIONS))
def target_dims(resolution: int, aspect_key: str) -> tuple[int, int]:
    """Bucket dimensions: about resolution² pixels, both sides multiples of 64
    (AI Toolkit's bucket step), choosing the pair closest to the aspect."""
    a = aspect_value(aspect_key)
    area = resolution * resolution
    best = None
    for w in range(256, 4096 + 1, 64):
        for h in {max(64, int(w / a) // 64 * 64), max(64, -(-int(w / a) // 64) * 64)}:
            ratio_error = abs(math.log((w / h) / a))
            area_error = abs(math.log(w * h / area))
            if w * h > area * 1.08 or w * h < area * 0.72:
                continue
            cost = ratio_error * 3 + area_error
            if best is None or cost < best[0]:
                best = (cost, w, h)
    return best[1], best[2]


def nearest_aspect(ratio: float) -> str:
    return min(ASPECTS, key=lambda k: abs(math.log(aspect_value(k) / ratio)))


def center_crop(width: int, height: int, resolution: int, aspect: str | None = None) -> dict:
    """Return an independent crop. Many photos share the same camera dimensions."""
    return _center_crop(width, height, resolution, aspect).copy()


@lru_cache(maxsize=512)
def _center_crop(width: int, height: int, resolution: int, aspect: str | None) -> dict:
    key = aspect or nearest_aspect(width / height)
    # The label is approximate. The actual bucket can differ by up to 5%,
    # enough to change a wheel's shape or a product's proportions.
    tw, th = target_dims(resolution, key)
    a = tw / th
    if width / height > a:
        h, w = float(height), height * a
    else:
        w, h = float(width), width / a
    left = (width - w) / 2
    top = (height - h) / 2
    return {"x": max(0.0, left / width), "y": max(0.0, top / height), "w": min(1.0, w / width),
            "h": min(1.0, h / height), "aspect": key, "tw": tw, "th": th, "upscale": round(th / h, 3)}


def automatic_crop(width: int, height: int, resolution: int, box=None) -> dict:
    """Preserve context, shifting the frame only if it cuts the padded subject.

    Detections are normalized [left, top, right, bottom] in the upright image.
    For very wide/tall photos the subject can exceed the largest bucket. Center
    the unavoidable cut on the object and flag the frame for manual review.
    """
    crop = center_crop(width, height, resolution)
    if not box:
        return crop
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return crop
    if right - left > crop["w"] or bottom - top > crop["h"]:
        # The nearest aspect label can trim the edges of a wide product.
        # Prefer an adjacent bucket if it preserves more of the detection.
        def coverage(candidate):
            visible = min(right - left, candidate["w"]) * min(bottom - top, candidate["h"])
            return visible, candidate["w"] * candidate["h"]

        crop = max((center_crop(width, height, resolution, key) for key in ASPECTS), key=coverage)
    crop["subject"] = True
    for axis, size, start, end in (("x", "w", left, right), ("y", "h", top, bottom)):
        span = crop[size]
        if end - start > span + 1e-9:
            crop["subject_clipped"] = True
            crop[axis] = (start + end - span) / 2
        else:
            crop[axis] = max(0.0, min(1 - span, start, max(crop[axis], end - span)))
    return crop


def normalize_crop(crop: dict, width: int, height: int, resolution: int) -> dict:
    """Validate a user crop, enforce its aspect without stretching, clamp it."""
    values = []
    for name in ("x", "y", "w", "h"):
        try:
            value = float(crop[name])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("A crop needs numeric x, y, w and h values.") from None
        if not math.isfinite(value * max(width, height) * 2):
            raise ValueError("Crop values must be finite, normalized coordinates.")
        values.append(value)
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise ValueError("Crop width and height must be positive.")
    pw, ph = max(w * width, 8.0), max(h * height, 8.0)
    key = crop.get("aspect") or nearest_aspect(pw / ph)
    if not isinstance(key, str) or key not in ASPECTS:
        raise ValueError(f"Unknown aspect ratio {key}.")
    tw, th = target_dims(resolution, key)
    a = tw / th
    cx, cy = (x + w / 2) * width, (y + h / 2) * height
    # Fit the locked aspect inside the requested crop.
    if pw / ph > a:
        pw = ph * a
    else:
        ph = pw / a
    scale = min(1.0, width / pw, height / ph)
    pw, ph = pw * scale, ph * scale
    left = min(max(cx - pw / 2, 0.0), width - pw)
    top = min(max(cy - ph / 2, 0.0), height - ph)
    return {"x": max(0.0, left / width), "y": max(0.0, top / height), "w": min(1.0, pw / width),
            "h": min(1.0, ph / height), "aspect": key, "tw": tw, "th": th, "upscale": round(th / ph, 3)}


def retarget(crop: dict, height: int, resolution: int, *, width: int | None = None) -> dict:
    """Keep a manual crop's center and area across resolution changes."""
    tw, th = target_dims(resolution, crop["aspect"])
    if width is None:
        # A normalized crop using the old bucket's actual aspect determines
        # the original image width even when the caller only knows its height.
        width = round(crop["tw"] * crop["h"] * height / (crop["th"] * crop["w"]))
    area = crop["w"] * width * crop["h"] * height
    w = math.sqrt(area * tw / th) / width
    h = math.sqrt(area * th / tw) / height
    return normalize_crop({"x": crop["x"] + (crop["w"] - w) / 2, "y": crop["y"] + (crop["h"] - h) / 2,
                           "w": w, "h": h, "aspect": crop["aspect"]}, width, height, resolution)


def crop_warnings(image: dict, crop: dict) -> list[dict]:
    """Checks shown next to the frame editor."""
    warnings = []
    if crop.get("subject_clipped"):
        warnings.append({"level": "warn", "code": "subject_clipped",
                         "text": "Check the edges. The detected object and its margin exceed this frame."})
    upscale = crop["upscale"]
    if upscale > 1.5:
        warnings.append({"level": "bad", "code": "upscale", "text": f"Upscaled ×{upscale:.1f} — source is too small for this frame."})
    elif upscale > 1.05:
        warnings.append({"level": "warn", "code": "upscale", "text": f"Upscaled ×{upscale:.2f}."})
    flags = (image.get("quality") or {}).get("flags", [])
    labels = {"blurry": "Image looks soft or blurry.", "dark": "Image is very dark.",
              "overexposed": "Large overexposed areas.", "low_contrast": "Very low contrast."}
    for flag in flags:
        if flag in labels:
            warnings.append({"level": "info", "code": flag, "text": labels[flag]})
    return warnings
