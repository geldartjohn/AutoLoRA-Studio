"""Fast image ingestion, quality metrics and crop rendering.

Performance notes:
* JPEGs are decoded with libjpeg DCT scaling (``Image.draft``) straight to
  preview size, which is several times faster than a full decode.
* Originals are stored byte-for-byte; orientation is applied on read, so
  import never re-encodes a full resolution image.
* Crops are rendered from the smallest DCT scale that still covers the target
  resolution, again avoiding full decodes where possible.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import shutil
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps

try:  # optional HEIC/HEIF support for phone photos
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional dependency
    pass

Image.MAX_IMAGE_PIXELS = 120_000_000
PREVIEW_SIZE = 1280
THUMB_SIZE = 384
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif",
                        ".avif", ".heic", ".heif"}
_ROTATED = {5, 6, 7, 8}


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith(".")


def file_sha256(path: Path | BinaryIO) -> str:
    """Hash a file with a reusable buffer. Rewind caller-owned uploads for ingestion."""
    if isinstance(path, (str, os.PathLike)):
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    path.seek(0)
    try:
        return hashlib.file_digest(path, "sha256").hexdigest()
    finally:
        path.seek(0)


def _to_rgb(image: Image.Image) -> Image.Image:
    # Transparent product cutouts also arrive as RGB PNGs with a color key.
    if image.has_transparency_data:
        # Pillow can use the RGBA image itself as the mask. On a 12 MP
        # cutout this avoids a 48 MB pixel copy and a 12 MB alpha plane.
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba)
        return canvas
    return image if image.mode == "RGB" else image.convert("RGB")


def _orientation(image: Image.Image) -> int:
    try:
        return int(image.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def open_scaled(path: Path, min_long_side: int | None = None, *,
                crop: dict | None = None) -> tuple[Image.Image, tuple[int, int]]:
    """Open an image upright and RGB. When ``min_long_side`` is given, JPEGs are
    DCT-downscaled to cover it. Alternatively use the crop's output dimensions.
    Returns the image and the full-resolution upright size."""
    with Image.open(path) as source:
        raw_w, raw_h = source.size
        if raw_w * raw_h > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds 120 megapixels. Resize it before importing.")
        orientation = _orientation(source)
        full = (raw_h, raw_w) if orientation in _ROTATED else (raw_w, raw_h)
        if source.format == "JPEG" and (min_long_side or crop):
            if crop:
                density = min(crop["w"] * full[0] / crop["tw"], crop["h"] * full[1] / crop["th"])
            else:
                density = max(full) / min_long_side
            for factor in (8, 4, 2):
                if density >= factor:
                    source.draft("RGB", (max(1, raw_w // factor), max(1, raw_h // factor)))
                    break
        # Loading frame zero directly avoids enumerating animated files or
        # copying a full RGB buffer just to detach it from the file handle.
        source.load()
        if orientation != 1:
            ImageOps.exif_transpose(source, in_place=True)
        image_format = source.format
        image = _to_rgb(source)
    # Pillow may copy comments, EXIF and other source metadata into derivatives.
    image.info.clear()
    image.info["source_format"] = image_format
    return image, full


def dhash(image: Image.Image) -> str:
    """Perceptual signature: horizontal + vertical difference hashes (64 bits
    each) plus the mean colour, as 38 hex chars. Two directions and colour
    keep flat or gradient-like images from colliding."""
    gray = np.asarray(image.convert("L").resize((9, 9), Image.Resampling.BILINEAR))
    horizontal = gray[:8, 1:] > gray[:8, :-1]
    vertical = gray[1:, :8] > gray[:-1, :8]
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    mean = np.asarray(rgb.resize((8, 8), Image.Resampling.BILINEAR)).reshape(-1, 3).mean(axis=0)

    bits = np.packbits((horizontal, vertical))
    return bits.tobytes().hex() + mean.astype(np.uint8).tobytes().hex()


def parse_signature(value: str | None) -> tuple[int, int, tuple[int, int, int] | None]:
    value = value or ""
    if len(value) >= 38:
        return int(value[:16], 16), int(value[16:32], 16), tuple(int(value[32 + 2 * i:34 + 2 * i], 16) for i in range(3))
    legacy = int(value[:16] or "0", 16)
    return legacy, legacy, None


def laplacian_variance(gray: np.ndarray) -> float:
    # Reflect the border, so the four-neighbor Laplacian works even on tiny photos.
    g = np.pad(gray, 1, mode="reflect")
    # Keep the padded photo at native bit depth and reuse one signed work array.
    lap = g[1:-1, 1:-1].astype(np.float32)
    lap *= -4
    lap += g[:-2, 1:-1]
    lap += g[2:, 1:-1]
    lap += g[1:-1, :-2]
    lap += g[1:-1, 2:]
    lap -= lap.mean()
    np.square(lap, out=lap)
    return float(lap.mean())


def sharpness_score(variance: float) -> int:
    """Map Laplacian variance (at ~512px) to 0..100. ~35 or less looks soft."""
    return int(max(0, min(100, (math.log10(variance + 1) - 1.0) / 2.0 * 100)))


def quality_metrics(preview: Image.Image, full_size: tuple[int, int]) -> dict:
    gray_image = preview.convert("L")
    gray_image.thumbnail((512, 512), Image.Resampling.BILINEAR)
    variance = laplacian_variance(np.asarray(gray_image))
    # Use one 256-bin histogram instead of several full-frame reductions.
    histogram = np.asarray(gray_image.histogram())
    levels = np.arange(256, dtype=np.float64)
    count = gray_image.width * gray_image.height
    intensity = float(histogram @ levels) / count
    mean = intensity / 255
    std = math.sqrt(float(histogram @ (levels - intensity) ** 2) / count) / 255
    dark = float(histogram[:10].sum()) / count
    bright = float(histogram[246:].sum()) / count
    sharp = sharpness_score(variance)
    flags = []
    if sharp < 35:
        flags.append("blurry")
    if mean < 0.16 or dark > 0.35:
        flags.append("dark")
    if bright > 0.25:
        flags.append("overexposed")
    if std < 0.09:
        flags.append("low_contrast")
    return {"sharpness": sharp, "brightness": round(mean, 3), "contrast": round(std, 3),
            "clipped_dark": round(dark, 3), "clipped_bright": round(bright, 3),
            "megapixels": round(full_size[0] * full_size[1] / 1e6, 2), "flags": flags}


def save_jpeg(image: Image.Image, path: Path, quality=86) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        image.save(temporary, "JPEG", quality=quality, optimize=False, progressive=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ingest(source: Path | BinaryIO, project_dir: Path, image_id: str, *, move=False, sha256=None) -> dict:
    """Store an original and compute previews and metrics. Only path inputs are movable."""
    sha256 = sha256 or file_sha256(source)
    if isinstance(source, (str, os.PathLike)):
        return _ingest_path(Path(source), project_dir, image_id, move, sha256)

    # Copy once, directly to staging, and give Pillow its own file handle.
    # Some decoders retain and later close streams for multi-frame images.
    staged = project_dir / "originals" / f"{image_id}.upload"
    staged.parent.mkdir(parents=True, exist_ok=True)
    source.seek(0)
    upload = staged.open("xb")
    try:
        with upload:
            shutil.copyfileobj(source, upload, length=256 * 1024)
        return _ingest_path(staged, project_dir, image_id, True, sha256)
    finally:
        source.seek(0)
        staged.unlink(missing_ok=True)


def _ingest_path(source: Path, project_dir: Path, image_id: str, move: bool, sha256: str) -> dict:
    preview, full = open_scaled(source, PREVIEW_SIZE)
    try:
        image_format = preview.info.get("source_format") or source.suffix.lstrip(".").upper()
        extension = {"JPEG": ".jpg", "MPO": ".jpg"}.get(image_format, f".{image_format.lower()}")
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {image_format}. Try a JPEG or PNG copy.")
        if is_supported(source):
            extension = source.suffix.lower()
        preview.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.LANCZOS, reducing_gap=2.0)
        save_jpeg(preview, project_dir / "previews" / f"{image_id}.jpg", quality=88)
        quality = quality_metrics(preview, full)
        # Reuse the preview buffer once its metrics have been measured.
        preview.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS, reducing_gap=2.0)
        save_jpeg(preview, project_dir / "thumbs" / f"{image_id}.jpg", quality=82)
        signature = dhash(preview)
    finally:
        preview.close()
    original = project_dir / "originals" / f"{image_id}{extension}"
    original.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(source), original)
    else:
        shutil.copyfile(source, original)
    size = original.stat().st_size
    return {"sha256": sha256, "file": f"originals/{original.name}", "width": full[0], "height": full[1],
            "bytes": size, "format": image_format, "dhash": signature, "quality": quality}


def _box(crop: dict, width: int, height: int) -> tuple[float, float, float, float]:
    """Pixel box for a normalized crop, clamped against float rounding."""
    left = min(max(crop["x"] * width, 0.0), width - 1.0)
    top = min(max(crop["y"] * height, 0.0), height - 1.0)
    right = min(max((crop["x"] + crop["w"]) * width, left + 1.0), float(width))
    bottom = min(max((crop["y"] + crop["h"]) * height, top + 1.0), float(height))
    return left, top, right, bottom


def render_crop(path: Path, crop: dict, width: int, height: int) -> Image.Image:
    """Render a normalized crop at exactly width x height from the original."""
    image, _ = open_scaled(path, crop={**crop, "tw": width, "th": height})
    try:
        box = _box(crop, image.width, image.height)
        return image.resize((width, height), Image.Resampling.LANCZOS, box=box, reducing_gap=3.0)
    finally:
        image.close()


def render_preview_crop(preview_path: Path, crop: dict, long_side: int) -> Image.Image:
    """Cheap crop from the stored preview, used for captioning."""
    with Image.open(preview_path) as preview:
        preview.load()
        box = _box(crop, preview.width, preview.height)
        aspect = crop["tw"] / crop["th"]
        if aspect >= 1:
            size = (long_side, max(1, round(long_side / aspect)))
        else:
            size = (max(1, round(long_side * aspect)), long_side)
        # Never upscale past the preview's real detail.
        scale = min(1.0, (box[2] - box[0]) / size[0], (box[3] - box[1]) / size[1])
        if scale < 1.0:
            size = (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))
        rgb = _to_rgb(preview)
        return rgb.resize(size, Image.Resampling.LANCZOS, box=box)


def encode_jpeg(image: Image.Image, quality=92) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def write_export(image: Image.Image, target: Path | BinaryIO, fmt: str) -> None:
    """Use the same encoder settings for training files and their in-app preview."""
    if fmt == "png":
        image.save(target, "PNG", compress_level=1)
    elif fmt == "jpg":
        image.save(target, "JPEG", quality=95, subsampling=0)
    elif fmt == "webp":
        image.save(target, "WEBP", lossless=True, method=2)
    else:
        raise ValueError("Export format must be png, jpg or webp.")


def save_export(image: Image.Image, path: Path, fmt: str) -> Path:
    path = path.with_suffix({"png": ".png", "jpg": ".jpg", "webp": ".webp"}[fmt])
    write_export(image, path, fmt)
    return path
