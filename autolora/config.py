"""Paths and application-wide settings with sensible local defaults."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

APP_ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    # A wheel can live under a read-only site-packages or be replaced on upgrade.
    default = APP_ROOT / "data" if (APP_ROOT / "run.sh").is_file() else Path.home() / ".autolora"
    path = Path(os.environ.get("AUTOLORA_DATA_DIR") or default).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def static_dir() -> Path:
    candidates = [APP_ROOT / "static", Path(sys.prefix) / "share" / "autolora" / "static"]
    return next((c for c in candidates if (c / "index.html").is_file()), candidates[0])


def ml_python_default() -> str:
    for candidate in (APP_ROOT / ".venv-ml" / "bin" / "python", APP_ROOT / ".venv-ml" / "Scripts" / "python.exe"):
        if candidate.is_file():
            return str(candidate)
    return ""


def toolkit_root_default() -> str:
    candidate = APP_ROOT / "runtimes" / "ai-toolkit"
    return str(candidate) if (candidate / "run.py").is_file() else ""


# Global settings. Project-specific choices live in each project's config.
DEFAULT_SETTINGS: dict = {
    # Captioning
    "caption_backend": "local",              # local | openai
    "caption_model": "Qwen/Qwen3-VL-4B-Instruct",
    "caption_model_path": "",                # explicit folder overrides discovery
    "caption_quantization": "auto",          # auto | none | 8bit | 4bit
    "caption_python": "",                    # blank = discover .venv-ml
    "caption_image_size": 768,               # long side sent to the captioner
    "caption_batch_size": 1,
    "caption_idle_unload": 180,              # seconds before the worker frees VRAM
    "caption_max_tokens": 320,
    "caption_temperature": 0.3,
    "openai_url": "http://127.0.0.1:11434/v1",
    "openai_model": "",
    "openai_api_key": "",
    "openai_concurrency": 2,
    # Cosine similarity for grouping DINOv2 embeddings.
    "subject_cluster_threshold": 0.55,
    # AI Toolkit
    "toolkit_url": "http://127.0.0.1:8675",
    "toolkit_root": "",
    "toolkit_gpu_ids": "0",
    # Export
    "export_format": "png",                  # png | jpg | webp
}

SECRET_SETTINGS = {"openai_api_key"}


def merged_settings(saved: dict) -> dict:
    settings = dict(DEFAULT_SETTINGS)
    settings.update({k: v for k, v in saved.items() if k in DEFAULT_SETTINGS})
    if not settings["caption_python"]:
        settings["caption_python"] = ml_python_default()
    if not settings["toolkit_root"]:
        settings["toolkit_root"] = toolkit_root_default()
    return settings


def coerce_setting(key: str, value):
    """Validate a user supplied setting against the default's type."""
    if key not in DEFAULT_SETTINGS:
        raise ValueError(f"Unknown setting: {key}")
    default = DEFAULT_SETTINGS[key]
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)) or not float(value).is_integer():
            raise ValueError(f"{key} must be an integer.")
        number = int(float(value))
        limits = {"caption_image_size": (256, 2048), "caption_batch_size": (1, 16),
                  "caption_idle_unload": (0, 86400), "caption_max_tokens": (16, 4096),
                  "openai_concurrency": (1, 16)}
        low, high = limits.get(key, (-(2**31), 2**31))
        if not low <= number <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        return number
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{key} must be a number.")
        number = float(value)
        low, high = (0.1, 0.95) if key == "subject_cluster_threshold" else (0, 2)
        if not low <= number <= high:
            raise ValueError(f"{key} must be between {low} and {high}.")
        return number
    choices = {"caption_backend": {"local", "openai"},
               "caption_quantization": {"auto", "none", "8bit", "4bit"},
               "export_format": {"png", "jpg", "webp"}}
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text.")
    value = value.strip()
    if key in ("openai_url", "toolkit_url"):
        try:
            parts = urlsplit(value)
            if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                    or parts.port == 0 or parts.query or parts.fragment or "\\" in value
                    or any(c.isspace() for c in value)):
                raise ValueError()
        except ValueError:
            raise ValueError("Use a full HTTP or HTTPS server URL without credentials, queries or fragments.") from None
        value = value.rstrip("/")
    if key == "toolkit_gpu_ids" and not re.fullmatch(r"[0-9]+(,[0-9]+)*", value):
        raise ValueError("Enter GPU numbers separated by commas, such as 0 or 0,1.")
    if key in choices and value not in choices[key]:
        raise ValueError(f"{key} must be one of {', '.join(sorted(choices[key]))}.")
    return value
