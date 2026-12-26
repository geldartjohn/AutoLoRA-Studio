"""Shared fixtures. Everything runs on the CPU: no model weights, no GPU,
no network. The caption worker runs in its built-in fake mode."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setenv("AUTOLORA_DATA_DIR", str(path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    return path


@pytest.fixture()
def fake_caption_model(data_dir, monkeypatch):
    """A stub model folder plus the worker's fake mode (no torch)."""
    folder = data_dir / "models" / "caption" / "Qwen__Qwen3-VL-4B-Instruct"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"stub")
    monkeypatch.setenv("AUTOLORA_FAKE_CAPTION", "1")
    return folder


def synthetic_photo(path: Path, size=(1200, 1600), seed=0, color=None):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, (size[1] // 16, size[0] // 16, 3), dtype=np.uint8)
    image = Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC)
    if color:
        ImageDraw.Draw(image).rectangle([0, 0, size[0] // 3, size[1] // 3], fill=color)
    image.save(path, quality=92)
    return path


@pytest.fixture()
def photos(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    for i in range(4):
        synthetic_photo(folder / f"photo_{i}.jpg", seed=i, color=(40 * i, 90, 200 - 40 * i))
    return folder


class Context:
    """Minimal TaskContext stand-in for calling task functions directly."""

    def __init__(self):
        self.cancelled = False
        self.id = "test"
        self.updates = []

    def check(self):
        if self.cancelled:
            from autolora.tasks import TaskCancelled

            raise TaskCancelled()

    def update(self, **kwargs):
        self.updates.append(kwargs)


@pytest.fixture()
def ctx():
    return Context()


@pytest.fixture()
def studio(data_dir):
    from autolora.studio import Studio

    instance = Studio(data_dir)
    yield instance
    instance.close()


@pytest.fixture(autouse=True)
def offline_toolkit(monkeypatch):
    from autolora import toolkit

    def offline(*args, **kwargs):
        raise toolkit.ToolkitError("Toolkit is offline in tests.")

    monkeypatch.setattr(toolkit, "request", offline)


def pytest_configure(config):
    os.environ.setdefault("AUTOLORA_FAKE_DELAY", "0")
    sys.dont_write_bytecode = True
