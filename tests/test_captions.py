import json
import sys

import httpx
import pytest

from autolora.captions.prompts import build_prompt, clean_caption
from autolora.captions.service import LocalWorker, openai_caption
from autolora.db import DEFAULT_PROJECT_CONFIG, deep_merge


def project(**caption):
    return {"id": "p", "name": "Roadster", "trigger": "ohwx_roadster", "class_word": "car",
            "config": deep_merge(DEFAULT_PROJECT_CONFIG, {"caption": caption})}


def test_prompt_focuses_on_the_product_and_includes_guidance():
    system, prompt = build_prompt(project(guidance="Mention the lens."), extra="Mention the open trunk.")
    assert "ohwx_roadster car" in prompt and "Mention the lens." in prompt
    assert all(trait in prompt for trait in ("make and model", "shape", "color", "markings"))
    assert "do not" in prompt.lower() and "product photos" in system and "Omit bystanders" in system
    assert "Mention the open trunk." in prompt and system


@pytest.mark.parametrize(("raw", "expected"), [
    ("Sure! Here is a caption: **The image shows a red car** parked at dusk.", "ohwx_roadster car parked at dusk."),
    ("ohwx_roadster car parked by the lake.", "ohwx_roadster car parked by the lake."),
    ("Parked in shadow.", "ohwx_roadster car, parked in shadow."),
    ("<think>analysis</think> Caption: A vehicle is parked.", "ohwx_roadster car is parked."),
])
def test_clean_caption_inserts_trigger_and_strips_model_formatting(raw, expected):
    assert clean_caption(raw, project()) == expected


def test_openai_backend_sends_one_crop_and_system():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A photo of a car."}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    text = openai_caption(client, {"openai_url": "http://127.0.0.1:1/v1", "openai_model": "qwen3-vl"},
                          "sys", "prompt", b"\xff\xd8a", 64, 0.2)
    assert text == "A photo of a car."
    content = seen["messages"][1]["content"]
    assert [c["type"] for c in content] == ["image_url", "text"]
    assert seen["messages"][0] == {"role": "system", "content": "sys"} and seen["model"] == "qwen3-vl"


def test_local_worker_protocol_with_fake_model(tmp_path, monkeypatch):
    """Spawns the real worker subprocess (fake mode: no torch, no GPU)."""
    monkeypatch.setenv("AUTOLORA_FAKE_CAPTION", "1")
    from PIL import Image

    images = []
    for i in range(3):
        path = tmp_path / f"{i}.jpg"
        Image.new("RGB", (64 + i, 64)).save(path)
        images.append({"id": f"img{i}", "image": str(path)})
    worker = LocalWorker(tmp_path / "logs")
    try:
        worker.ensure(sys.executable, str(tmp_path), "auto")
        assert worker.state == "ready"
        results = list(worker.caption(images, "sys", "prompt", max_tokens=32, temperature=0.2, batch_size=2,
                                      cancelled=lambda: False))
        assert [r[0] for r in results] == ["img0", "img1", "img2"]
        assert all(text and not error for _, text, error in results)
        # Model stays loaded between runs: no reload for the same model.
        pid = worker.proc.pid
        worker.ensure(sys.executable, str(tmp_path), "auto")
        assert worker.proc.pid == pid
    finally:
        worker.shutdown()
    assert worker.state == "stopped"


def test_local_worker_reports_missing_python(tmp_path):
    worker = LocalWorker(tmp_path)
    with pytest.raises(RuntimeError, match="ML Python"):
        worker.ensure(str(tmp_path / "nope"), str(tmp_path), "auto")
