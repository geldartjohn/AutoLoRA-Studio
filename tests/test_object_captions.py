"""Regression coverage for product captions, streaming and user edits during captioning."""
import sys
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
from conftest import synthetic_photo

from autolora import subjects
from autolora.captions import service, worker
from autolora.captions.prompts import clean_caption
from autolora.tasks import TaskCancelled


@pytest.mark.parametrize(("raw", "expected"), [
    ("A car passes behind a red backpack.", "A car passes behind ohwx_pack backpack."),
    ("The open backpack rests by a car.", "The open ohwx_pack backpack rests by a car."),
    (r"**OHWX\_PACK** by a van.", "ohwx_pack backpack by a van."),
    ("A side view of OHWX_PACK BACKPACK.", "A side view of ohwx_pack backpack."),
    ("Beside a truck at dusk.", "ohwx_pack backpack, beside a truck at dusk."),
])
def test_keep_other_objects_and_exact_subject(raw, expected):
    assert clean_caption(raw, {"class_word": "backpack", "trigger": "ohwx_pack"}) == expected


@pytest.mark.parametrize("raw", ["", "<think>never finished", "<think>internal</think> **Caption:**"])
def test_reasoning_only_is_not_a_caption(raw):
    with pytest.raises(ValueError, match="no caption"):
        clean_caption(raw, {"class_word": "travel mug", "trigger": "ohwx_mug"})


@pytest.fixture()
def dataset(studio, tmp_path):
    pid = studio.db.create_project("Trail pack", "ohwx_pack", "backpack")["id"]
    pics = [synthetic_photo(tmp_path / f"{n}.jpg", size=(320, 240), seed=n) for n in range(4)]
    studio.import_files(pid, [(p, p.name) for p in pics])
    studio.finalize_import(pid)
    studio.db.save_settings({"caption_backend": "openai", "openai_concurrency": 1})
    return pid, [i["id"] for i in studio.db.images(pid)]


def test_missing_caption_run_skips_new_edits_and_excluded_photos(studio, dataset, ctx, monkeypatch):
    pid, ids = dataset
    edited, excluded, changed, auto = ids
    studio.update_image(pid, edited, {"caption": "Edited while queued"})
    studio.update_image(pid, excluded, {"included": False})
    studio.db.update_project(pid, config={"identity": {"reference_images": [excluded]}})

    def caption(client, settings, system, prompt, crop, max_tokens, temperature):
        assert crop.startswith(b"\xff\xd8")
        studio.update_image(pid, changed, {"caption": "Edited during inference", "reviewed": True})
        return "A backpack on a bench."

    monkeypatch.setattr(service, "openai_caption", caption)
    result = studio.captions.run(ctx, pid, ids, missing_only=True)
    assert (result["captioned"], result["failed"], result["skipped"]) == (1, 0, 3)
    assert ctx.updates[-1]["progress"] == 4
    assert studio.db.image(pid, edited)["caption"] == "Edited while queued"
    assert studio.db.image(pid, changed)["caption"] == "Edited during inference"
    assert studio.db.image(pid, changed)["reviewed"]
    assert studio.db.image(pid, auto)["caption"] == "ohwx_pack backpack on a bench."


def test_cancelled_caption_does_not_save_late_results(studio, dataset, ctx, monkeypatch):
    pid, ids = dataset

    def caption(*args):
        ctx.cancelled = True
        return "A backpack outdoors."

    monkeypatch.setattr(service, "openai_caption", caption)
    with pytest.raises(TaskCancelled):
        studio.captions.run(ctx, pid, ids)
    assert not any(i["caption"] for i in studio.db.images(pid))


def test_queued_crops_are_rechecked_before_upload(studio, dataset, ctx, monkeypatch):
    pid, ids = dataset
    sent = []

    def caption(client, settings, system, prompt, crop, max_tokens, temperature):
        if not sent:
            studio.update_image(pid, ids[1], {"included": False})
            studio.update_image(pid, ids[2], {"crop": {"x": .1, "y": .1, "w": .4, "h": .4, "aspect": "1:1"}})
        sent.append(crop)
        return "A backpack on a bench."

    monkeypatch.setattr(service, "openai_caption", caption)
    result = studio.captions.run(ctx, pid, ids)
    assert len(sent) == result["captioned"] == 2
    assert result["skipped"] == 2 and not result["failed"]
    assert all(not studio.db.image(pid, iid)["caption"] for iid in ids[1:3])


def test_local_prefetch_overlaps_inference_and_isolates_a_broken_crop(
        studio, dataset, ctx, monkeypatch, fake_caption_model):
    pid, ids = dataset
    studio.db.save_settings({"caption_backend": "local", "caption_python": sys.executable, "caption_batch_size": 1})
    (studio.project_dir(pid) / "previews" / f"{ids[1]}.jpg").unlink()
    render, send = service.render_preview_crop, studio.captions.worker._send
    second_started = threading.Event()
    prepared = []

    def observe(path, crop, size):
        prepared.append(path.stem)
        if path.stem == ids[1]:
            second_started.set()
        return render(path, crop, size)

    def record(message):
        if message["op"] == "caption" and message["items"][0]["id"] == ids[0]:
            # While the first item is in flight, at most one more can be prepared.
            assert second_started.wait(5) and prepared == ids[:2]
        send(message)

    monkeypatch.setattr(service, "render_preview_crop", observe)
    monkeypatch.setattr(studio.captions.worker, "_send", record)
    result = studio.captions.run(ctx, pid, ids)
    assert result["captioned"] == 3 and result["failed"] == 1
    assert not studio.db.image(pid, ids[1])["caption"]
    assert not list(studio.data_dir.glob("caption-*"))


def test_local_caption_crops_are_bounded_by_batch_size(studio, dataset, ctx, monkeypatch, fake_caption_model):
    pid, ids = dataset
    studio.db.save_settings({"caption_backend": "local", "caption_python": sys.executable, "caption_batch_size": 2})
    studio.db.update_project(pid, config={"identity": {"reference_images": [ids[1]]}})
    send = studio.captions.worker._send
    counts = []

    def record(message):
        if message["op"] == "caption":
            assert all(set(item) == {"id", "image"} for item in message["items"])
            folder = Path(message["items"][0]["image"]).parent
            counts.append(len(list(folder.glob("*.jpg"))))
        send(message)

    monkeypatch.setattr(studio.captions.worker, "_send", record)
    result = studio.captions.run(ctx, pid, ids)
    assert result["captioned"] == 4 and counts == [2, 2]


def test_worker_halves_oom_batch_and_reports_new_size(monkeypatch):
    captioner = worker.Captioner()
    sizes, events = [], []

    def generate(batch, *args):
        sizes.append(len(batch))
        if len(batch) > 2:
            raise RuntimeError("out of memory")
        return ["success"] * len(batch)

    monkeypatch.setattr(captioner, "caption_batch", generate)
    monkeypatch.setattr(worker, "emit", lambda **kwargs: events.append(kwargs))
    captioner.caption({"items": [{"id": i} for i in range(4)], "batch_size": 4, "prompt": "Describe"})
    assert sizes == [4, 2, 2]
    assert [e["id"] for e in events[:-1]] == list(range(4))
    assert events[-1]["batch_size"] == 2


def test_vision_server_error_is_useful_without_saving_echoed_secrets():
    transport = httpx.MockTransport(lambda _: httpx.Response(401, text="Bearer private-key"))
    with httpx.Client(transport=transport) as client, pytest.raises(RuntimeError, match="API key") as error:
        service.openai_caption(client, {"openai_url": "http://localhost"}, "", "", b"crop", 100, 0)
    assert "private-key" not in str(error.value)


def test_clustering_merges_across_blocks_and_relabels_by_size(monkeypatch):
    monkeypatch.setattr(subjects, "_BLOCK", 2)
    degrees = np.deg2rad([0, 180, 60, 20, 30, 180, 260])
    vectors = np.column_stack([np.cos(degrees), np.sin(degrees)])
    assert subjects.cluster_embeddings(vectors, 0.55).tolist() == [0, 1, 0, 0, 0, 1, 2]
    assert subjects.cluster_embeddings(np.eye(10), 0.55).tolist() == list(range(10))


def test_server_only_receives_selected_crop(studio, dataset, ctx, monkeypatch):
    import io

    from PIL import Image

    pid, ids = dataset
    studio.db.update_project(pid, config={"identity": {"reference_images": [ids[1]]}})
    studio.update_image(pid, ids[0], {"crop": {"x": .1, "y": .1, "w": .4, "h": .4, "aspect": "1:1"}})
    calls = []

    def caption(client, settings, system, prompt, crop, max_tokens, temperature):
        with Image.open(io.BytesIO(crop)) as image:
            calls.append(image.size)
        return "A backpack on the bench."

    monkeypatch.setattr(service, "openai_caption", caption)
    assert studio.captions.run(ctx, pid, [ids[0]])["captioned"] == 1
    assert len(calls) == 1
    width, height = calls[0]
    assert width == height and width < 120
    with studio.db.tx() as conn:
        studio.db.update_image(ids[0], conn, crop=None)
    with pytest.raises(RuntimeError, match="training crop"):
        studio.captions.run(ctx, pid, [ids[0]])
    assert len(calls) == 1
