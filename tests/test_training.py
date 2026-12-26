"""Training defaults, export reuse and both generations of Toolkit telemetry."""
import json
import zipfile
from pathlib import Path

import pytest
from test_api import FakeToolkit

from autolora import recipe, toolkit
from autolora.config import static_dir
from autolora.tasks import TaskCancelled


@pytest.fixture
def example(studio):
    return studio.example_project(static_dir() / "example")["id"]


def test_preflight_links_only_included_photos_with_actual_issues(studio):
    project = studio.db.create_project("Cup", "zx_cup", "cup")
    base = {"caption": "A photo of zx_cup cup", "crop": {"upscale": 1}, "reviewed": True, "included": True}
    first = dict(base, id="a", duplicate_of="b")
    images = [
        first, dict(base, id="b", included=False, caption=""), dict(base, id="c"),
        dict(base, id="d", crop={"subject_clipped": True}), dict(base, id="e", caption="zx_cup in a cupboard"),
        dict(base, id="f", caption="zX_cup cup"), dict(base, id="g", caption="  "),
    ]
    checks = {c["code"]: c for c in recipe.preflight(project, images)}
    assert checks["captions"]["image_ids"] == ["g"]
    assert checks["class_word"]["image_ids"] == ["e"]
    assert checks["trigger"]["image_ids"] == ["f"]
    assert checks["variety"]["image_ids"] == ["a", "c", "d"]
    assert checks["subject_clipped"]["image_ids"] == ["d"]
    assert "duplicates" not in checks
    images[1].update(included=True, caption="Another zx_cup cup")
    duplicates = next(c for c in recipe.preflight(project, images) if c["code"] == "duplicates")
    assert duplicates["image_ids"] == ["a", "b"]


def test_automatic_parameters_account_for_batch_and_short_manual_runs(studio):
    project = studio.db.create_project("Duffle", "zx_pack", "duffle bag")
    images = [{"included": True, "caption": "old_trigger duffle bag", "crop": {"tw": 1216, "th": 832}}] * 24
    original = recipe.resolve(project, images, 16000)
    project["config"]["recipe"]["batch_size"] = 4
    batched = recipe.resolve(project, images, 16000)
    assert batched["steps"] * 4 == original["steps"]
    assert "old_trigger" not in " ".join(batched["sample_prompts"])
    process = recipe.build_job_config(project, batched, "./data", "./out")["config"]["process"][0]
    assert process["sample"]["width"] == 1216 and process["sample"]["height"] == 832
    assert process["train"]["cache_text_embeddings"] is True
    project["config"]["recipe"].update(steps=100, save_every=80, low_vram=False)
    manual = recipe.resolve(project, images, 16000)
    assert manual["steps"] == 100 and manual["save_every"] == 80 and manual["sample_every"] == 50
    process = recipe.build_job_config(project, manual, "./data", "./out")["config"]["process"][0]
    assert process["train"]["cache_text_embeddings"] is False


@pytest.mark.parametrize("options", [{"batch_size": True}, {"multires": 1}, {"rank": 8.0}, {"low_vram": 0}])
def test_recipe_distinguishes_booleans_from_numbers(options):
    with pytest.raises(ValueError):
        recipe.validate_options(options)


def test_reexport_reuses_only_identical_verified_crops(studio, example, ctx, monkeypatch):
    first = Path(recipe.export_dataset(studio, ctx, example)["directory"])
    images = studio.db.images(example)
    original = recipe.render_crop
    renders = []

    def track(path, *args):
        renders.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(recipe, "render_crop", track)
    studio.update_image(example, images[0]["id"], {"caption": "ohwx_fastback car at dawn"})
    changed = recipe.export_dataset(studio, ctx, example)
    assert changed["reused"] == len(images) and not renders
    second = Path(changed["directory"])
    name = "ohwx_fastback_001"
    assert (second / "dataset" / f"{name}.txt").read_text().strip().endswith("at dawn")
    assert not (first / "dataset" / f"{name}.txt").read_text().strip().endswith("at dawn")
    # A modified output cannot poison either the previous snapshot or a later export.
    (second / "dataset" / f"{name}.png").write_bytes(b"damaged")
    restored = recipe.export_dataset(studio, ctx, example)
    assert restored["reused"] == len(images) - 1 and renders == [Path(images[0]["file"]).name]
    third = Path(restored["directory"])
    assert (first / "dataset" / f"{name}.png").read_bytes() == (third / "dataset" / f"{name}.png").read_bytes()
    with zipfile.ZipFile(recipe.zip_export(third)) as archive:
        rows = json.loads(archive.read(third.name + "/manifest.json"))["images"]
        assert all("render_key" not in row and "source" not in row for row in rows)
    studio.set_resolution(example, 512)
    assert recipe.export_dataset(studio, ctx, example)["reused"] == 0


def test_cancelled_export_leaves_no_partial_version(studio, example, ctx, monkeypatch):
    def cancel_on_render(**kwargs):
        if kwargs.get("progress"):
            ctx.cancelled = True

    monkeypatch.setattr(ctx, "update", cancel_on_render)
    with pytest.raises(TaskCancelled):
        recipe.export_dataset(studio, ctx, example)
    assert not studio.db.exports(example)
    assert not list((studio.project_dir(example) / "exports").iterdir())


def test_toolkit_only_receives_manifest_pairs(studio, example, ctx, monkeypatch, tmp_path):
    fake = FakeToolkit(tmp_path / "toolkit")
    monkeypatch.setattr(toolkit, "request", fake)
    result = recipe.export_dataset(studio, ctx, example)
    source = Path(result["directory"]) / "dataset"
    (source / "unrelated.png").write_bytes(b"private")
    (source / "notes.txt").write_text("private")
    job = toolkit.handoff(studio, ctx, example, result["export_id"])
    assert job["images"] == result["count"]
    assert len(list(Path(job["dataset"]).iterdir())) == 2 * result["count"]
    (source / "ohwx_fastback_001.txt").unlink()
    with pytest.raises(toolkit.ToolkitError, match="incomplete"):
        toolkit.handoff(studio, ctx, example, result["export_id"], start_training=True)
    assert len(fake.jobs) == 1 and not fake.queues


def test_toolkit_series_uses_bounded_history_and_ignores_missing_values(tmp_path, monkeypatch):
    record = {"job_id": "j", "training_folder": str(tmp_path), "job_name": "test"}
    samples = tmp_path / "test" / "samples"
    samples.mkdir(parents=True)
    (samples / "test.jpg").write_bytes(b"preview")
    (samples / "other.png").symlink_to(tmp_path / "missing.png")
    for i in range(30):
        (samples / f"note{i}.txt").touch()

    def request(url, path, **kwargs):
        if path.startswith("/api/jobs?id="):
            return {"id": "j", "step": 1200, "job_config": {"config": {"process": [{"train": {"steps": 2000}}]}}}
        assert "since_step=800" in path
        return {"series": {"loss/loss": {"steps": [1197, 1198, 1199, 1200], "values": [0.1, None, 0.2, 0]},
                           "val/loss": {"steps": [1], "values": [0.5]}}}

    monkeypatch.setattr(toolkit, "request", request)
    state = toolkit.job_state({"toolkit_url": "http://127.0.0.1:8675"}, record)
    assert state["loss"] == [[1197, 0.1], [1199, 0.2], [1200, 0]]
    assert state["samples"] == ["test.jpg"] and state["total"] == 2000


def test_export_fingerprint_uses_actual_gpu_mode_not_unused_defaults(studio):
    project = studio.db.create_project("Swatch", "xcolor", "fabric")

    def fingerprint(memory):
        params = recipe.resolve(project, [], memory)
        return recipe.fingerprint(project, [], "jpg", params)

    assert fingerprint(16000) != fingerprint(32000)
    project["config"]["recipe"]["low_vram"] = True
    assert fingerprint(16000) == fingerprint(32000)


def test_start_uses_gpu_selection_edited_in_toolkit(monkeypatch):
    calls = []

    def request(url, path, **kwargs):
        calls.append(path)
        return {"gpu_ids": "2"}

    monkeypatch.setattr(toolkit, "request", request)
    toolkit.job_action({"toolkit_url": "http://127.0.0.1:8675"}, {"job_id": "j", "gpu_ids": "1"}, "start")
    assert calls == ["/api/jobs/j/start", "/api/queue/2/start"]


def test_stale_pid_file_cannot_stop_an_unrelated_process(data_dir, monkeypatch):
    settings = {"toolkit_url": "http://127.0.0.1:8675"}
    toolkit._pidfile(settings).write_text(json.dumps({"pid": 12345}))
    monkeypatch.setattr(toolkit.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(toolkit.subprocess, "check_output", lambda *args, **kwargs: b"other program")
    signals = []
    monkeypatch.setattr(toolkit.os, "killpg", lambda *args: signals.append(args))
    assert toolkit.stop(settings)["managed"] is False
    assert signals == []


def test_occupied_toolkit_port_cannot_launch_second_worker(data_dir, monkeypatch):
    import socket

    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        settings = {"toolkit_url": f"http://127.0.0.1:{port}"}
        status = {"online": False, "managed": False, "startable": True, "root": str(data_dir),
                  "error": "Authentication failed"}
        monkeypatch.setattr(toolkit, "status", lambda *args, **kwargs: status)
        with pytest.raises(toolkit.ToolkitError, match="Authentication failed"):
            toolkit.start(settings)


def test_default_samples_are_independent_of_caption_text(studio):
    project = studio.db.create_project("Kettle", "zx_tea", "kettle")
    caption = "zx_tea kettle beside a private note"
    photos = [{"included": True, "caption": caption}]
    prompts = recipe.resolve(project, photos, None)["sample_prompts"]
    assert len(prompts) == 4 and all("zx_tea kettle" in p and "private note" not in p for p in prompts)
    project["config"]["recipe"]["sample_prompts"] = ["zx_tea kettle on a shelf"]
    assert recipe.resolve(project, photos, None)["sample_prompts"] == ["zx_tea kettle on a shelf"]
