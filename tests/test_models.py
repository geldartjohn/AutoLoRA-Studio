"""Model storage and resume tests with an in-memory Hugging Face endpoint."""
import hashlib
import json

import httpx
import pytest

from autolora import models

REPO = "org/custom"
WEIGHT = "model.safetensors"


def fake_file(name, content):
    return {"type": "file", "path": name, "size": len(content),
            "lfs": {"size": len(content), "oid": hashlib.sha256(content).hexdigest()}}


def fake_repository(monkeypatch, files):
    def respond(request):
        name = request.url.path.rsplit("/", 1)[-1]
        if name == "main":
            return httpx.Response(200, json=[fake_file(k, v) for k, v in files.items()])
        assert name in files
        return httpx.Response(200, content=files[name])

    monkeypatch.setattr(models, "hf_token", lambda: None)
    monkeypatch.setattr(models, "_client", lambda _: httpx.Client(transport=httpx.MockTransport(respond)))


def test_only_root_model_data_is_selected(monkeypatch):
    fake_repository(monkeypatch, {
        "config.json": b"{}", WEIGHT: b"ok", "tokenizer.json": b"{}", "chat_template.jinja": b"ok",
        "/absolute.txt": b"", "subdir/config.json": b"", "../model.safetensors": b"",
        r"..\outside.json": b"", "tokenizer.py": b"", "modeling.py": b"", ".autolora.json": b"",
        "tokenizer.bin": b"", "weights.pt": b"",
    })
    files = models.list_repo_files(REPO)
    assert {item["path"] for item in files} == {"config.json", WEIGHT, "tokenizer.json", "chat_template.jinja"}


def test_only_complete_local_installs_are_managed(data_dir, ctx, monkeypatch):
    settings = {"caption_model": REPO}
    target = data_dir / "models" / "caption" / models.slug(REPO)
    cached = models.hf_cache_dir() / "models--org--custom" / "snapshots" / "revision"
    cached.mkdir(parents=True)
    (cached / "config.json").write_text("{}")
    (cached / WEIGHT).write_bytes(b"cached")
    entry = models.catalog(data_dir, settings)["caption"][-1]
    assert entry["installed"] and not entry["managed"]
    assert not models.delete_caption_model(data_dir, REPO)
    fake_repository(monkeypatch, {"config.json": b"{}", WEIGHT: b"weights"})
    result = models.download_caption_model(data_dir, REPO, ctx)
    assert result["bytes"] == 9 and ctx.updates[-1]["progress"] == ctx.updates[-1]["total"] == 9
    assert not models.downloads.get(REPO)
    assert models.catalog(data_dir, settings)["caption"][-1]["managed"]
    assert models.resolve_caption_model(data_dir, settings) == target
    assert models.delete_caption_model(data_dir, REPO)
    assert models.resolve_caption_model(data_dir, settings) == cached


def test_missing_shard_keeps_resume_marker(data_dir, ctx, monkeypatch):
    index = json.dumps({"weight_map": {"a": WEIGHT, "b": "missing.safetensors"}}).encode()
    fake_repository(monkeypatch, {"config.json": b"{}", WEIGHT: b"weights", "model.safetensors.index.json": index})
    with pytest.raises(ValueError, match="Incomplete model"):
        models.download_caption_model(data_dir, REPO, ctx)
    target = data_dir / "models" / "caption" / models.slug(REPO)
    assert (target / ".incomplete").exists() and not models.downloads.get(REPO)
    (target / "missing.safetensors").write_bytes(b"other")
    assert models.find_local_model(data_dir, REPO) is None
    with pytest.raises(ValueError, match="complete model"):
        models.resolve_caption_model(data_dir, {"caption_model_path": str(target)})
    target.joinpath(".incomplete").unlink()
    assert models.find_local_model(data_dir, REPO) == target


@pytest.mark.parametrize("status", [200, 206, 416])
def test_byte_range_resume_and_server_fallback(tmp_path, status):
    destination, partial = tmp_path / WEIGHT, tmp_path / (WEIGHT + ".part")
    partial.write_bytes(b"abc")
    counts, cached = [], []

    def handler(request):
        assert request.headers["Range"] == "bytes=3-"
        if status == 206:
            return httpx.Response(206, content=b"def", headers={"Content-Range": "bytes 3-5/6"})
        return httpx.Response(status, content=b"abcdef")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        def download():
            models._download_file(client, "https://example.test/x", destination, 6, counts.append,
                                  lambda: False, hashlib.sha256(b"abcdef").hexdigest(), cached.append)

        if status == 416:
            with pytest.raises(ValueError, match="range"):
                download()
            assert not destination.exists()
        else:
            download()
            assert destination.read_bytes() == b"abcdef"
            assert sum(counts) + sum(cached) == 6
            assert sum(counts) == (3 if status == 206 else 6)
        assert not partial.exists()


def test_rejects_misaligned_resume_without_modifying_partial(tmp_path):
    destination, partial = tmp_path / WEIGHT, tmp_path / (WEIGHT + ".part")
    partial.write_bytes(b"ab")
    transport = httpx.MockTransport(lambda _: httpx.Response(
        206, content=b"bc", headers={"Content-Range": "bytes 1-2/3"}))
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="range"):
        models._download_file(client, "https://example.test/x", destination, 3, lambda n: None, lambda: False)
    assert not destination.exists() and partial.read_bytes() == b"ab"


def test_same_size_corruption_is_repaired_or_never_promoted(tmp_path):
    destination = tmp_path / WEIGHT
    destination.write_bytes(b"corrupt")
    checksum = hashlib.sha256(b"weights").hexdigest()
    responses = iter((b"invalid", b"weights"))
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=next(responses)))
    with httpx.Client(transport=transport) as client:
        def download():
            models._download_file(client, "https://example.test/x", destination, 7, lambda n: None,
                                  lambda: False, checksum)

        with pytest.raises(ValueError, match="Checksum"):
            download()
        assert not (tmp_path / (WEIGHT + ".part")).exists()
        download()
        assert destination.read_bytes() == b"weights"


def test_subject_download_reports_combined_progress(data_dir, ctx, monkeypatch):
    fake_repository(monkeypatch, {"config.json": b"{}", WEIGHT: b"weights"})
    result = models.download_subject_models(data_dir, ctx)
    assert list(result) == [m["id"] for m in models.SUBJECT_MODELS]
    updates = [update for update in ctx.updates if "progress" in update]
    assert all(update["total"] == 18 for update in updates)
    completed = [update["progress"] for update in updates]
    assert completed == sorted(completed) and completed[-1] == 18
    assert not models.download_subject_models(data_dir, ctx)


def test_cancel_then_resume_does_not_publish_an_incomplete_model(data_dir, ctx, monkeypatch):
    from autolora.tasks import TaskCancelled

    files = {"config.json": b"{}", WEIGHT: b"x" * (2 << 20)}
    fake_repository(monkeypatch, files)
    update = ctx.update

    def stop(**kwargs):
        update(**kwargs)
        ctx.cancelled = kwargs.get("progress", 0) >= (1 << 20)

    monkeypatch.setattr(ctx, "update", stop)
    with pytest.raises(TaskCancelled):
        models.download_caption_model(data_dir, REPO, ctx)
    target = data_dir / "models" / "caption" / models.slug(REPO)
    assert (target / ".incomplete").exists()
    assert (target / (WEIGHT + ".part")).stat().st_size == 1 << 20
    assert not models.downloads.get(REPO) and models.find_local_model(data_dir, REPO) is None
    monkeypatch.setattr(ctx, "update", update)
    ctx.cancelled = False
    models.download_caption_model(data_dir, REPO, ctx)
    assert models.find_local_model(data_dir, REPO) == target
    assert (target / WEIGHT).read_bytes() == files[WEIGHT]
