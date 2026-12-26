"""HTTP API and AI Toolkit handoff, with a mocked Toolkit."""
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from autolora import toolkit
from autolora.toolkit import request as toolkit_request


@pytest.fixture()
def client(data_dir):
    from autolora.app import app

    with TestClient(app, base_url="http://127.0.0.1:7860") as test_client:
        yield test_client


def jpeg(seed, size=(900, 1200)):
    import numpy as np

    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1] // 20, size[0] // 20, 3), dtype=np.uint8)).resize(size)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def test_rejects_foreign_hosts_and_cross_site_writes(client):
    assert client.get("/api/health").json()["app"] == "autolora"
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403
    response = client.post("/api/projects", json={"name": "x", "trigger": "ohwx"}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_project_flow_over_http(client):
    project = client.post("/api/projects", json={"name": "Roadster", "trigger": "ohwx_roadster", "class_word": "car",
                                                "preset": "sdxl"}).json()
    assert project["config"]["caption"] == {"guidance": ""}
    pid = project["id"]
    files = [("files", (f"p{i}.jpg", jpeg(i), "image/jpeg")) for i in range(3)]
    result = client.post(f"/api/projects/{pid}/upload", files=files).json()
    assert result["imported"] == 3
    client.post(f"/api/projects/{pid}/frame", json={}).raise_for_status()
    images = client.get(f"/api/projects/{pid}").json()["images"]
    image = images[0]
    assert client.get(f"/api/projects/{pid}/images/{image['id']}/thumb").headers["content-type"] == "image/jpeg"
    # Frame edits and caption edits.
    patched = client.patch(f"/api/projects/{pid}/images/{image['id']}",
                           json={"crop": {"x": 0, "y": 0, "w": 0.5, "h": 0.5, "aspect": "1:1"}}).json()
    assert patched["crop_mode"] == "manual" and patched["crop"]["aspect"] == "1:1"
    returned = {**patched["crop"], "tw": 12, "th": 27, "upscale": 999}
    again = client.patch(f"/api/projects/{pid}/images/{image['id']}", json={"crop": returned}).json()
    assert again["crop"] == patched["crop"]
    render = client.get(f"/api/projects/{pid}/images/{image['id']}/render")
    assert Image.open(io.BytesIO(render.content)).size == (1024, 1024)
    for item in images:
        client.patch(f"/api/projects/{pid}/images/{item['id']}", json={"caption": "ohwx_roadster car in daylight"})
    url = f"/api/projects/{pid}"
    image_url = f"{url}/images/{image['id']}"
    assert client.patch(image_url, json={"reviewed": True}).json()["reviewed"]
    replacement = client.post(f"{url}/captions/bulk", json={"find": "daylight", "replace": "moonlight"})
    assert replacement.json()["changed"] == 3
    edited = client.get(image_url).json()
    assert edited["caption"] == "ohwx_roadster car in moonlight" and not edited["reviewed"]
    updated = client.patch(image_url, json={"caption": "ohwx_roadster car at dusk", "reviewed": True}).json()
    assert updated["reviewed"]
    assert not client.patch(image_url, json={"caption": "ohwx_roadster car at dawn"}).json()["reviewed"]
    config = client.patch(url, json={"config": {"caption": {"guidance": "Mention the lighting."}}})
    assert config.json()["config"]["caption"] == {"guidance": "Mention the lighting."}
    presets = client.get("/api/system").json()["presets"]
    assert {entry["key"] for entry in presets} == {"flux", "sdxl", "zimage:turbo", "qwen_image"}

    recipe_view = client.get(f"/api/projects/{pid}/recipe").json()
    assert recipe_view["params"]["preset"] == "sdxl" and "arch: sdxl" in recipe_view["yaml"]
    assert not any(c["level"] == "error" for c in recipe_view["checks"])
    bad = client.patch(f"/api/projects/{pid}/images/{image['id']}", json={"crop": {"x": 0, "y": 0, "w": 1, "h": 1, "aspect": "5:2"}})
    assert bad.status_code == 400


def test_delete_project_removes_files_and_project_history(client, ctx):
    from autolora import app as app_module
    from autolora import recipe

    removed = client.post("/api/projects", json={"name": "Delete me", "trigger": "ohwx_remove"}).json()
    kept = client.post("/api/projects", json={"name": "Keep me", "trigger": "ohwx_keep"}).json()
    pid = removed["id"]
    url = f"/api/projects/{pid}"
    s = app_module.studio
    folder = s.project_dir(pid)
    source = s.data_dir.parent / "source.jpg"
    source.write_bytes(jpeg(12))
    image_id = s.import_files(pid, [(source, source.name)])["ids"][0]
    s.finalize_import(pid)
    client.patch(f"{url}/images/{image_id}", json={"caption": "ohwx_remove parked"}).raise_for_status()
    exported = recipe.export_dataset(s, ctx, pid)
    assert s.db.export(pid, exported["export_id"])
    s.db.save_task({"id": "finished", "project_id": pid, "kind": "export", "status": "completed",
                    "progress": 1, "total": 1, "message": "Done", "created_at": 0, "updated_at": 0})
    assert any((folder / "originals").iterdir())

    response = client.delete(url)
    assert response.status_code == 200 and response.json() == {"deleted": True}
    assert client.get(url).status_code == 404
    assert [p["id"] for p in client.get("/api/projects").json()] == [kept["id"]]
    assert not folder.exists()
    assert source.is_file()
    assert not s.db.images(pid) and not s.db.exports(pid)
    assert client.get("/api/tasks", params={"project": pid}).json() == []
    assert client.delete(url).status_code == 200


def test_delete_project_waits_for_inflight_upload(client, monkeypatch):
    from autolora import app as app_module

    pid = client.post("/api/projects", json={"name": "Uploading", "trigger": "ohwx_upload"}).json()["id"]
    url = f"/api/projects/{pid}"
    started = threading.Event()
    finish = threading.Event()
    original_import = app_module.studio.import_files

    def blocked_import(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        return original_import(*args, **kwargs)

    monkeypatch.setattr(app_module.studio, "import_files", blocked_import)
    with ThreadPoolExecutor(max_workers=1) as executor:
        upload = executor.submit(client.post, f"{url}/upload", files={"files": ("p.jpg", jpeg(1), "image/jpeg")})
        try:
            assert started.wait(5)
            assert client.delete(url).status_code == 409
        finally:
            finish.set()
        assert upload.result(timeout=5).json()["imported"] == 1

    assert client.delete(url).status_code == 200
    assert not (app_module.studio.data_dir / "projects" / pid).exists()


def test_settings_validation_and_secret_masking(client):
    assert client.put("/api/settings", json={"caption_batch_size": 99}).status_code == 400
    saved = client.put("/api/settings", json={"openai_api_key": "sk-test", "caption_backend": "openai"}).json()
    assert saved["openai_api_key"] == "********" and saved["caption_backend"] == "openai"
    # Re-sending the mask keeps the stored secret.
    client.put("/api/settings", json={"openai_api_key": "********"})
    from autolora import app as app_module

    assert app_module.studio.db.settings()["openai_api_key"] == "sk-test"


class FakeToolkit:
    def __init__(self, root: Path):
        self.root = root
        self.jobs = {}
        self.queues = set()
        (root / "datasets").mkdir(parents=True)
        (root / "output").mkdir()

    def __call__(self, url, path, payload=None, *, timeout=6.0, method=None):
        if path == "/api/settings":
            return {"DATASETS_FOLDER": str(self.root / "datasets"), "TRAINING_FOLDER": str(self.root / "output")}
        if path == "/api/jobs" and payload is not None:
            if any(j["name"] == payload["name"] for j in self.jobs.values()):
                raise toolkit.ToolkitError("conflict")
            job = {"id": f"job{len(self.jobs)}", "name": payload["name"], "status": "stopped", "step": 0,
                   "job_config": json.dumps(payload["job_config"])}
            self.jobs[job["id"]] = job
            return job
        if path.startswith("/api/jobs?id="):
            return self.jobs.get(path.split("=", 1)[1])
        if path.startswith("/api/queue/") and path.endswith("/start"):
            self.queues.add(path.split("/")[3])
            return {}
        if path.endswith("/start"):
            job_id = path.split("/")[3]
            self.jobs[job_id]["status"] = "queued"
            return self.jobs[job_id]
        if "/loss" in path:
            return {"points": [{"step": 1, "value": 0.3}, {"step": 2, "value": 0.2}]}
        raise AssertionError(path)


def test_handoff_creates_stopped_job_with_hardlinked_dataset(studio, photos, ctx, tmp_path, monkeypatch):
    from autolora import recipe

    fake = FakeToolkit(tmp_path / "aitk")
    monkeypatch.setattr(toolkit, "request", fake)
    pid = studio.db.create_project("Roadster", "ohwx_roadster", "car")["id"]
    studio.import_files(pid, [(p, p.name) for p in sorted(photos.iterdir())])
    studio.finalize_import(pid)
    for image in studio.db.images(pid):
        studio.update_image(pid, image["id"], {"caption": "ohwx_roadster car in daylight"})
    export = recipe.export_dataset(studio, ctx, pid)
    studio.db.update_project(pid, trigger="new_trigger", config={"recipe": {"steps": 9999}})
    record = toolkit.handoff(studio, ctx, pid, export["export_id"])
    assert not fake.queues
    job = fake.jobs[record["job_id"]]
    assert job["status"] == "stopped"  # never started unless asked
    config = json.loads(job["job_config"])["config"]
    assert config["process"][0]["trigger_word"] == "ohwx_roadster"
    assert config["process"][0]["train"]["steps"] == export["steps"]
    dataset = Path(config["process"][0]["datasets"][0]["folder_path"])
    assert dataset.parent == tmp_path / "aitk" / "datasets"
    png = next(dataset.glob("*.png"))
    assert png.stat().st_nlink >= 2  # hard link: instant, no extra disk
    assert next(dataset.glob("*.txt")).stat().st_nlink == 1  # captions are real copies
    assert config["process"][0]["training_folder"] == str(tmp_path / "aitk" / "output")
    # A second handoff of the same export gets a fresh name instead of failing.
    second = toolkit.handoff(studio, ctx, pid, export["export_id"], start_training=True)
    assert second["job_name"] != record["job_name"] and fake.jobs[second["job_id"]]["status"] == "queued"
    assert fake.queues == {"0"}
    state = toolkit.job_state(studio.db.settings(), second)
    assert state["status"] == "queued" and state["loss"] == [[1, 0.3], [2, 0.2]]


def test_toolkit_status_offline_is_graceful(data_dir):
    status = toolkit.status({"toolkit_url": "http://127.0.0.1:9", "toolkit_root": ""}, fresh=True)
    assert status["online"] is False and status["error"]


def test_car_example_and_final_lora_download(client, ctx, tmp_path, monkeypatch):
    from autolora import app as api
    from autolora import recipe

    example = client.post("/api/examples/car").json()
    url = f"/api/projects/{example['id']}"
    images = client.get(url).json()["images"]
    assert {i["filename"] for i in images} == {"front.webp", "rear.webp", "side.webp"}
    assert all(i["included"] and i["crop"] and "ohwx_fastback car" in i["caption"] for i in images)
    assert len({i["caption"] for i in images}) == 3
    assert not any(c["level"] == "error" for c in client.get(url + "/recipe").json()["checks"])

    export = recipe.export_dataset(api.studio, ctx, example["id"])
    item_url = f"{url}/exports/{export['export_id']}"
    assert client.get(item_url + "/lora").status_code == 404
    fake = FakeToolkit(tmp_path / "aitk")
    monkeypatch.setattr(toolkit, "request", fake)
    record = toolkit.handoff(api.studio, ctx, example["id"], export["export_id"])
    fake.jobs[record["job_id"]]["status"] = "completed"
    folder = Path(record["training_folder"]) / record["job_name"]
    folder.mkdir()
    assert client.get(item_url + "/job").json()["lora"] is None
    output = folder / (record["job_name"] + ".safetensors")
    output.write_bytes(b"test checkpoint")
    assert client.get(item_url + "/job").json()["lora"] == output.name
    download = client.get(item_url + "/lora")
    assert download.content == output.read_bytes() and output.name in download.headers["content-disposition"]
    output.unlink()
    output.symlink_to(folder.parent / "other.safetensors")
    output.resolve().write_bytes(b"other job")
    assert client.get(item_url + "/lora").status_code == 502
    assert client.delete(url).is_success
    assert client.get("/static/example/front.webp").is_success


def test_starter_captions_only_fill_blank_included_photos(client):
    project = client.post("/api/projects", json={"name": "Satchel", "trigger": "qxsat", "class_word": "bag"}).json()
    url = f"/api/projects/{project['id']}"
    files = [("files", (f"p{i}.jpg", jpeg(i), "image/jpeg")) for i in range(3)]
    client.post(url + "/upload", files=files).raise_for_status()
    first, second, third = client.get(url).json()["images"]
    client.patch(f"{url}/images/{first['id']}", json={"caption": "My own caption", "reviewed": True}).raise_for_status()
    client.patch(f"{url}/images/{second['id']}", json={"included": False}).raise_for_status()
    assert client.post(url + "/captions/starter").json() == {"changed": 1}
    assert client.post(url + "/captions/starter").json() == {"changed": 0}
    first, second, third = client.get(url).json()["images"]
    assert first["caption"] == "My own caption" and first["reviewed"]
    assert not second["caption"]
    assert third["caption"] == "A photo of qxsat bag" and not third["reviewed"]


def test_job_link_survives_queue_failure_and_retry(studio, ctx, tmp_path, monkeypatch):
    from autolora import recipe
    from autolora.config import static_dir

    fake = FakeToolkit(tmp_path / "aitk")

    def stopped_queue(url, path, *args, **kwargs):
        if path.startswith("/api/queue/"):
            raise toolkit.ToolkitError("Offline")
        return fake(url, path, *args, **kwargs)

    monkeypatch.setattr(toolkit, "request", stopped_queue)
    studio.db.save_settings({"toolkit_gpu_ids": "1"})
    pid = studio.example_project(static_dir() / "example")["id"]
    eid = recipe.export_dataset(studio, ctx, pid)["export_id"]
    with pytest.raises(toolkit.ToolkitError, match="Job queued"):
        toolkit.handoff(studio, ctx, pid, eid, start_training=True)
    record = studio.db.export(pid, eid)["toolkit"]
    assert fake.jobs[record["job_id"]]["status"] == "queued"
    studio.db.save_settings({"toolkit_gpu_ids": "0"})
    monkeypatch.setattr(toolkit, "request", fake)
    toolkit.job_action(studio.db.settings(), record, "start_queue")
    assert fake.queues == {"1"} and len(fake.jobs) == 1


@pytest.mark.parametrize("invalid", [{"rank": -1}, {"steps": -100}, {"sample_prompts": "car"},
                                      {"model_path": 1}, {"lr": "abc"}, {"preset": "other"}])
def test_invalid_recipe_edit_does_not_break_the_project(client, invalid):
    pid = client.post("/api/projects", json={"name": "Car", "trigger": "ohwx"}).json()["id"]
    url = f"/api/projects/{pid}"
    assert client.patch(url, json={"config": {"recipe": invalid}}).status_code == 400
    assert client.get(url + "/recipe").is_success


def test_rejects_invalid_model_ids_before_filesystem_changes(client, data_dir):
    installed = data_dir / "models" / "caption" / "org__model"
    installed.mkdir(parents=True)
    for invalid in (".", "..", "", "/tmp"):
        assert client.delete("/api/models", params={"id": invalid}).status_code == 400
        assert client.post("/api/models/download", json={"id": invalid}).status_code == 400
    assert installed.exists()


def test_other_local_origin_cannot_change_settings(client):
    response = client.put("/api/settings", headers={"Origin": "http://127.0.0.1:9999"},
                          json={"openai_url": "http://127.0.0.1:9999"})
    assert response.status_code == 403


def test_auth_token_only_goes_to_default_local_toolkit(monkeypatch):
    import httpx

    from autolora.toolkit import _base

    # The suite normally replaces request() to guarantee offline tests.
    assert _base("http://localhost:8675/") == "http://localhost:8675"
    for invalid in ("http://[", "http://localhost:invalid", "not a URL"):
        with pytest.raises(toolkit.ToolkitError):
            _base(invalid)

    seen = []
    def respond(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={})

    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setenv("AI_TOOLKIT_AUTH", "example-token")
    for host in ("127.0.0.1:8675", "localhost:8675", "localhost:7860", "other.example:8675"):
        toolkit_request(f"http://{host}", "/api/settings")
    assert seen == ["Bearer example-token", "Bearer example-token", None, None]


@pytest.mark.parametrize("value", [None, "Infinity", 1.5, False, [], {}])
def test_invalid_batch_size_is_a_client_error(client, value):
    assert client.put("/api/settings", json={"caption_batch_size": value}).status_code == 400


def test_vision_key_is_not_reused_at_new_endpoint(client):
    from autolora.app import S

    url = "http://localhost:11434/v1"
    client.put("/api/settings", json={"openai_url": url, "openai_api_key": "first"}).raise_for_status()
    client.put("/api/settings", json={"openai_url": url + "/"}).raise_for_status()
    assert S().db.settings()["openai_api_key"] == "first"
    response = client.put("/api/settings", json={"openai_url": "http://127.0.0.1:1234/v1",
                                                "openai_api_key": "********"})
    assert response.json()["openai_api_key"] == ""
    assert not S().db.settings()["openai_api_key"]
    for invalid in ("http://user:key@localhost", "file:///tmp", "ftp://example.org"):
        assert client.put("/api/settings", json={"openai_url": invalid}).status_code == 400


def test_ambiguous_writes_rejected_before_starting_tasks(client):
    pid = client.post("/api/projects", json={"name": "Bag", "trigger": "ohwx_bag", "class_word": "bag"}).json()["id"]
    base = f"/api/projects/{pid}"
    for path, data in [("/frame", {"reset": "false"}), ("/captions/run", {"ids": []}),
                       ("/captions/run", {"scope": "everthing"}), ("/exports/abc/handoff", {"start": "false"}),
                       ("/bulk", {"action": "delete", "ids": "id"})]:
        assert client.post(base + path, json=data).status_code == 400
    assert client.post(base + "/frame", content='{"reset":', headers={"Content-Type": "application/json"}).status_code == 400
    assert client.get("/api/tasks").json() == []


def test_caption_import_preserves_manual_work_and_scope(client):
    project = client.post("/api/examples/car").json()
    url = f"/api/projects/{project['id']}"
    first, second, third = client.get(url).json()["images"]
    client.patch(url + "/images/" + second["id"], json={"caption": ""}).raise_for_status()
    client.patch(url + "/images/" + third["id"], json={"caption": "", "included": False}).raise_for_status()
    records = {i["id"]: "ohwx_fastback car after rain" for i in [first, second, third]}
    assert client.post(url + "/captions/sidecars", json={"captions": records}).json()["changed"] == 1
    images = client.get(url).json()["images"]
    assert [i["caption"] for i in images] == [first["caption"], records[second["id"]], ""]
    client.patch(url + "/images/" + first["id"], json={"caption": ""}).raise_for_status()
    checks = client.get(url + "/checks").json()
    assert next(c["image_ids"] for c in checks if c["code"] == "captions") == [first["id"]]
    assert client.post(url + "/captions/starter", json={"ids": [third["id"]]}).json()["changed"] == 0
    assert client.post(url + "/captions/starter", json={"ids": [first["id"]]}).json()["changed"] == 1
    before = client.get(url).json()["images"]
    response = client.post(url + "/captions/bulk", json={"find": "car", "replace": "x" * 4000})
    assert response.status_code == 400
    assert client.get(url).json()["images"] == before


def test_private_media_and_configured_preview(client):
    url = "/api/projects/" + client.post("/api/examples/car").json()["id"]
    image_url = url + "/images/" + client.get(url).json()["images"][0]["id"]
    thumb = image_url + "/thumb"
    assert client.get(thumb, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    response = client.get(thumb)
    assert "private" in response.headers["cache-control"]
    assert response.headers["cross-origin-resource-policy"] == "same-origin"
    assert client.get("/").headers["x-frame-options"] == "DENY"
    for fmt, encoded in (("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP")):
        client.put("/api/settings", json={"export_format": fmt}).raise_for_status()
        render = client.get(image_url + "/render")
        assert Image.open(io.BytesIO(render.content)).format == encoded
        assert render.headers["cache-control"] == "no-store"


def test_product_workflow_and_builtin_models(client):
    assert client.get("/api/health").json()["workflow"] == "objects"
    catalog = client.get("/api/models").json()
    assert {entry["id"] for entry in catalog["caption"]} == {
        f"Qwen/Qwen3-VL-{size}B-Instruct" for size in (2, 4, 8)
    }
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert "/api/projects/{project_id}/matches" in paths
    assert "/api/projects/{project_id}/identity" not in paths
    pid = client.post("/api/examples/car").json()["id"]
    url = f"/api/projects/{pid}"
    assert client.get(url + "/matches").json() == client.get(url + "/identity").json()


@pytest.mark.parametrize("label", ["person", "fictional CHARACTER.", "Portrait", "---"])
def test_object_type_checked_before_creation_and_edit(client, label):
    data = {"name": "Pack", "trigger": "ohwx_pack", "class_word": label}
    rejected = client.post("/api/projects", json=data)
    assert rejected.status_code == 400 and "physical object type" in rejected.json()["detail"]
    assert not client.get("/api/projects").json()
    data["class_word"] = "travel backpack"
    project = client.post("/api/projects", json=data).json()
    url = "/api/projects/" + project["id"]
    rejected = client.patch(url, json={"class_word": label, "name": "Changed"})
    assert rejected.status_code == 400
    assert client.get(url).json()["project"] == project
    assert client.patch(url, json={"class_word": "portrait lens"}).status_code == 200


def test_project_and_recipe_projections_match_full_snapshot(client, ctx, monkeypatch):
    from autolora import app, recipe

    studio = app.S()
    monkeypatch.setattr(studio, "gpu_vram_mb", lambda: None)
    pid = client.post("/api/examples/car").json()["id"]
    url = f"/api/projects/{pid}"
    first, _, last = studio.db.images(pid)
    studio.update_image(pid, first["id"], {"caption": "ohwx_fastback car at a café", "reviewed": True})
    studio.update_image(pid, last["id"], {"included": False, "caption": ""})
    images = studio.db.images(pid)
    assert client.get(url).json()["images"] == studio.image_payload(images)
    checks = recipe.preflight(studio.db.project(pid), images)
    assert client.get(url + "/checks").json() == checks
    current = client.get(url + "/recipe").json()
    assert current["checks"] == checks and current["included"] == 2 and not current["stale"]
    recipe.export_dataset(studio, ctx, pid)
    assert not client.get(url + "/recipe").json()["stale"]
    studio.update_image(pid, last["id"], {"caption": "This is excluded"})
    assert not client.get(url + "/recipe").json()["stale"]
    studio.update_image(pid, first["id"], {"caption": "ohwx_fastback car in daylight"})
    assert client.get(url + "/recipe").json()["stale"]
