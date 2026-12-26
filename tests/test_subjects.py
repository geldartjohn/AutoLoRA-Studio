"""Grouping, detection and scan coordination with synthetic photos and vectors."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from autolora import recipe
from autolora.captions.service import LocalWorker
from autolora.config import DEFAULT_SETTINGS
from autolora.models import SUBJECT_MODEL, SUBJECT_MODELS, slug
from autolora.subjects import centroid, cluster_embeddings


def noisy_copies(prototype, count, rng, noise=0.5):
    """Unit vectors around a unit prototype; ``noise`` is the expected noise norm
    (0.5 → cosine ≈ 0.9 to the prototype, ≈ 0.8 between copies)."""
    vectors = prototype + rng.normal(0, noise / np.sqrt(prototype.size), (count, prototype.size))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_subject_threshold_groups_similar_and_separates_different_embeddings():
    rng = np.random.default_rng(0)
    dim = 384  # DINOv2-small CLS token
    car, bike, plane = (v / np.linalg.norm(v) for v in rng.normal(size=(3, dim)))
    embeddings = np.vstack([noisy_copies(car, 6, rng), noisy_copies(bike, 4, rng), noisy_copies(plane, 2, rng)])
    order = rng.permutation(len(embeddings))
    truth = np.array([0] * 6 + [1] * 4 + [2] * 2)[order]
    labels = cluster_embeddings(embeddings[order], DEFAULT_SETTINGS["subject_cluster_threshold"])
    assert len(set(labels)) == 3
    for group in range(3):  # every true group maps to exactly one label and vice versa
        assert len(set(labels[truth == group])) == 1
    assert sorted(np.bincount(labels).tolist(), reverse=True) == [6, 4, 2]  # largest first


def test_subject_threshold_splits_look_alikes_below_threshold():
    rng = np.random.default_rng(1)
    base = rng.normal(size=256)
    other = base + rng.normal(0, 1.6, 256)  # similar but distinct subject: cosine ≈ 0.5
    a, b = base / np.linalg.norm(base), other / np.linalg.norm(other)
    assert 0.3 < float(a @ b) < DEFAULT_SETTINGS["subject_cluster_threshold"]
    labels = cluster_embeddings(np.vstack([noisy_copies(a, 3, rng), noisy_copies(b, 3, rng)]),
                                DEFAULT_SETTINGS["subject_cluster_threshold"])
    assert labels.tolist() in ([0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0])


def test_one_group_fast_path_checks_every_view_and_keeps_input():
    rng = np.random.default_rng(23)
    item, other = np.eye(2, 384)
    views = noisy_copies(item, 36, rng).astype(np.float32)
    original = views.copy()
    assert cluster_embeddings(views, 0.55).tolist() == [0] * len(views)
    np.testing.assert_array_equal(views, original)
    # Matching first and last shots are no guarantee about the middle.
    views[13] = other
    labels = cluster_embeddings(views, 0.55)
    assert np.flatnonzero(labels).tolist() == [13]


def test_threshold_equality_joins_the_running_group():
    views = np.tile([1., 0.], (16, 1))
    views[1] = [0.6, 0.8]
    assert cluster_embeddings(views, 0.6).tolist() == [0] * len(views)
    assert cluster_embeddings(views, 0.600001).tolist() == [0, 1] + [0] * 14


# --- worker ------------------------------------------------------------------------

def test_worker_embeds_without_a_caption_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOLORA_FAKE_CAPTION", "1")
    Image.new("RGB", (64, 48), (200, 30, 30)).save(tmp_path / "red.jpg")
    Image.new("RGB", (64, 48), (30, 30, 200)).save(tmp_path / "blue.jpg")
    items = [{"id": "red", "image": str(tmp_path / "red.jpg")},
             {"id": "gone", "image": str(tmp_path / "missing.jpg")},
             {"id": "blue", "image": str(tmp_path / "blue.jpg")}]
    worker = LocalWorker(tmp_path / "logs")
    try:
        results = {i: (v, e) for i, v, e in worker.embed(sys.executable, str(tmp_path), items, batch_size=3)}
        assert list(results) == ["red", "gone", "blue"]
        assert worker.state == "idle" and worker.model_key is None
    finally:
        worker.shutdown()
    red, blue = results["red"][0], results["blue"][0]
    assert red.dtype == np.float32 and np.linalg.norm(red) == pytest.approx(1, abs=1e-5)
    assert float(red @ blue) < 0.5
    assert results["gone"][0] is None and results["gone"][1]  # reported per photo, not fatal


@pytest.mark.parametrize("box", [None, (30, 0, 60, 40)])
def test_embedder_normalizes_cls_for_detected_crop_or_whole_photo(tmp_path, monkeypatch, box):
    from autolora.captions import worker

    monkeypatch.setattr(worker, "FAKE", False)
    source = tmp_path / "subject.png"
    with Image.new("RGB", (60, 40), "blue") as image:
        image.paste((255, 0, 0), (30, 0, 60, 40))
        image.save(source)
    embedder = worker.Embedder()

    def locate(image, query):
        assert image.size == (60, 40) and query == "car."
        return box

    def cls_token(image):
        assert image.size == ((30, 40) if box else (60, 40))
        assert image.getpixel((0, 0)) == ((255, 0, 0) if box else (0, 0, 255))
        return np.array([3, 4], dtype=np.float32)

    monkeypatch.setattr(embedder, "locate", locate)
    monkeypatch.setattr(embedder, "cls_token", cls_token)
    np.testing.assert_allclose(embedder.vector(str(source), query="car."), [0.6, 0.8])


def vehicle_photo(path: Path, body, seed: int):
    """A coloured "vehicle" on a grey street with per-photo noise and position."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(-25, 25, (30, 40, 3))
    image = Image.fromarray(np.clip(110 + noise, 0, 255).astype(np.uint8)).resize((640, 480), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(image)
    x = int(rng.integers(20, 120))
    draw.rectangle([x, 120, x + 480, 400], fill=tuple(int(c + rng.integers(-15, 15)) for c in body))
    draw.ellipse([x + 40, 340, x + 140, 440], fill=(20, 20, 20))
    draw.ellipse([x + 340, 340, x + 440, 440], fill=(20, 20, 20))
    image.save(path, quality=92)


@pytest.fixture()
def fake_subject_model(data_dir, monkeypatch):
    for model in SUBJECT_MODELS:  # embedder + detector
        folder = data_dir / "models" / "subject" / slug(model["id"])
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_bytes(b"stub")
    monkeypatch.setenv("AUTOLORA_FAKE_CAPTION", "1")
    return data_dir / "models" / "subject" / slug(SUBJECT_MODEL["id"])


def wait_for_tasks(studio, pid, timeout=60):
    deadline = time.monotonic() + timeout
    while studio.tasks.active(pid):
        assert time.monotonic() < deadline, studio.tasks.active(pid)
        time.sleep(0.05)


def test_subject_grouping_scores_and_keeps_overrides(studio, fake_subject_model, fake_caption_model, tmp_path, ctx):
    studio.db.save_settings({"caption_python": sys.executable})
    folder = tmp_path / "vehicles"
    folder.mkdir()
    for i in range(4):
        vehicle_photo(folder / f"red_{i}.jpg", (200, 35, 30), seed=i)
    for i in range(3):
        vehicle_photo(folder / f"blue_{i}.jpg", (30, 60, 200), seed=10 + i)
    pid = studio.db.create_project("Red car", "ohwx_car", "car")["id"]
    summary = studio.import_files(pid, [(p, p.name) for p in sorted(folder.iterdir())])
    assert summary["imported"] == 7
    studio.finalize_import(pid)  # queues the background subject scan
    wait_for_tasks(studio, pid)
    names = {i["id"]: i["filename"] for i in studio.db.images(pid)}

    groups = studio.subject_groups(pid)
    assert groups["unscanned"] == 0 and groups["subjects_ready"]
    assert [g["images"] for g in groups["groups"]] == [4, 3]
    red_group = groups["groups"][0]
    assert names[red_group["cover"]].startswith("red_")

    studio.set_identity(pid, cluster=red_group["cluster"])
    project = studio.db.project(pid)
    references = project["config"]["identity"]["reference_images"]
    assert sorted(names[r] for r in references) == [f"red_{i}.jpg" for i in range(4)]
    images = {i["filename"]: i for i in studio.db.images(pid)}
    threshold = project["config"]["identity"]["threshold"]
    for name, image in images.items():
        assert image["crop"]["aspect"] == "4:3"
        assert image["included"] == name.startswith("red_")
        assert (image["identity_score"] >= threshold) == name.startswith("red_")

    # A manual choice survives re-scoring; the strictness slider moves automatic ones.
    studio.update_image(pid, images["blue_0.jpg"]["id"], {"included": True})
    studio.set_identity(pid, threshold=0.9)
    after = {i["filename"]: i for i in studio.db.images(pid)}
    assert after["blue_0.jpg"]["included"] and after["blue_0.jpg"]["include_mode"] == "manual"
    for image in after.values():
        if image["include_mode"] == "auto":
            assert image["included"] == (image["identity_score"] >= 0.9)
    assert not any(c["code"] == "identity" for c in recipe.preflight(project, list(after.values())))

    vectors = studio.subject_vectors(pid)
    anchor = centroid([vectors[image_id] for image_id in references])
    assert references[0] == max(references, key=lambda image_id: vectors[image_id] @ anchor)
    result = studio.captions.run(ctx, pid, [images["red_0.jpg"]["id"]])
    assert result["captioned"] == 1
    assert studio.db.image(pid, images["red_0.jpg"]["id"])["caption"].startswith("ohwx_car car")

    # Deleting a photo also removes its embedding and reference.
    studio.delete_images(pid, [images["red_3.jpg"]["id"]])
    assert studio.db.one("SELECT COUNT(*) AS n FROM subjects WHERE project_id=?", (pid,))["n"] == 6
    assert images["red_3.jpg"]["id"] not in studio.db.project(pid)["config"]["identity"]["reference_images"]
    studio.captions.worker.shutdown()


def test_subject_groups_over_http(data_dir):
    from fastapi.testclient import TestClient

    from autolora.app import app

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        catalog = client.get("/api/models").json()
        assert catalog["subject"]["id"] == "facebook/dinov2-small + IDEA-Research/grounding-dino-tiny"
        assert catalog["subject"]["size_mb"] == 88 + 690 and not catalog["subject"]["installed"]
        assert client.get("/api/system").json()["subjects_ready"] is False
        project = client.post("/api/projects", json={"name": "Bike", "trigger": "ohwx_bike"}).json()
        assert project["class_word"] == "car"
        identity_url = f"/api/projects/{project['id']}/identity"
        groups = client.get(identity_url).json()
        assert groups["groups"] == [] and groups["threshold"] == 0.40
        edited = client.patch(f"/api/projects/{project['id']}", json={"class_word": "motorcycle"}).json()
        assert edited["class_word"] == "motorcycle"
        response = client.post(f"/api/projects/{project['id']}/subjects/scan", json={})
        assert response.status_code == 400 and "Settings & models → Object matching" in response.json()["detail"]
        assert client.post(identity_url, json={"cluster": 5}).status_code == 400
        assert client.post(identity_url, json={"threshold": 1.0}).status_code == 400
        assert client.post(identity_url, json={"threshold": 0.65}).json()["threshold"] == 0.65


# --- regressions -------------------------------------------------------------------

def subject_project_with_photos(studio, tmp_path, count=3):
    studio.db.save_settings({"caption_python": sys.executable})
    folder = tmp_path / "vehicles"
    folder.mkdir(exist_ok=True)
    for i in range(count):
        vehicle_photo(folder / f"car_{i}.jpg", (200, 35, 30), seed=i)
    pid = studio.db.create_project("Car", "ohwx_car", "car")["id"]
    studio.import_files(pid, [(p, p.name) for p in sorted(folder.iterdir())])
    studio._finalize_timers.pop(pid).cancel()  # tests drive finalize/scans themselves
    return pid


def test_photos_imported_while_a_scan_finishes_are_scanned(studio, fake_subject_model, tmp_path):
    import threading

    pid = subject_project_with_photos(studio, tmp_path)
    # A scan past its last "new photos?" check: still registered as running.
    release = threading.Event()
    studio.tasks.submit("subjects", lambda ctx: release.wait(10), project_id=pid, label="Scan subjects")
    assert studio.queue_subject_scan(pid) is None
    release.set()
    deadline = time.monotonic() + 30
    while studio.subject_groups(pid)["unscanned"] and time.monotonic() < deadline:
        time.sleep(0.05)
    wait_for_tasks(studio, pid)
    assert studio.subject_groups(pid)["unscanned"] == 0
    studio.captions.worker.shutdown()


def test_failed_photos_are_not_rescanned_on_every_change(studio, fake_subject_model, tmp_path, ctx):
    pid = subject_project_with_photos(studio, tmp_path)
    broken = studio.db.images(pid)[0]["id"]
    preview = studio.project_dir(pid) / "previews" / f"{broken}.jpg"
    good = preview.read_bytes()
    preview.write_bytes(b"not a jpeg")
    studio.finalize_import(pid)
    wait_for_tasks(studio, pid)
    assert studio.subject_groups(pid)["unscanned"] == 1
    # Moving the strictness slider must not start another scan of the broken photo.
    studio.set_identity(pid, threshold=0.6)
    assert not studio.tasks.active(pid)
    # An explicit scan retries it.
    preview.write_bytes(good)
    assert studio.scan_subjects(ctx, pid) == {"images": 1, "failed": 0}
    assert studio.subject_groups(pid)["unscanned"] == 0
    studio.captions.worker.shutdown()


def test_no_automatic_scan_without_the_ml_environment(studio, fake_subject_model, tmp_path):
    pid = subject_project_with_photos(studio, tmp_path)
    studio.db.save_settings({"caption_python": str(tmp_path / "missing" / "python")})
    assert studio.queue_subject_scan(pid) is None and not studio.tasks.active(pid)
    assert studio.subject_groups(pid)["unscanned"] == 3  # the Select step offers a manual scan


def test_embeddings_from_a_different_configuration_are_treated_as_unscanned(studio, fake_subject_model, tmp_path):
    from autolora import models

    pid = subject_project_with_photos(studio, tmp_path, count=2)
    image_id = studio.db.images(pid)[0]["id"]
    other_id = studio.db.images(pid)[1]["id"]
    with studio.db.tx() as conn:
        conn.execute("INSERT INTO subjects (image_id, project_id, model, embedding) VALUES (?,?,?,?)",
                     (image_id, pid, "facebook/dinov2-small", np.ones(768, dtype=np.float32).tobytes()))
        conn.execute("INSERT INTO subjects (image_id, project_id, model, embedding) VALUES (?,?,?,?)",
                     (other_id, pid, "facebook/dinov2-small:cls", np.ones(384, dtype=np.float32).tobytes()))
    assert studio.subject_key(pid) == models.subject_embedding("car") == \
        "facebook/dinov2-small:cls:IDEA-Research/grounding-dino-tiny:visible-box-v1:car."
    assert studio.subject_vectors(pid) == {} and studio.subject_groups(pid)["unscanned"] == 2


def test_subject_box_picks_the_largest_confident_detection():
    from autolora.captions.worker import subject_box

    size = (1000, 600)
    # A confident small car and a big, half-as-confident one: the big one is the subject.
    boxes, scores = [[100, 100, 200, 160], [400, 150, 800, 450], [0, 0, 990, 590]], [0.8, 0.45, 0.2]
    assert subject_box(boxes, scores, size) == (360, 120, 840, 480)  # padded by 10% per side
    # Much less confident than the best box: ignored even though it is larger.
    assert subject_box([[100, 100, 200, 160], [400, 150, 800, 450]], [0.8, 0.3], size) == (90, 94, 210, 166)
    assert subject_box([[10, 10, 990, 590]], [0.9], size) is None  # the photo is the subject: whole photo
    assert subject_box([[100, 100, 300, 300]], [0.2], size) is None  # nothing confident: whole photo
    assert subject_box([], [], size) is None
    assert subject_box([[0, 0, 300, 200]], [0.5], size) == (0, 0, 330, 220)  # clipped to the frame
    assert subject_box([[10, 10, 20, 20]], [0.9], size) is None  # too small to embed
    assert subject_box([[-500, 10, 50, 100], [100, 100, 200, 160]], [0.8, 0.7], size) == (90, 94, 210, 166)
    assert subject_box([[-300, 10, -10, 300], [100, 100, 200, 160]], [0.9, 0.3], size) == (90, 94, 210, 166)


def test_subject_query_follows_the_class_word():
    from autolora.models import subject_embedding, subject_query

    assert subject_query("Car") == "car." and subject_query("  sports   car. ") == "sports car."
    assert subject_embedding("motorcycle") != subject_embedding("car")


def test_class_word_change_reembeds_with_the_new_detector_query(studio, fake_subject_model, tmp_path, ctx):
    from autolora import models

    pid = subject_project_with_photos(studio, tmp_path, count=2)
    sent = []
    embed = studio.captions.worker.embed

    def spy(*args, **kwargs):
        sent.append((kwargs.get("detector_path"), kwargs.get("query")))
        return embed(*args, **kwargs)

    studio.captions.worker.embed = spy
    assert studio.scan_subjects(ctx, pid) == {"images": 2, "failed": 0}
    detector = models.resolve_subject_model(studio.data_dir)[1]
    assert sent == [(str(detector), "car.")] and detector.name == slug(models.SUBJECT_DETECTOR["id"])
    studio.db.update_project(pid, class_word="Motorcycle")
    assert studio.subject_groups(pid)["unscanned"] == 2  # stored under the old query
    assert studio.scan_subjects(ctx, pid) == {"images": 2, "failed": 0}
    assert sent[-1] == (str(detector), "motorcycle.")
    keys = {r["model"] for r in studio.db.query("SELECT model FROM subjects WHERE project_id=?", (pid,))}
    assert keys == {models.subject_embedding("motorcycle")}
    studio.captions.worker.shutdown()


def test_subject_models_need_both_downloads(data_dir):
    from autolora import models

    assert not models.subject_models_installed(data_dir)
    folder = data_dir / "models" / "subject" / slug(models.SUBJECT_MODEL["id"])
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"stub")
    assert not models.subject_models_installed(data_dir)  # an install from before localization
    with pytest.raises(ValueError, match="690 MB to go"):
        models.resolve_subject_model(data_dir)


def test_automatic_subject_scan_retries_a_photo_when_its_class_changes(studio, tmp_path, ctx, monkeypatch):
    pid = subject_project_with_photos(studio, tmp_path, count=1)
    image_id = studio.db.images(pid)[0]["id"]

    def embed(ctx, items, class_word):
        assert len(items) == 1 and items[0]["id"] == image_id
        if class_word == "car":
            yield image_id, None, "failed to embed this photo as a car"
        else:
            yield image_id, np.array([1.0, 0.0], dtype=np.float32), None

    monkeypatch.setattr(studio.captions, "embed", embed)
    assert studio.scan_subjects(ctx, pid, automatic=True) == {"images": 0, "failed": 1}
    assert studio.scan_subjects(ctx, pid, automatic=True) == {"images": 0, "failed": 0}
    studio.db.update_project(pid, class_word="motorcycle")
    assert studio.scan_subjects(ctx, pid, automatic=True) == {"images": 1, "failed": 0}
    assert set(studio.subject_vectors(pid)) == {image_id}


def test_subject_scan_stops_when_class_changes_after_start(studio, tmp_path, ctx, monkeypatch):
    pid = subject_project_with_photos(studio, tmp_path, count=1)
    read_project = studio.db.project

    def change_class_after_snapshot(project_id):
        project = read_project(project_id)
        if project_id == pid:
            monkeypatch.setattr(studio.db, "project", read_project)
            studio.db.update_project(pid, class_word="motorcycle")
        return project

    def unexpected_embed(*args):
        pytest.fail("The superseded scan started an embedding batch")

    monkeypatch.setattr(studio.db, "project", change_class_after_snapshot)
    monkeypatch.setattr(studio.captions, "embed", unexpected_embed)

    assert studio.scan_subjects(ctx, pid) == {"images": 0, "failed": 0}
    assert studio.db.project(pid)["class_word"] == "motorcycle"


def test_deleting_the_last_reference_clears_subject_selection(studio, tmp_path):
    pid = subject_project_with_photos(studio, tmp_path, count=2)
    reference, remaining = [image["id"] for image in studio.db.images(pid)]
    studio.db.update_project(pid, config={"identity": {"reference_images": [reference]}})
    studio.update_image(pid, remaining, {"included": False})

    studio.delete_images(pid, [reference])

    project = studio.db.project(pid)
    identity = project["config"]["identity"]
    assert identity["reference_images"] == []
    assert studio.db.image(pid, remaining)["include_mode"] == "manual"
    assert not studio.db.image(pid, remaining)["included"]


def test_import_folder_rejects_an_empty_path(data_dir, studio, ctx, tmp_path, monkeypatch):
    """An empty path used to resolve to the server's working directory and import it recursively."""
    from fastapi.testclient import TestClient

    from autolora.app import app

    vehicle_photo(tmp_path / "stray.jpg", (200, 35, 30), seed=0)
    monkeypatch.chdir(tmp_path)
    pid = studio.db.create_project("Car", "ohwx_car", "car")["id"]
    for empty in ("", "   "):
        with pytest.raises(ValueError, match="Choose a folder"):
            studio.import_folder(ctx, pid, empty)
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        project = client.post("/api/projects", json={"name": "Bike", "trigger": "ohwx_bike"}).json()
        response = client.post(f"/api/projects/{project['id']}/import-folder", json={"path": ""})
        assert response.status_code == 400 and "Choose a folder" in response.json()["detail"]
    assert studio.db.images(pid) == []


def test_train_reports_subject_match_share(studio, fake_subject_model, tmp_path, ctx):
    from fastapi.testclient import TestClient

    from autolora import app as app_module

    pid = subject_project_with_photos(studio, tmp_path, count=3)
    project = studio.db.project(pid)
    assert recipe.subject_match_share(project, studio.db.images(pid)) is None  # no subject chosen yet
    studio.scan_subjects(ctx, pid)
    studio.set_identity(pid, cluster=studio.subject_groups(pid)["groups"][0]["cluster"])
    images = studio.db.images(pid)
    studio.update_image(pid, images[0]["id"], {"included": True})
    with studio.db.tx() as conn:  # a hand-included photo below the match threshold
        studio.db.update_image(images[0]["id"], conn, identity_score=0.1)
    share = recipe.subject_match_share(studio.db.project(pid), studio.db.images(pid))
    included = [i for i in studio.db.images(pid) if i["included"]]
    assert share == pytest.approx(sum(i["identity_score"] >= 0.40 for i in included) / len(included)) and share < 1
    with TestClient(app_module.app, base_url="http://127.0.0.1:7860") as client:
        assert client.get(f"/api/projects/{pid}/recipe").json()["subject_match"] == pytest.approx(share)
    studio.captions.worker.shutdown()


def test_saved_threshold_is_reported_alongside_default(studio, tmp_path):
    pid = subject_project_with_photos(studio, tmp_path, count=1)
    studio.db.update_project(pid, config={"identity": {"threshold": 0.55}})
    identity = studio.subject_groups(pid)
    assert identity["threshold"] == 0.55 and identity["default_threshold"] == 0.40
    assert studio.db.project(pid)["config"]["identity"]["threshold"] == 0.55


def test_matching_multiple_views_uses_closest_centroid_and_can_be_cleared(studio, photos):
    pid = studio.db.create_project("Mug", "ohwx_mug", "coffee mug")["id"]
    ids = studio.import_files(pid, [(p, p.name) for p in sorted(photos.iterdir())], defer_finalize=False)["ids"]
    # Front, rear, unrelated object and a third angle similar to the rear.
    vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, .96, .28]]
    with studio.db.tx() as conn:
        for i, vector in enumerate(vectors):
            conn.execute("INSERT INTO subjects(image_id,project_id,model,embedding,cluster) VALUES(?,?,?,?,?)",
                         (ids[i], pid, studio.subject_key(pid), np.asarray(vector, dtype=np.float32).tobytes(), i))
    studio.set_identity(pid, covers=[ids[0]], threshold=.9)
    assert [i["included"] for i in studio.db.images(pid)] == [True, False, False, False]
    result = studio.set_identity(pid, covers=ids[:2])
    assert sum(group["selected"] for group in result["groups"]) == 2
    assert [i["identity_score"] for i in studio.db.images(pid)] == [1, 1, 0, .96]
    assert [i["included"] for i in studio.db.images(pid)] == [True, True, False, True]
    with pytest.raises(ValueError, match="not found"):
        studio.set_identity(pid, covers=["removed"])
    studio.update_image(pid, ids[3], {"included": False})
    studio.set_identity(pid, covers=[])
    assert [i["included"] for i in studio.db.images(pid)] == [True, True, True, False]
    assert all(i["identity_score"] is None for i in studio.db.images(pid))
