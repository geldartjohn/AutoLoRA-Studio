"""CPU regression coverage for photo integrity, curation and object-aware framing."""
import hashlib
import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from tempfile import SpooledTemporaryFile

import numpy as np
import pytest
from conftest import synthetic_photo
from PIL import Image

from autolora import framing, imaging
from autolora.captions import worker
from autolora.db import Database


def test_all_training_buckets_preserve_product_proportions():
    for label in framing.ASPECTS:
        for resolution in framing.RESOLUTIONS:
            crop = framing.center_crop(1400, 800, resolution, label)
            adjusted = framing.normalize_crop(crop, 1400, 800, resolution)
            for c in (crop, adjusted):
                assert c["w"] * 1400 / (c["h"] * 800) == pytest.approx(c["tw"] / c["th"])
                assert 0 <= c["x"] <= 1 - c["w"] + 1e-9
                assert 0 <= c["y"] <= 1 - c["h"] + 1e-9


def test_subject_can_change_bucket_and_unavoidable_cut_is_flagged():
    # At 512 the 4:3 label is actually 576x448. A 3:2 crop keeps the whole product.
    box = [0, 0.2, 1, 0.8]
    crop = framing.automatic_crop(1600, 1200, 512, box)
    assert crop["aspect"] == "3:2"
    assert crop["w"] == 1 and not crop.get("subject_clipped")
    panorama = framing.automatic_crop(4000, 800, 1024, box)
    assert "subject_clipped" in {w["code"] for w in framing.crop_warnings({}, panorama)}
    assert panorama["x"] + panorama["w"] / 2 == pytest.approx(0.5)


def test_detection_coordinates_are_normalized_before_worker_crop(tmp_path, monkeypatch):
    photo = synthetic_photo(tmp_path / "photo.jpg", size=(640, 320))
    embedder = worker.Embedder()
    monkeypatch.setattr(worker, "FAKE", True)
    monkeypatch.setattr(embedder, "locate", lambda image, query: (320, 80, 640, 320))
    vector, box = embedder.vector(str(photo), "backpack.", with_box=True)
    assert np.linalg.norm(vector) == pytest.approx(1)
    assert box == (0.5, 0.25, 1, 1)


def test_scan_protects_off_center_subject_without_replacing_manual_crop(studio, tmp_path, ctx, monkeypatch):
    photo = synthetic_photo(tmp_path / "offcenter.jpg", size=(1600, 640))
    pid = studio.db.create_project("Bag", "bag123", "backpack")["id"]
    image_id = studio.import_files(pid, [(photo, photo.name)], defer_finalize=False)["ids"][0]

    def crop():
        return studio.db.image(pid, image_id)["crop"]

    centered = crop()
    assert centered["x"] > 0
    box = [0.75, 0.25, 1.0, 0.75]
    monkeypatch.setattr(studio.captions, "embed",
                        lambda *args: [(image_id, np.array([1, 0], dtype=np.float32), None, box)])
    studio.scan_subjects(ctx, pid)
    assert crop()["subject"] and crop()["x"] + crop()["w"] == pytest.approx(1)
    studio.set_resolution(pid, 768)
    assert crop()["x"] + crop()["w"] == pytest.approx(1)
    manual = studio.update_image(pid, image_id, {"crop": centered})["crop"]
    studio.scan_subjects(ctx, pid, rescan=True)
    assert crop() == manual
    studio.apply_framing(pid, reset=True)
    assert crop()["subject"]
    studio.db.update_project(pid, class_word="mug")
    studio.refresh_identity(pid)
    assert crop() == framing.center_crop(1600, 640, 768)


def test_preexisting_database_gains_nullable_detection_box(tmp_path):
    path = tmp_path / "studio.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE subjects(image_id TEXT PRIMARY KEY, project_id TEXT, model TEXT, "
                     "embedding BLOB, cluster INTEGER)")
        conn.execute("INSERT INTO subjects VALUES('a','p','model',X'0102',0)")
    db = Database(path)
    assert tuple(db.one("SELECT embedding, box FROM subjects")) == (b"\x01\x02", None)


def test_concurrent_imports_keep_one_original_and_matching_derivatives(studio, tmp_path):
    photo = synthetic_photo(tmp_path / "bag.jpg", size=(512, 384))
    pid = studio.db.create_project("Bag", "bag123")["id"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: studio.import_files(pid, [(photo, photo.name)]), range(3)))
    assert sum(result["duplicates"] for result in results) == 2
    assert len(studio.db.images(pid)) == 1
    directory = studio.project_dir(pid)
    for folder in ("originals", "thumbs", "previews"):
        assert len(list((directory / folder).iterdir())) == 1
    assert next((directory / "originals").iterdir()).read_bytes() == photo.read_bytes()
    assert not list(directory.glob(".import-*"))


def test_failed_batch_leaves_no_files_or_partial_rows(studio, photos, monkeypatch):
    pid = studio.db.create_project("Bag", "bag123")["id"]
    original = studio.db.insert_image

    def fail_second(record, db):
        if record["position"] == 1:
            raise OSError("disk full")
        original(record, db)

    monkeypatch.setattr(studio.db, "insert_image", fail_second)
    with pytest.raises(OSError, match="disk full"):
        studio.import_files(pid, [(photo, photo.name) for photo in photos.iterdir()])
    assert not studio.db.images(pid)
    assert not any(p.is_file() for p in studio.project_dir(pid).rglob("*"))
    assert len(list(photos.iterdir())) == 4


def test_folder_order_and_skipping_hidden_or_symlinked_images(studio, tmp_path, photos, ctx):
    private = photos / ".private"
    private.mkdir()
    hidden = synthetic_photo(private / "hidden.jpg", seed=99)
    (photos / "alias.jpg").symlink_to(hidden)
    pid = studio.db.create_project("Bag", "bag123")["id"]
    result = studio.import_folder(ctx, pid, str(photos))
    assert result["imported"] == 4
    assert [i["filename"] for i in studio.db.images(pid)] == [f"photo_{i}.jpg" for i in range(4)]


def test_deleting_keeper_restores_last_near_duplicate(studio, tmp_path):
    photo = synthetic_photo(tmp_path / "large.jpg")
    small = tmp_path / "small.jpg"
    with Image.open(photo) as source:
        source.resize((600, 800)).save(small, quality=70)
    pid = studio.db.create_project("Bag", "bag123")["id"]
    studio.import_files(pid, [(p, p.name) for p in (small, photo)])
    studio.finalize_import(pid)
    duplicate, keeper = studio.db.images(pid)
    assert duplicate["duplicate_of"] == keeper["id"] and not duplicate["included"]
    studio.delete_images(pid, [keeper["id"]])
    remaining = studio.db.images(pid)[0]
    assert remaining["duplicate_of"] is None and remaining["included"]


def test_render_opens_original_once_and_excludes_camera_metadata(tmp_path, monkeypatch):
    source = tmp_path / "source.jpg"
    image = Image.new("RGB", (4000, 2000), "green")
    exif = image.getexif()
    exif[274], exif[315] = 6, "private author"
    image.save(source, exif=exif, comment=b"private comment")
    opened = []
    original = Image.open

    def record(path):
        opened.append(path)
        return original(path)

    monkeypatch.setattr(Image, "open", record)
    with imaging.render_crop(source, {"x": 0, "y": 0, "w": 1, "h": 1}, 500, 1000) as result:
        assert opened == [source]
        assert result.size == (500, 1000)
        assert "exif" not in result.info and "comment" not in result.info


@pytest.mark.parametrize("fmt", ["jpg", "png", "webp"])
def test_preview_matches_export_bytes_and_flattens_transparency(tmp_path, fmt):
    source = tmp_path / "cutout.png"
    cutout = Image.new("RGB", (100, 100), "black")
    cutout.paste("green", (20, 20, 80, 80))
    cutout.save(source, transparency=(0, 0, 0))
    with imaging.render_crop(source, {"x": 0, "y": 0, "w": 1, "h": 1}, 64, 64) as result:
        assert result.getpixel((0, 0)) == (255, 255, 255)
        preview = io.BytesIO()
        imaging.write_export(result, preview, fmt)
        path = imaging.save_export(result, tmp_path / "export", fmt)
        assert preview.getvalue() == path.read_bytes()


@pytest.mark.parametrize("limit", [1, 1 << 20], ids=["disk", "memory"])
def test_ingest_borrowed_upload_matches_disk_input_and_rewinds(tmp_path, limit):
    path = synthetic_photo(tmp_path / "sample.jpg", size=(720, 480))
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    expected = imaging.ingest(path, tmp_path / "disk", "sample")
    with SpooledTemporaryFile(max_size=limit, mode="w+b") as upload:
        upload.write(contents)
        assert imaging.file_sha256(upload) == imaging.file_sha256(path) == digest
        assert upload.tell() == 0
        upload.seek(10)
        result = imaging.ingest(upload, tmp_path / "browser", "sample", sha256=digest)
        assert upload.tell() == 0 and upload.read() == contents
        assert result == expected
    for file in (result["file"], "previews/sample.jpg", "thumbs/sample.jpg"):
        assert (tmp_path / "browser" / file).read_bytes() == (tmp_path / "disk" / file).read_bytes()
    assert not list(tmp_path.rglob("*.upload"))


@pytest.mark.parametrize("data", [b"broken", b"P6\n1 1\n255\n\x00\xff\xff"])
def test_damaged_or_unsupported_upload_leaves_no_original(tmp_path, data):
    upload = io.BytesIO(data)
    with pytest.raises((OSError, ValueError)):
        imaging.ingest(upload, tmp_path, "invalid")
    assert upload.tell() == 0
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_cutout_alpha_compositing_matches_explicit_mask():
    ramp = np.arange(256, dtype=np.uint8)
    rgba = Image.fromarray(np.stack((ramp[::-1], ramp, ramp // 2, ramp), axis=1)[None, ...])
    reference = Image.new("RGB", rgba.size, "white")
    reference.paste(rgba, mask=rgba.getchannel("A"))
    result = imaging._to_rgb(rgba)
    assert result.mode == "RGB" and result.tobytes() == reference.tobytes()


@pytest.mark.parametrize("shape", [(1, 1), (300, 500), (512, 512)])
def test_quality_metrics_match_full_array_reductions(shape):
    gray = np.random.default_rng(42).integers(0, 256, size=shape, dtype=np.uint8)
    photo = Image.fromarray(gray)
    padded = np.pad(gray.astype(np.float32), 1, mode="reflect")
    lap = (-4 * padded[1:-1, 1:-1] + padded[:-2, 1:-1] + padded[2:, 1:-1]
           + padded[1:-1, :-2] + padded[1:-1, 2:])
    assert imaging.laplacian_variance(gray) == float(lap.var())
    metrics = imaging.quality_metrics(photo, photo.size)
    assert metrics["sharpness"] == imaging.sharpness_score(float(lap.var()))
    assert metrics["brightness"] == round(float(gray.mean()) / 255, 3)
    assert metrics["contrast"] == round(float(gray.std()) / 255, 3)
    assert metrics["clipped_dark"] == round(float((gray < 10).mean()), 3)
    assert metrics["clipped_bright"] == round(float((gray > 245).mean()), 3)


def test_batch_decodes_each_distinct_upload_once(studio, tmp_path, monkeypatch):
    from autolora import studio as service

    photo = synthetic_photo(tmp_path / "kettle.jpg", size=(512, 384))
    pid = studio.db.create_project("Kettle", "ohwx_tea", "kettle")["id"]
    decoded = []

    def track(*args, **kwargs):
        decoded.append(kwargs["sha256"])
        return imaging.ingest(*args, **kwargs)

    monkeypatch.setattr(service, "ingest", track)
    files = [(io.BytesIO(photo.read_bytes()), "first.jpg"), (tmp_path / "missing", "missing.jpg"),
             (photo, "copy.jpg"), (io.BytesIO(b"bad"), "bad.jpg"), (io.BytesIO(b"bad"), "bad-copy.jpg")]
    result = studio.import_files(pid, files, defer_finalize=False)
    assert len(decoded) == len(set(decoded)) == 2
    assert result["imported"] == result["duplicates"] == 1
    assert [s["filename"] for s in result["skipped"]] == ["missing.jpg", "bad.jpg", "bad-copy.jpg"]
    assert studio.db.images(pid)[0]["filename"] == "first.jpg"
    assert studio.import_files(pid, [(photo, "later.jpg")], defer_finalize=False)["duplicates"] == 1
    assert len(decoded) == 2


def test_later_import_failure_still_finalizes_committed_photos(studio, tmp_path, monkeypatch):
    pid = studio.db.create_project("Kettle", "ohwx_tea", "kettle")["id"]
    photo = synthetic_photo(tmp_path / "kettle.jpg", size=(512, 384))
    original = studio._commit_import
    scheduled = []

    def fail_later(project_id, staging, images, summary):
        if summary["imported"]:
            raise OSError("disk full")
        original(project_id, staging, images, summary)

    monkeypatch.setattr(studio, "_commit_import", fail_later)
    monkeypatch.setattr(studio, "schedule_finalize", scheduled.append)
    with pytest.raises(OSError, match="disk full"):
        studio.import_files(pid, [(photo, f"photo{i}.jpg") for i in range(17)])
    assert len(studio.db.images(pid)) == 1
    assert scheduled == [pid]
