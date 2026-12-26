"""Import → selection → framing → captions → export, on the CPU."""
import json
import sys
from pathlib import Path

import pytest
import yaml
from conftest import synthetic_photo
from PIL import Image

from autolora import recipe
from autolora.imaging import dhash, parse_signature, render_crop


def files(folder: Path):
    return [(p, p.name) for p in sorted(folder.iterdir())]


def test_import_dedupes_exact_and_near_duplicates(studio, photos, tmp_path):
    project = studio.db.create_project("Roadster", "ohwx_roadster", "car")
    # Exact copy (same bytes) and a re-saved smaller copy of photo_0.
    (photos / "copy.jpg").write_bytes((photos / "photo_0.jpg").read_bytes())
    Image.open(photos / "photo_0.jpg").resize((600, 800)).save(photos / "resaved.jpg", quality=70)
    summary = studio.import_files(project["id"], files(photos))
    assert summary["imported"] == 5 and summary["duplicates"] == 1
    studio.finalize_import(project["id"])
    images = {i["filename"]: i for i in studio.db.images(project["id"])}
    # Parallel ingestion may keep either byte-identical filename.
    originals = [images[name] for name in ("photo_0.jpg", "copy.jpg") if name in images]
    assert len(originals) == 1
    assert images["resaved.jpg"]["duplicate_of"] == originals[0]["id"]  # larger copy is kept
    assert not images["resaved.jpg"]["included"]
    assert all(i["crop"] for i in images.values())
    assert sum(1 for i in images.values() if i["duplicate_of"]) == 1


def test_unreadable_file_is_reported_not_fatal(studio, photos):
    project = studio.db.create_project("Roadster", "ohwx_roadster")
    (photos / "broken.jpg").write_bytes(b"not an image")
    summary = studio.import_files(project["id"], files(photos))
    assert summary["imported"] == 4
    assert summary["skipped"][0]["filename"] == "broken.jpg"


def test_signature_separates_flat_images():
    a = Image.new("RGB", (100, 100), (10, 10, 10))
    b = Image.new("RGB", (100, 100), (200, 30, 30))
    assert parse_signature(dhash(a))[2] != parse_signature(dhash(b))[2]


def test_exif_orientation_is_respected(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (400, 200), (255, 0, 0))
    exif = image.getexif()
    exif[274] = 6  # rotate 90° CW on display
    image.save(path, exif=exif)
    from autolora.imaging import open_scaled

    upright, full = open_scaled(path)
    assert full == (200, 400) and upright.size == (200, 400)
    crop = render_crop(path, {"x": 0, "y": 0, "w": 1, "h": 1}, 128, 256)
    assert crop.size == (128, 256)


def test_render_crop_tolerates_float_noise(tmp_path):
    path = synthetic_photo(tmp_path / "a.jpg", size=(800, 600))
    crop = render_crop(path, {"x": -1e-17, "y": 0.0, "w": 1.0000000001, "h": 1.0}, 256, 192)
    assert crop.size == (256, 192)


def test_manual_crop_survives_reframing(studio, photos):
    pid = studio.db.create_project("Roadster", "ohwx_roadster")["id"]
    studio.import_files(pid, files(photos))
    studio.finalize_import(pid)
    image = studio.db.images(pid)[0]
    studio.update_image(pid, image["id"], {"crop": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5, "aspect": "1:1"}})
    studio.apply_framing(pid)
    assert studio.db.image(pid, image["id"])["crop_mode"] == "manual"
    studio.set_resolution(pid, 768)
    crop = studio.db.image(pid, image["id"])["crop"]
    assert (crop["tw"], crop["th"]) == (768, 768) and crop["x"] == pytest.approx(0.1, abs=1e-6)
    studio.apply_framing(pid, reset=True)
    assert studio.db.image(pid, image["id"])["crop_mode"] == "auto"


def test_caption_task_with_fake_worker(studio, photos, fake_caption_model, ctx):
    pid = studio.db.create_project("Roadster", "ohwx_roadster", "car")["id"]
    studio.import_files(pid, files(photos))
    studio.finalize_import(pid)
    studio.db.save_settings({"caption_python": sys.executable})
    ids = [i["id"] for i in studio.db.images(pid)]
    preview = studio.captions.run(ctx, pid, ids[:3], preview=True)
    assert len(preview["results"]) == 3
    assert all(not i["caption"] for i in studio.db.images(pid))  # preview never saves
    result = studio.captions.run(ctx, pid, ids, extra="The headlights are on.")
    assert result["captioned"] == len(ids) and result["failed"] == 0
    for image in studio.db.images(pid):
        assert image["caption"].startswith("ohwx_roadster car") and image["caption_status"] == "auto"
    studio.captions.worker.shutdown()


def test_export_writes_pairs_and_runnable_recipe(studio, photos, ctx):
    pid = studio.db.create_project("Roadster", "ohwx_roadster", "car")["id"]
    studio.import_files(pid, files(photos))
    studio.finalize_import(pid)
    for image in studio.db.images(pid):
        studio.update_image(pid, image["id"], {"caption": f"ohwx_roadster car, photo {image['filename']}"})
    result = recipe.export_dataset(studio, ctx, pid)
    root = Path(result["directory"])
    pngs = sorted((root / "dataset").glob("*.png"))
    assert len(pngs) == result["count"] == 4
    for png in pngs:
        crop = Image.open(png).size
        assert crop[0] % 64 == 0 and crop[1] % 64 == 0
        assert png.with_suffix(".txt").read_text().startswith("ohwx_roadster")
    config = json.loads((root / "recipe.json").read_text())
    process = config["config"]["process"][0]
    assert process["datasets"][0]["folder_path"] == str((root / "dataset").resolve())
    assert process["trigger_word"] == "ohwx_roadster"
    yaml_text = (root / "recipe.yaml").read_text()
    assert yaml.safe_load(yaml_text) == config
    archive = recipe.zip_export(root)
    import zipfile

    names = zipfile.ZipFile(archive).namelist()
    assert any(n.endswith("recipe.yaml") for n in names) and sum(n.endswith(".png") for n in names) == 4


def test_preflight_blocks_missing_captions(studio, photos):
    pid = studio.db.create_project("Roadster", "ohwx_roadster")["id"]
    studio.import_files(pid, files(photos))
    checks = recipe.preflight(studio.db.project(pid), studio.db.images(pid))
    assert any(c["level"] == "error" and c["code"] == "captions" for c in checks)


def test_yaml_emitter_round_trips_tricky_strings():
    value = {"a": "yes", "b": "1e-4", "c": "x: y", "d": "", "e": None, "f": [1, 2.5, True], "g": {"h": []},
             "i": [{"prompt": "photo of ohwx, 'quoted' \"double\" #hash"}], "j": "trailing "}
    assert yaml.safe_load(recipe.to_yaml(value)) == value


@pytest.mark.parametrize("preset", ["flux", "sdxl", "zimage:turbo", "qwen_image"])
def test_supported_presets_build_toolkit_recipes(studio, preset):
    project = studio.db.create_project("Roadster", "ohwx_roadster")
    project = studio.db.update_project(project["id"], config={"recipe": {"preset": preset}})
    params = recipe.resolve(project, [], 16384)
    job = recipe.build_job_config(project, params, "dataset", "training")
    process = job["config"]["process"][0]
    assert process["model"]["arch"] == preset
    assert process["model"]["name_or_path"] == recipe.PRESETS[preset]["path"]
    assert process["train"]["diff_output_preservation_class"] == "car"
    assert all("ohwx_roadster car" in sample["prompt"] for sample in process["sample"]["samples"])


def test_masked_library_is_left_intact(tmp_path):
    import sqlite3
    from contextlib import closing

    from autolora.db import Database

    path = tmp_path / "older library #1.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE images(id TEXT, masks TEXT)")
        db.execute("INSERT INTO images VALUES (?, ?)", ("old", "[1,2,3,4]"))
        db.commit()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="--data-dir"):
        Database(path)
    assert path.read_bytes() == before
