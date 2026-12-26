"""A downloaded export should work outside the AutoLoRA installation."""
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from conftest import synthetic_photo

from autolora import recipe


@pytest.fixture
def car_project(studio, tmp_path):
    pid = studio.db.create_project("My car", "ohwx_roadster", "car")["id"]
    photo = synthetic_photo(tmp_path / "private-garage-name.jpg", size=(832, 640))
    studio.import_files(pid, [(photo, photo.name)])
    studio.finalize_import(pid)
    item = studio.db.images(pid)[0]
    studio.update_image(pid, item["id"], {"caption": "ohwx_roadster car in a garage."})
    return pid


@pytest.mark.parametrize("fmt,override,expected", [
    ("png", "", recipe.PRESETS["flux"]["path"]),
    ("jpg", "/home/private/models/custom.safetensors", "./base_model.safetensors"),
    ("webp", "C:/Users/private/models/local-sdxl", "./base_model"),
])
def test_zip_runs_from_extracted_directory(studio, ctx, car_project, tmp_path, monkeypatch, fmt, override, expected):
    studio.db.save_settings({"export_format": fmt})
    options = {"model_path": override, "lr": 5e-5, "low_vram": "true", "preset": "flux"}
    studio.db.update_project(car_project, config={"recipe": options})
    local = Path(recipe.export_dataset(studio, ctx, car_project)["directory"])
    original_config = (local / "recipe.json").read_bytes()
    stale = local / f"{local.name}-portable.zip"
    stale.write_bytes(b"older archive with local identifiers")
    (local / "dataset" / ".aitk_size.json").write_text("training cache")
    (local / "dataset" / "unrelated.png").write_bytes(b"unrelated")
    (local / "output").mkdir()
    (local / "output" / "weights.safetensors").write_bytes(b"weights")
    with zipfile.ZipFile(recipe.zip_export(local)) as bundle:
        assert len(bundle.namelist()) == 6
        bundle.extractall(tmp_path / "other machine")
    assert (local / "recipe.json").read_bytes() == original_config
    monkeypatch.chdir(tmp_path / "other machine" / local.name)
    config = yaml.safe_load(Path("recipe.yaml").read_text())
    assert config == json.loads(Path("recipe.json").read_text())
    process = config["config"]["process"][0]
    assert process["model"]["name_or_path"] == expected
    assert process["model"]["low_vram"] is True
    assert process["train"]["lr"] == 5e-5
    assert Path(process["training_folder"]).resolve() == Path.cwd() / "output"
    dataset = Path(process["datasets"][0]["folder_path"]).resolve()
    assert dataset == Path.cwd() / "dataset"
    assert (dataset / f"ohwx_roadster_001.{fmt}").is_file()
    assert (dataset / "ohwx_roadster_001.txt").read_text().strip() == "ohwx_roadster car in a garage."
    for file in ("recipe.json", "recipe.yaml", "README.md", "manifest.json"):
        content = Path(file).read_text()
        assert str(local) not in content and "private" not in content
    for row in json.loads(Path("manifest.json").read_text())["images"]:
        assert not {"image_id", "match_score", "identity_score", "render_key", "source"}.intersection(row)
    readme = Path("README.md").read_text()
    assert './recipe.yaml' in readme and 'output/my_car_lora/' in readme
    assert ("local base model" in readme) == bool(override)


def test_exports_in_one_second_stay_independent(studio, ctx, car_project, monkeypatch):
    monkeypatch.setattr(recipe.time, "strftime", lambda *args: "20260101-123456")
    first = Path(recipe.export_dataset(studio, ctx, car_project)["directory"])
    studio.db.save_settings({"export_format": "jpg"})
    second = Path(recipe.export_dataset(studio, ctx, car_project)["directory"])
    assert first != second
    assert next((first / "dataset").glob("*.png")).is_file()
    assert not list((second / "dataset").glob("*.png"))


def test_preflight_allows_manual_curation(studio, car_project):
    project = studio.db.project(car_project)
    images = studio.db.images(car_project)
    checks = recipe.preflight(project, images)
    assert next(c for c in checks if c["code"] == "identity")["level"] == "info"
    assert all(c["level"] != "error" for c in checks)


@pytest.mark.parametrize("change", [
    {"name": "New name"}, {"class_word": "truck"}, {"config": {"recipe": {"rank": 32}}},
])
def test_fingerprint_covers_job_settings(studio, change):
    original = studio.db.create_project("Roadster", "ohwx_roadster", "car")
    edited = studio.db.update_project(original["id"], **change)
    assert recipe.fingerprint(original, [], "jpg") != recipe.fingerprint(edited, [], "jpg")


def test_non_vehicle_samples_use_product_photography(studio):
    project = studio.db.create_project("Espresso cup", "ohwx_mug", "coffee cup")
    prompts = recipe.default_sample_prompts(project)
    assert all("ohwx_mug coffee cup" in prompt for prompt in prompts)
    assert any("seamless white background" in prompt for prompt in prompts)
    assert all("street" not in prompt for prompt in prompts)


def test_relative_model_is_resolved_before_training_and_removed_from_zip(studio, car_project, ctx, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "private" / "custom"
    folder.mkdir(parents=True)
    studio.db.update_project(car_project, config={"recipe": {"model_path": "private/custom"}})
    local = Path(recipe.export_dataset(studio, ctx, car_project)["directory"])
    job = json.loads((local / "recipe.json").read_text())
    assert job["config"]["process"][0]["model"]["name_or_path"] == str(folder)
    with zipfile.ZipFile(recipe.zip_export(local)) as bundle:
        job = json.loads(bundle.read(local.name + "/recipe.json"))
        assert job["config"]["process"][0]["model"]["name_or_path"] == "./base_model"


def test_unknown_training_gpu_uses_preset_memory_defaults():
    assert recipe.auto_params(20, "zimage:turbo", None)["low_vram"] is True
    assert recipe.auto_params(20, "flux", 16 * 1024)["low_vram"] is True
    assert recipe.auto_params(20, "flux", 32 * 1024)["low_vram"] is False
