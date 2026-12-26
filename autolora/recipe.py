"""Training recipes for Ostris AI Toolkit and dataset export.

Presets mirror AI Toolkit's own model defaults (extensions_built_in/
diffusion_models/ui.tsx), so a handed-off job opens in its editor exactly as
if it had been configured there.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from .captions.prompts import subject_name
from .db import DEFAULT_PROJECT_CONFIG, new_id, validate_object_type
from .framing import RESOLUTIONS
from .imaging import file_sha256, render_crop, save_export

PRESETS: dict[str, dict] = {
    "flux": {"label": "FLUX.1 (dev)", "family": "Flux", "arch": "flux", "path": "black-forest-labs/FLUX.1-dev",
             "params_b": 12, "vram_gb": 16, "gated": True,
             "model": {"quantize": True, "quantize_te": True, "qtype": "qfloat8", "qtype_te": "qfloat8"},
             "train": {}, "sample": {"guidance_scale": 4, "sample_steps": 25},
             "notes": "Photoreal base model. Accept the license on Hugging Face before training."},
    "zimage:turbo": {"label": "Z-Image Turbo", "family": "Z-Image", "arch": "zimage:turbo",
                     "path": "Tongyi-MAI/Z-Image-Turbo", "params_b": 6, "vram_gb": 12, "gated": False,
                     "model": {"quantize": True, "quantize_te": True, "qtype": "qfloat8", "qtype_te": "qfloat8",
                               "low_vram": True,
                               "assistant_lora_path": "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors"},
                     "train": {"timestep_type": "weighted", "unload_text_encoder": False},
                     "sample": {"guidance_scale": 1, "sample_steps": 9},
                     "notes": "6B model with Ostris’ training adapter."},
    "qwen_image": {"label": "Qwen-Image", "family": "Qwen-Image", "arch": "qwen_image", "path": "Qwen/Qwen-Image",
                   "params_b": 20, "vram_gb": 24, "gated": False,
                   "model": {"quantize": True, "quantize_te": True, "qtype": "qfloat8", "qtype_te": "qfloat8", "low_vram": True},
                   "train": {"timestep_type": "weighted"}, "sample": {"guidance_scale": 4, "sample_steps": 25},
                   "notes": "20B model; 24 GB+ recommended even when quantized."},
    "sdxl": {"label": "SDXL 1.0", "family": "SDXL", "arch": "sdxl", "path": "stabilityai/stable-diffusion-xl-base-1.0",
             "params_b": 3.5, "vram_gb": 10, "gated": False,
             "model": {"quantize": False, "quantize_te": False},
             "train": {"noise_scheduler": "ddpm"}, "sample": {"sampler": "ddpm", "guidance_scale": 6, "sample_steps": 30},
             "notes": "Supports local SDXL checkpoints through the model path override."},
}


def slugify(value: str, fallback="item") -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", value or "").strip("_").lower()
    return text[:40] or fallback


def validate_options(options: dict):
    """Keep invalid edits out of the stored job. Zero selects an automatic value."""
    ranges = {"steps": (0, 20000), "save_every": (0, 20000), "sample_every": (0, 20000),
              "caption_dropout": (0, 0.5), "lr": (0, 1)}
    choices = {"preset": tuple(PRESETS), "optimizer": ("adamw", "adamw8bit"),
               "rank": (8, 16, 32, 64), "batch_size": (1, 2, 4),
               "low_vram": ("auto", "true", "false", True, False), "multires": (True, False)}
    for key, value in options.items():
        if key in ranges:
            low, high = ranges[key]
            if (type(value) not in (int, float) or not low <= value <= high
                    or (key not in ("lr", "caption_dropout") and type(value) is not int)):
                raise ValueError(f"{key} must be between {low} and {high}.")
        if key in choices and not any(type(value) is type(v) and value == v for v in choices[key]):
            raise ValueError(f"Unsupported training option for {key}.")
        if key in ("name", "model_path") and not isinstance(value, str):
            raise ValueError(f"{key} must be text.")
        if key == "sample_prompts" and (not isinstance(value, list) or not all(isinstance(v, str) for v in value)):
            raise ValueError("Sample prompts must be a list of strings.")


def auto_params(count: int, preset_key: str, gpu_vram_mb: int | None, *, batch_size=1, steps=0) -> dict:
    """Sensible starting points; every value stays editable."""
    # Keep roughly the same number of image presentations when increasing
    # batch size. A step is one optimizer update, not one training image.
    limit = 3000 if preset_key == "zimage:turbo" else 4000
    presentations = min(limit, max(1000, round(count * 110 / 100) * 100))
    auto_steps = math.ceil(presentations / batch_size)
    # Aim for 4–8 comparable checkpoints, even for a short manual run.
    run_steps = steps or auto_steps
    interval = min(500, run_steps // 200 * 50) if run_steps >= 200 else max(1, run_steps // 2)
    # CPU-only preparation tells us nothing about the eventual training GPU.
    low_vram = gpu_vram_mb < 24 * 1024 if gpu_vram_mb else PRESETS[preset_key]["model"].get("low_vram", False)
    return {"steps": auto_steps, "save_every": interval, "sample_every": interval, "lr": 1e-4, "low_vram": low_vram}


def default_sample_prompts(project: dict) -> list[str]:
    subject = subject_name(project)
    road_vehicle = re.search(r"\b(car|roadster|truck|van|suv|motorcycle|bike|bicycle|scooter|vehicle)$",
                             project["class_word"], re.I)
    if road_vehicle:
        prompts = [f"a photo of {subject} on a city street at night, neon reflections",
                   f"{subject} in a snowy landscape, overcast daylight, side view"]
    else:
        prompts = [f"a product photo of {subject}, centered on a seamless white background",
                   f"{subject} in soft window light, side view, blurred background"]
    prompts.extend([f"a detail photo of {subject}, soft studio lighting, dark background",
                    f"a wide shot of {subject} at golden hour, three-quarter front view"])
    return prompts


def resolve(project: dict, images: list[dict], gpu_vram_mb: int | None) -> dict:
    """Merge user choices with automatic defaults into concrete parameters."""
    options = project["config"]["recipe"]
    preset_key = options.get("preset")
    if preset_key not in PRESETS:
        preset_key = DEFAULT_PROJECT_CONFIG["recipe"]["preset"]
    included = [i for i in images if i["included"]]
    batch_size = int(options.get("batch_size") or 1)
    auto = auto_params(len(included), preset_key, gpu_vram_mb, batch_size=batch_size, steps=options.get("steps"))
    resolution = int(project["config"]["resolution"])
    resolutions = [r for r in RESOLUTIONS if r <= resolution][-3:] if options.get("multires") else [resolution]
    # A square preview can clip long or tall products even when all training
    # crops have room. Compare checkpoints at the most common training size.
    sizes = Counter((i["crop"]["tw"], i["crop"]["th"]) for i in included if i.get("crop"))
    sample_size = sizes.most_common(1)[0][0] if sizes else (resolution, resolution)
    low_vram = options.get("low_vram")
    if isinstance(low_vram, str):
        low_vram = {"true": True, "false": False}.get(low_vram.lower())
    name = slugify(options.get("name") or f"{project['name']}_lora")
    return {
        "preset": preset_key, "name": name,
        "steps": int(options.get("steps") or auto["steps"]),
        "rank": int(options.get("rank") or 16),
        "lr": float(options.get("lr") or auto["lr"]),
        "batch_size": batch_size,
        "save_every": int(options.get("save_every") or auto["save_every"]),
        "sample_every": int(options.get("sample_every") or auto["sample_every"]),
        "resolutions": resolutions or [resolution],
        "optimizer": options.get("optimizer") or "adamw8bit",
        "caption_dropout": float(options.get("caption_dropout") if options.get("caption_dropout") is not None else 0.05),
        "low_vram": auto["low_vram"] if low_vram is None else bool(low_vram),
        "model_path": (options.get("model_path") or "").strip(),
        "sample_size": sample_size,
        "sample_prompts": [p for p in (options.get("sample_prompts") or []) if p.strip()]
        or default_sample_prompts(project),
        "auto": auto,
    }


def build_job_config(project: dict, params: dict, dataset_path: str, training_folder: str) -> dict:
    """An AI Toolkit job (same shape the Toolkit UI saves)."""
    preset = PRESETS[params["preset"]]
    model_path = params["model_path"] or preset["path"]
    if params["model_path"] and os.path.exists(os.path.expanduser(model_path)):
        # A relative path on the preparation machine can look like a Hub ID.
        model_path = str(Path(model_path).expanduser().resolve())
    model = {"name_or_path": model_path, "arch": preset["arch"],
             "quantize": False, "quantize_te": False, "model_kwargs": {}}
    model.update(copy.deepcopy(preset["model"]))
    model["low_vram"] = params["low_vram"]
    train = {"batch_size": params["batch_size"], "bypass_guidance_embedding": False, "steps": params["steps"],
             "gradient_accumulation": 1, "train_unet": True, "train_text_encoder": False,
             "gradient_checkpointing": True, "noise_scheduler": "flowmatch", "optimizer": params["optimizer"],
             "timestep_type": "sigmoid", "content_or_style": "balanced",
             "optimizer_params": {"weight_decay": 1e-4}, "unload_text_encoder": False,
             # Toolkit can unload the frozen text encoder after caching
             # caption and sample embeddings. Trade disk space for VRAM.
             "cache_text_embeddings": params["low_vram"], "lr": params["lr"],
             "ema_config": {"use_ema": False, "ema_decay": 0.99}, "skip_first_sample": False,
             "force_first_sample": False, "disable_sampling": False, "dtype": "bf16",
             "diff_output_preservation": False, "diff_output_preservation_multiplier": 1.0,
             "diff_output_preservation_class": project["class_word"], "loss_type": "mse"}
    train.update(preset["train"])
    width, height = params.get("sample_size", (max(params["resolutions"]),) * 2)
    sample = {"sampler": "flowmatch", "sample_every": params["sample_every"], "width": width, "height": height,
              "samples": [{"prompt": p} for p in params["sample_prompts"]], "neg": "", "seed": 42,
              "walk_seed": True, "guidance_scale": 4, "sample_steps": 25}
    sample.update(preset["sample"])
    process = {
        "type": "diffusion_trainer", "training_folder": training_folder, "device": "cuda",
        "trigger_word": project["trigger"], "performance_log_every": 10,
        "network": {"type": "lora", "linear": params["rank"], "linear_alpha": params["rank"],
                    "network_kwargs": {"ignore_if_contains": []}},
        "save": {"dtype": "bf16", "save_every": params["save_every"], "max_step_saves_to_keep": 4,
                 "save_format": "diffusers", "push_to_hub": False},
        "datasets": [{"folder_path": dataset_path, "mask_path": None, "mask_min_value": 0.1, "default_caption": "",
                      "caption_ext": "txt", "caption_dropout_rate": params["caption_dropout"],
                      "cache_latents_to_disk": True, "is_reg": False, "network_weight": 1,
                      "resolution": params["resolutions"], "controls": [], "shrink_video_to_frames": True,
                      "num_frames": 1, "flip_x": False, "flip_y": False, "num_repeats": 1}],
        "train": train, "logging": {"log_every": 1, "use_ui_logger": True}, "model": model, "sample": sample,
    }
    return {"job": "extension", "config": {"name": params["name"], "process": [process]},
            "meta": {"name": "[name]", "version": "1.0", "created_by": "AutoLoRA Studio",
                     "autolora_project": project["id"]}}


# --- YAML -------------------------------------------------------------------------

_PLAIN = re.compile(r"^[A-Za-z_/][\w./:\- ]*$")
_RESERVED = {"true", "false", "null", "yes", "no", "on", "off", "~", ""}


def _scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        # YAML 1.1 readers treat e.g. 5e-05 as a string without a decimal point.
        return re.sub(r"^(-?\d+)e", r"\1.0e", repr(value))
    if isinstance(value, int):
        return str(value)
    text = str(value)
    if _PLAIN.fullmatch(text) and text.lower() not in _RESERVED and not text.endswith((" ", ":")) and ": " not in text:
        return text
    return json.dumps(text, ensure_ascii=False)


def to_yaml(value, indent=0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return pad + "{}\n"
        out = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                out.append(f"{pad}{key}:\n{to_yaml(item, indent + 1)}")
            else:
                out.append(f"{pad}{key}: {_inline(item)}\n")
        return "".join(out)
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict) and item:
                body = to_yaml(item, indent + 1)
                out.append(f"{pad}- {body.lstrip()}")
            else:
                out.append(f"{pad}- {_inline(item)}\n")
        return "".join(out)
    return pad + _scalar(value) + "\n"


def _inline(value) -> str:
    if isinstance(value, dict):
        return "{}" if not value else json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    return _scalar(value)


# --- preflight -----------------------------------------------------------------------

CHECK_COLUMNS = ("id", "included", "caption", "reviewed", "crop", "quality", "duplicate_of")


@lru_cache(maxsize=64)
def _caption_patterns(trigger: str, object_type: str):
    return (re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)"),
            re.compile(r"(?<!\w)" + re.escape(object_type) + r"(?!\w)", re.I))


def caption_issues(project: dict, caption: str) -> list[str]:
    """Check actual words, so 'car' in 'ohwx_car' or 'cart' doesn't count."""
    if not caption.strip():
        return ["captions"]
    # Toolkit injects the trigger case-sensitively. Don't count part of the
    # trigger itself toward the class phrase (e.g. ohwx-coffee-cup).
    trigger, object_type = _caption_patterns(project["trigger"], project["class_word"])
    remainder, instances = trigger.subn(" ", caption.replace("[trigger]", project["trigger"]))
    issues = [] if instances else ["trigger"]
    if not object_type.search(remainder):
        issues.append("class_word")
    return issues


def preflight(project: dict, images: list[dict]) -> list[dict]:
    included = [i for i in images if i["included"]]
    checks = []

    def add(level, text, code, ids=None):
        check = {"level": level, "text": text, "code": code}
        if ids:
            check["image_ids"] = ids
        checks.append(check)

    try:
        validate_object_type(project["class_word"])
    except ValueError as error:
        add("error", f"{error} Update the object type in project settings.", "object_type")
    count = len(included)
    if count == 0:
        add("error", "Include at least one photo before exporting.", "empty")
        return checks
    if count < 8:
        add("warn", f"Small dataset ({count}). Aim for 15–40 photos with different angles and lighting.", "few")
    elif count > 150:
        add("info", f"{count} photos. Check for repeats or increase training steps.", "many")

    issues = defaultdict(list)
    captions = defaultdict(list)
    duplicate_groups = defaultdict(list)
    for image in included:
        iid, caption = image["id"], image["caption"].strip()
        for issue in caption_issues(project, caption):
            issues[issue].append(iid)
        if caption:
            captions[caption.casefold()].append(iid)
            if not image["reviewed"]:
                issues["review"].append(iid)
        crop = image.get("crop")
        if not crop:
            issues["frames"].append(iid)
        else:
            if crop.get("subject_clipped"):
                issues["subject_clipped"].append(iid)
            if crop.get("upscale", 1) > 1.5:
                issues["upscale"].append(iid)
        if (image.get("quality") or {}).get("flags"):
            issues["quality"].append(iid)
        duplicate_groups[image.get("duplicate_of") or iid].append(iid)

    if ids := issues["captions"]:
        add("error", f"Missing captions on {len(ids)} of {count} photos.", "captions", ids)
    if ids := issues["frames"]:
        add("error", f"Missing crops on {len(ids)} of {count} photos.", "frames", ids)
    if ids := issues["trigger"]:
        add("warn", f"Missing exact trigger “{project['trigger']}” in {len(ids)} of {count} captions.", "trigger", ids)
    if ids := issues["class_word"]:
        add("warn", f"Missing object type “{project['class_word']}” in {len(ids)} of {count} captions.", "class_word", ids)
    if captions:
        repeated = max(captions.values(), key=len)
        if len(repeated) >= 3 and len(repeated) * 2 >= count:
            add("warn", f"{len(repeated)} photos share a caption. Describe what changes between shots.",
                "variety", repeated)
    if ids := issues["subject_clipped"]:
        add("warn", f"The item may be cut off in {len(ids)} of {count} crops. Check the framing.",
            "subject_clipped", ids)
    if ids := issues["upscale"]:
        add("warn", f"{len(ids)} of {count} crops enlarge the source by over 1.5×. Try a lower resolution.",
            "upscale", ids)
    duplicates = [iid for group in duplicate_groups.values() if len(group) > 1 for iid in group]
    if duplicates:
        add("warn", f"{len(duplicates)} photos look alike. Keep the sharpest shot of each view.",
            "duplicates", duplicates)
    if ids := issues["quality"]:
        add("info", f"Review quality flags on {len(ids)} of {count} photos.", "quality", ids)
    if ids := issues["review"]:
        add("info", f"Review {len(ids)} of {count} captions.", "review", ids)
    if not project["config"]["identity"]["reference_images"]:
        add("info", "Check that every included photo shows the same item.", "identity")
    if not any(c["level"] in ("error", "warn") for c in checks):
        add("ok", f"{count} photos, all captioned and ready to train.", "ready")
    return checks


def fingerprint(project: dict, images: list[dict], fmt: str, params: dict | None = None) -> str:
    """Include effective settings when automatic values depend on hardware."""
    included = [i for i in images if i["included"]]
    if params is None:
        params = resolve(project, included, None)
    payload = {"version": 2, "name": project["name"], "class_word": project["class_word"],
               "trigger": project["trigger"], "fmt": fmt, "res": project["config"]["resolution"],
               "recipe": {k: v for k, v in params.items() if k != "auto"},
               "items": [[i["id"], i["file"], i["crop"], i["caption"]] for i in included]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# --- export ------------------------------------------------------------------------------

def _readme(config: dict, manifest: dict, *, local_override: bool = False) -> str:
    name = config["config"]["name"]
    process = config["config"]["process"][0]
    model = process["model"]["name_or_path"]
    subject = subject_name(manifest)
    model_note = ""
    if local_override:
        model_note = (f"This project used a local base model. Copy it to `{model}` beside the recipe "
                      "or edit `model.name_or_path` in the recipe before training.\n\n")
    elif model == PRESETS["flux"]["path"]:
        model_note = ("[Request access to FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) "
                      "and sign in with `hf auth login` on the training machine first.\n\n")
    return f"""# {name}

AutoLoRA Studio prepared {manifest["count"]} image and caption pairs in `dataset/` for **{subject}**.

* Base model `{model}`
* {process["train"]["steps"]} steps, rank {process["network"]["linear"]}, learning rate {process["train"]["lr"]}

## Train with Ostris AI Toolkit

{model_note}1. [Install AI Toolkit](https://github.com/ostris/ai-toolkit#readme) on a machine with a compatible NVIDIA GPU and activate its Python environment.
2. Open a terminal in this folder, alongside `recipe.yaml` and `dataset/`. If you downloaded a ZIP, extract it first.
3. Replace the example path with your AI Toolkit installation and run

```bash
python "/path/to/ai-toolkit/run.py" ./recipe.yaml
```

The first run may download model weights. Look for `.safetensors` checkpoints
and samples under `output/{name}/`. Load a checkpoint as a LoRA with the
same base model and try `a photo of {subject} in soft natural light`.

## What's included

`recipe.json` contains the same job as `recipe.yaml`. Use one or the other.
`manifest.json` records the crop and caption for each photo. Review the
photos, captions and project details before sharing this folder.
"""


_IMAGE_NAME = re.compile(r"[a-z0-9_]+\.(png|jpg|webp)")


def dataset_pairs(directory: Path, manifest: dict):
    """Enumerate only the selected export's complete pairs for ZIP and Toolkit."""
    validate_object_type(manifest.get("class_word"))
    dataset = directory / "dataset"
    if not manifest["images"] or manifest["count"] != len(manifest["images"]):
        raise ValueError("The image count has changed. Export the dataset again.")
    seen = set()
    for row in manifest["images"]:
        filename = row["file"]
        if not _IMAGE_NAME.fullmatch(filename) or filename in seen:
            raise ValueError("Invalid filename in the manifest. Export the dataset again.")
        seen.add(filename)
        image = dataset / filename
        caption = image.with_suffix(".txt")
        for path in (image, caption):
            if dataset.is_symlink() or path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or invalid {path.name}. Export the dataset again.")
        yield image, caption


def _previous_renders(db, project_id: str) -> dict:
    """An absent or outdated export is a cache miss, never a dependency."""
    previous = db.one("SELECT directory FROM exports WHERE project_id=? ORDER BY created_at DESC LIMIT 1",
                      (project_id,))
    if not previous:
        return {}
    directory = Path(previous["directory"])
    if directory.is_symlink() or (directory / "dataset").is_symlink():
        return {}
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        return {row["render_key"]: (directory / "dataset" / row["file"], row["sha256"])
                for row in manifest["images"] if _IMAGE_NAME.fullmatch(row["file"])}
    except (KeyError, TypeError, OSError, ValueError):
        return {}


def _reuse_render(cached, destination: Path) -> bool:
    if not cached:
        return False
    previous, digest = cached
    try:
        if previous.is_symlink() or not previous.is_file():
            return False
        # Keep versions independent even if another app edits one in place.
        shutil.copyfile(previous, destination)
        if file_sha256(destination) == digest:
            return True
    except OSError:
        pass
    destination.unlink(missing_ok=True)
    return False


def _render_dataset(ctx, project_dir, dataset, base, images, fmt, previous):
    ctx.update(progress=0, total=len(images), message="Preparing training images", force=True)

    def render(args):
        index, image = args
        ctx.check()
        stem = f"{base}_{index:03d}"
        crop = image["crop"]
        source = project_dir / image["file"]
        # Caption, job name and position can all change without affecting pixels.
        key = [1, image["sha256"], source.stat().st_mtime_ns, crop, fmt]
        render_key = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        path = dataset / f"{stem}.{fmt}"
        cached = previous.get(render_key)
        reused = _reuse_render(cached, path)
        if not reused:
            with render_crop(source, crop, crop["tw"], crop["th"]) as picture:
                save_export(picture, dataset / stem, fmt)
        caption = image["caption"].strip()
        path.with_suffix(".txt").write_text(caption + "\n", encoding="utf-8")
        return {"file": path.name, "caption": caption, "image_id": image["id"],
                "source": image["filename"], "width": crop["tw"], "height": crop["th"],
                "crop": {k: crop[k] for k in ("x", "y", "w", "h")},
                "render_key": render_key, "sha256": cached[1] if reused else file_sha256(path),
                "match_score": image.get("identity_score")}, reused

    workers = max(1, min(8, (os.cpu_count() or 4) // 2))
    manifest, reused = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, hit in pool.map(render, enumerate(images, start=1)):
            ctx.check()
            manifest.append(row)
            reused += hit
            ctx.update(progress=len(manifest), message=f"Prepared {len(manifest)} of {len(images)}")
    return manifest, reused


def export_dataset(app, ctx, project_id: str) -> dict:
    db = app.db
    with db.tx():
        project = db.project(project_id)
        images = db.images(project_id, columns=CHECK_COLUMNS + ("file", "filename", "sha256", "identity_score"),
                           included_only=True)
        fmt = db.settings()["export_format"]
    errors = [c for c in preflight(project, images) if c["level"] == "error"]
    if errors:
        raise ValueError(errors[0]["text"])
    params = resolve(project, images, app.gpu_vram_mb())
    stamp = time.strftime("%Y%m%d-%H%M%S")
    export_id = new_id()
    name = f"{params['name']}_{stamp}_{export_id[:8]}"
    project_dir = app.project_dir(project_id)
    root = project_dir / "exports" / name
    dataset = root / "dataset"
    base = slugify(project["trigger"], "img")
    with ExitStack() as cleanup:
        root.mkdir()
        cleanup.callback(shutil.rmtree, root, ignore_errors=True)
        dataset.mkdir()
        manifest, reused = _render_dataset(ctx, project_dir, dataset, base, images, fmt,
                                           _previous_renders(db, project_id))
        buckets = Counter(f"{row['width']}×{row['height']}" for row in manifest)
        config = build_job_config(project, params, str(dataset.resolve()), str((root / "output").resolve()))
        (root / "recipe.yaml").write_text("# AI Toolkit job — generated by AutoLoRA Studio\n" + to_yaml(config),
                                          encoding="utf-8")
        (root / "recipe.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        metadata = {
            "project": project["name"], "trigger": project["trigger"], "class_word": project["class_word"],
            "created_at": stamp, "format": fmt, "count": len(manifest), "buckets": buckets,
            "images": manifest}
        (root / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        (root / "README.md").write_text(_readme(config, metadata), encoding="utf-8")
        preset = PRESETS[params["preset"]]
        summary = {"count": len(manifest), "buckets": buckets, "preset": params["preset"],
                   "preset_label": preset["label"], "steps": params["steps"], "rank": params["rank"],
                   "format": fmt, "reused": reused, "bytes": sum(p.stat().st_size for p in dataset.iterdir())}
        ctx.check()
        with db.tx() as conn:
            conn.execute("INSERT INTO exports VALUES (?,?,?,?,?,?,?,?)",
                         (export_id, project_id, name, time.time(), fingerprint(project, images, fmt, params),
                          str(root), json.dumps(summary), None))
        cleanup.pop_all()
    ctx.update(message=f"Exported {len(manifest)} images", force=True)
    return {"export_id": export_id, "name": name, "directory": str(root), **summary}


def zip_export(directory: Path) -> Path:
    """Package a movable copy while keeping the local recipes runnable in place."""
    # Never return a previous release's cached archive with local metadata.
    archive = directory / f"{directory.name}-portable-v2.zip"
    if archive.is_file() and not archive.is_symlink():
        return archive
    config = json.loads((directory / "recipe.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    process = config["config"]["process"][0]
    process["datasets"][0]["folder_path"] = "./dataset"
    process["training_folder"] = "./output"
    model = process["model"]["name_or_path"]
    # Keep Hugging Face IDs. A local checkpoint is not bundled and its path
    # can include personal details such as the owner's home directory.
    suffix = Path(model).suffix.lower()
    checkpoint = suffix in (".safetensors", ".ckpt")
    local_override = checkpoint or not re.fullmatch(r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?", model)
    if local_override:
        process["model"]["name_or_path"] = "./base_model" + (suffix if checkpoint else "")

    # Only include the exported pairs, even if Toolkit generated caches and
    # logs in this directory before the first download.
    partial = archive.with_suffix(f".{new_id()}.part")
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            prefix = directory.name + "/"
            # Explicit public fields keep new local diagnostics out of portable files.
            fields = ("file", "caption", "width", "height", "crop", "sha256")
            manifest["images"] = [{k: image[k] for k in fields if k in image} for image in manifest["images"]]
            for pair in dataset_pairs(directory, manifest):
                for path in pair:
                    compression = zipfile.ZIP_DEFLATED if path.suffix == ".txt" else zipfile.ZIP_STORED
                    bundle.write(path, prefix + "dataset/" + path.name, compress_type=compression)
            bundle.writestr(prefix + "recipe.yaml", to_yaml(config))
            bundle.writestr(prefix + "recipe.json", json.dumps(config, indent=2))
            bundle.writestr(prefix + "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
            bundle.writestr(prefix + "README.md", _readme(config, manifest, local_override=local_override))
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive


def subject_match_share(project: dict, images: list[dict]) -> float | None:
    """Share of included images matching the selected subject at the current threshold."""
    identity = project["config"]["identity"]
    included = [i for i in images if i["included"]]
    if not identity["reference_images"] or not included:
        return None
    threshold = float(identity["threshold"])
    return sum(1 for i in included if (i.get("identity_score") or 0) >= threshold) / len(included)


def estimate_minutes(params: dict) -> int:
    """Very rough wall-clock guide for a 16–24 GB consumer GPU."""
    seconds_per_step = {"sdxl": 0.7, "zimage:turbo": 1.4}.get(params["preset"], 2.6)
    seconds_per_step *= max(1, params["batch_size"]) * (max(params["resolutions"]) / 1024) ** 2
    if params.get("low_vram"):
        seconds_per_step *= 1.25
    return math.ceil(params["steps"] * seconds_per_step / 60)
