"""HTTP API and static UI. Bound to loopback; see cli.py."""
from __future__ import annotations

import asyncio
import io
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__, framing, imaging, models, recipe, schemas, toolkit
from .captions.service import openai_models
from .config import data_dir, static_dir
from .db import DEFAULT_PROJECT_CONFIG, safe_id
from .events import bus
from .studio import Studio

LOOPBACK = {"127.0.0.1", "localhost", "[::1]", "::1"}
IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}

studio: Studio | None = None


@asynccontextmanager
async def lifespan(_app):
    global studio
    studio = Studio(data_dir())
    _app.state.project_requests = Counter()
    _app.state.deleting_projects = set()
    yield
    studio.close()


app = FastAPI(title="AutoLoRA Studio", version=__version__, lifespan=lifespan, docs_url="/api/docs")


def S() -> Studio:
    assert studio is not None
    return studio


def _hostname(value: str) -> str:
    value = (value or "").strip().lower()
    if value.startswith("["):
        return value[: value.find("]") + 1]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Reject DNS-rebinding hosts and cross-site writes: the API can read local
    folders and start local processes, so only this machine's pages may use it."""
    host = _hostname(request.headers.get("host", ""))
    if host not in LOOPBACK and os.environ.get("AUTOLORA_ALLOW_HOST") != host:
        return JSONResponse({"detail": "AutoLoRA only accepts local connections."}, status_code=403)
    if request.url.path.startswith("/api/") and request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return JSONResponse({"detail": "Use the local AutoLoRA page."}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin.lower() != f"{request.url.scheme}://{request.headers['host'].lower()}":
            return JSONResponse({"detail": "Cross-site request blocked."}, status_code=403)
    response = await _project_request(request, call_next)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


async def _project_request(request, call_next):
    prefix = "/api/projects/"
    if request.url.path.startswith(prefix):
        project_id, _, subpath = request.url.path[len(prefix):].partition("/")
        if project_id:
            deleting = request.method == "DELETE" and not subpath
            active = request.app.state.project_requests
            pending = request.app.state.deleting_projects
            if project_id in pending or (deleting and active[project_id]):
                return JSONResponse({"detail": "Wait for project activity to finish, then try again."},
                                    status_code=409)
            if deleting:
                pending.add(project_id)
            else:
                active[project_id] += 1
            try:
                return await call_next(request)
            finally:
                if deleting:
                    pending.remove(project_id)
                else:
                    active[project_id] -= 1
                    if not active[project_id]:
                        del active[project_id]
    return await call_next(request)


@app.exception_handler(ValueError)
async def value_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(KeyError)
async def key_error(_request, exc):
    return JSONResponse({"detail": str(exc.args[0]) if exc.args else "Not found."}, status_code=404)


@app.exception_handler(toolkit.ToolkitError)
async def toolkit_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=502)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request, exc):
    # Avoid echoing request bodies, which may contain a server key.
    errors = [f"{'.'.join(map(str, e['loc'][1:])) or 'Request'}: {e['msg']}" for e in exc.errors()[:5]]
    return JSONResponse({"detail": " · ".join(errors)}, status_code=400)


# --- system ------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"app": "autolora", "version": __version__, "workflow": "objects"}


@app.get("/api/system")
def system():
    s = S()
    settings = s.db.settings()
    return {"version": __version__, "data_dir": str(s.data_dir), "hardware": s.hardware(),
            "subjects_ready": models.subject_models_installed(s.data_dir),
            "caption": s.captions.status(),
            "toolkit": toolkit.status(settings), "settings": s.db.public_settings(),
            "presets": [{"key": k, **{f: v[f] for f in ("label", "family", "params_b", "vram_gb", "gated", "notes")}}
                        for k, v in recipe.PRESETS.items()],
            "aspects": list(framing.ASPECTS), "resolutions": list(framing.RESOLUTIONS),
            "tasks": s.tasks.active()}


@app.put("/api/settings")
def save_settings(values: dict):
    if values.get("caption_model"):
        models.slug(str(values["caption_model"]))
    return S().db.save_settings(values)


@app.get("/api/events")
async def events(request: Request):
    queue = bus.subscribe()

    async def stream():
        try:
            hello = {"type": "hello", "tasks": S().tasks.active(), "worker": S().captions.worker.status()}
            yield f"data: {json.dumps(hello, default=str)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15)
                    if message is None:
                        return
                    yield f"data: {message}\n\n"
                except TimeoutError:
                    yield ": ping\n\n"
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/tasks")
def tasks(project: str | None = None):
    return S().tasks.recent(project)


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: str):
    return {"cancelled": S().tasks.cancel(safe_id(task_id))}


@app.get("/api/fs")
def browse(path: str = ""):
    """Folder picker for importing from disk (directories + image counts)."""
    target = Path(path).expanduser() if path else Path.home()
    if not target.is_dir():
        raise ValueError(f"Not a folder: {target}")
    folders, images = [], 0
    try:
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                folders.append(entry.name)
            elif entry.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".heif", ".bmp", ".tif", ".tiff", ".jfif", ".gif"):
                images += 1
    except PermissionError:
        raise ValueError(f"No permission to read {target}") from None
    return {"path": str(target.resolve()), "parent": str(target.resolve().parent), "folders": folders[:500],
            "images": images}


# --- models ------------------------------------------------------------------------------

@app.get("/api/models")
def list_models():
    return models.catalog(S().data_dir, S().db.settings())


@app.post("/api/models/download")
def download_model(data: schemas.Download):
    s = S()
    model_id = data.id
    if model_id == "subject":
        return s.tasks.submit("download", lambda ctx: models.download_subject_models(s.data_dir, ctx),
                              label="Download object matching models", project_id="subject")
    if not model_id:
        raise ValueError("Choose a model to download.")
    models.slug(model_id)
    return s.tasks.submit("download", lambda ctx: models.download_caption_model(s.data_dir, model_id, ctx),
                          label=f"Download {model_id.split('/')[-1]}", project_id=model_id)


@app.delete("/api/models")
def delete_model(id: str):
    s = S()
    settings = s.db.settings()
    if s.tasks.active(id):
        raise HTTPException(409, "Pause the download before deleting this model.")
    if s.captions.worker.model_key and models.slug(id) in s.captions.worker.model_key[1]:
        s.captions.worker.shutdown()
    return {"deleted": models.delete_caption_model(s.data_dir, id), "catalog": models.catalog(s.data_dir, settings)}


@app.get("/api/caption/status")
def caption_status():
    return S().captions.status()


@app.post("/api/caption/unload")
def caption_unload():
    S().captions.worker.shutdown()
    return S().captions.status()


@app.post("/api/caption/endpoint-models")
def endpoint_models():
    settings = S().db.settings()
    target = settings["openai_url"]
    try:
        return {"models": openai_models(target, settings.get("openai_api_key", ""))}
    except httpx.ConnectError:
        raise ValueError(f"Nothing is listening at {target}. Start Ollama, LM Studio or your server first.") from None
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not list models at {target}: {exc}") from None


# --- projects -------------------------------------------------------------------------------

@app.get("/api/projects")
def projects():
    return S().db.projects()


@app.post("/api/projects")
def create_project(data: schemas.NewProject):
    preset = data.preset
    if preset is not None:
        recipe.validate_options({"preset": preset})
    project = S().db.create_project(data.name, data.trigger, data.class_word)
    if preset is not None:
        project = S().db.update_project(project["id"], config={"recipe": {"preset": preset}})
    S().project_dir(project["id"])
    return project


@app.post("/api/examples/car")
def car_example():
    return S().example_project(STATIC / "example")


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    s = S()
    project = s.db.project(project_id)
    # The image rows already contain JSON primitives. Encode in this worker
    # instead of asking FastAPI to recursively walk every field a second time.
    return JSONResponse({"project": project, "images": s.browser_images(project_id),
                         "tasks": s.tasks.active(project_id), "exports": s.db.exports(project_id)})


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, data: schemas.ProjectEdit):
    s = S()
    config = data.config
    if not isinstance(config, dict) or set(config) - {"caption", "recipe", "resolution"}:
        raise ValueError("Project config supports caption, recipe and resolution.")
    editable = {}
    for key in ("caption", "recipe"):
        if key in config:
            options = config[key]
            if not isinstance(options, dict) or set(options) - DEFAULT_PROJECT_CONFIG[key].keys():
                raise ValueError(f"Unknown or invalid {key} options.")
            editable[key] = options
    if "guidance" in editable.get("caption", {}) and not isinstance(editable["caption"]["guidance"], str):
        raise ValueError("Caption guidance must be text.")
    resolution = config.get("resolution")
    if "resolution" in config and resolution not in framing.RESOLUTIONS:
        raise ValueError(f"Resolution must be one of {framing.RESOLUTIONS}.")
    if "recipe" in editable:
        recipe.validate_options(editable["recipe"])
    previous = s.db.project(project_id)
    project = s.db.update_project(project_id, name=data.name, trigger=data.trigger,
                                  class_word=data.class_word, config=editable or None)
    if resolution is not None and resolution != project["config"]["resolution"]:
        s.set_resolution(project_id, int(resolution))
        project = s.db.project(project_id)
    if models.subject_query(project["class_word"]) != models.subject_query(previous["class_word"]):
        project = s.db.update_project(project_id, config={"identity": {"reference_images": []}})
        s.refresh_identity(project_id)
        s.queue_subject_scan(project_id)
        s.publish_refresh(project_id, "object type")
    return project


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str):
    s = S()
    project_id = safe_id(project_id)
    if s.tasks.active(project_id):
        raise HTTPException(409, "Wait for the project's running tasks to finish, then try again.")
    try:
        s.delete_project(project_id)
    except OSError as exc:
        raise HTTPException(500, "Could not remove the project's files. Check folder permissions and try again.") from exc
    bus.publish("project-deleted", project_id=project_id)
    return {"deleted": True}


# --- images ---------------------------------------------------------------------------------------

@app.post("/api/projects/{project_id}/upload")
def upload(project_id: str, files: list[UploadFile] = File(...)):
    s = S()
    s.db.project(project_id)
    # UploadFile already owns a seekable spooled file for the request.
    # Ingest finishes before FastAPI closes it, so no second inbox copy is needed.
    sources = []
    for index, item in enumerate(files):
        name = item.filename or f"upload_{index}"
        if Path(name).name and not Path(name).name.startswith("."):
            sources.append((item.file, name))
    result = s.import_files(project_id, sources)
    result.pop("ids", None)
    return result


@app.post("/api/projects/{project_id}/import-folder")
def import_folder(project_id: str, data: schemas.Folder):
    s = S()
    s.db.project(project_id)
    folder, recursive = data.path, data.recursive
    if not folder.strip():
        raise ValueError("Choose a folder to import.")
    return s.tasks.submit("import", lambda ctx: s.import_folder(ctx, project_id, folder, recursive),
                          project_id=project_id, label="Import folder")


@app.get("/api/projects/{project_id}/images/{image_id}")
def image_detail(project_id: str, image_id: str):
    return S().image_detail(project_id, image_id)


@app.patch("/api/projects/{project_id}/images/{image_id}")
def patch_image(project_id: str, image_id: str, data: schemas.ImageEdit):
    s = S()
    return s.update_image(project_id, image_id, data.model_dump(exclude_none=True))


@app.post("/api/projects/{project_id}/bulk")
def bulk(project_id: str, data: schemas.BulkEdit):
    return S().bulk(project_id, data.ids, data.action)


def _image_file(project_id: str, image_id: str, folder: str) -> Path:
    s = S()
    path = s.data_dir / "projects" / safe_id(project_id) / folder / f"{safe_id(image_id)}.jpg"
    if not s.db.one("SELECT 1 FROM images WHERE project_id=? AND id=?", (project_id, image_id)):
        raise KeyError("Image not found.")
    if not path.is_file():
        raise KeyError("Image file missing.")
    return path


@app.get("/api/projects/{project_id}/images/{image_id}/thumb")
def thumb(project_id: str, image_id: str):
    return FileResponse(_image_file(project_id, image_id, "thumbs"), media_type="image/jpeg", headers=IMMUTABLE)


@app.get("/api/projects/{project_id}/images/{image_id}/preview")
def preview(project_id: str, image_id: str):
    return FileResponse(_image_file(project_id, image_id, "previews"), media_type="image/jpeg", headers=IMMUTABLE)


@app.get("/api/projects/{project_id}/images/{image_id}/original")
def original(project_id: str, image_id: str):
    s = S()
    image = s.db.image(project_id, image_id)
    path = s.project_dir(project_id) / image["file"]
    return FileResponse(path, headers=IMMUTABLE, filename=Path(image["filename"]).name,
                        media_type="application/octet-stream")


@app.get("/api/projects/{project_id}/images/{image_id}/render")
def render(project_id: str, image_id: str):
    """Render the actual training crop with the selected export encoder."""
    s = S()
    image = s.db.image(project_id, image_id)
    crop = image["crop"]
    if not crop:
        raise ValueError("This image has no frame yet.")
    fmt = s.db.settings()["export_format"]
    buffer = io.BytesIO()
    with imaging.render_crop(s.project_dir(project_id) / image["file"], crop, crop["tw"], crop["th"]) as picture:
        imaging.write_export(picture, buffer, fmt)
    return Response(buffer.getvalue(), media_type=f"image/{'jpeg' if fmt == 'jpg' else fmt}")


# --- object matching & framing ---------------------------------------------------------------------------------

@app.get("/api/projects/{project_id}/identity", include_in_schema=False)
@app.get("/api/projects/{project_id}/matches")
def object_groups(project_id: str):
    return S().subject_groups(project_id)


@app.post("/api/projects/{project_id}/identity", include_in_schema=False)
@app.post("/api/projects/{project_id}/matches")
def select_groups(project_id: str, data: schemas.ObjectMatches):
    return S().set_identity(project_id, cluster=data.cluster, covers=data.covers, threshold=data.threshold)


@app.post("/api/projects/{project_id}/subjects/scan", include_in_schema=False)
@app.post("/api/projects/{project_id}/matches/scan")
def scan_objects(project_id: str, data: schemas.ObjectScan = schemas.ObjectScan()):
    s = S()
    s.db.project(project_id)
    models.resolve_subject_model(s.data_dir)  # fail fast with a download hint
    rescan = data.all
    return s.tasks.submit("subjects", lambda ctx: s.scan_subjects(ctx, project_id, rescan=rescan),
                          project_id=project_id, label="Match objects")


@app.post("/api/projects/{project_id}/frame")
def frame(project_id: str, data: schemas.Frames = schemas.Frames()):
    s = S()
    return s.apply_framing(project_id, ids=data.ids, reset=data.reset)


# --- captions ------------------------------------------------------------------------------------------------

@app.post("/api/projects/{project_id}/captions/run")
def caption_run(project_id: str, data: schemas.Captions = schemas.Captions()):
    s = S()
    s.db.project(project_id)
    scope = data.scope
    images = s.db.images(project_id, data.ids, columns=("id", "included", "caption"))
    missing_only = data.ids is None and scope == "missing"
    ids = [i["id"] for i in images if i["included"] and (not missing_only or not i["caption"].strip())]
    if not ids:
        raise ValueError("Every included image already has a caption." if missing_only and any(i["included"] for i in images) else "Nothing to caption.")
    preview = data.preview
    if preview:
        ids = ids[:3]
    label = "Caption preview" if preview else f"Caption {len(ids)} image{'s' if len(ids) != 1 else ''}"
    return s.tasks.submit("caption", lambda ctx: s.captions.run(
        ctx, project_id, ids, extra=data.extra, preview=preview, missing_only=missing_only,
    ), project_id=project_id, label=label)


@app.post("/api/projects/{project_id}/captions/starter")
def starter_captions(project_id: str, data: schemas.Selection = schemas.Selection()):
    return S().starter_captions(project_id, ids=data.ids)


@app.post("/api/projects/{project_id}/captions/sidecars")
def import_captions(project_id: str, data: schemas.Sidecars):
    return S().starter_captions(project_id, data.captions)


@app.post("/api/projects/{project_id}/captions/bulk")
def caption_bulk(project_id: str, data: schemas.Replace):
    return S().caption_bulk(project_id, data.find, data.replace)


# --- recipe, export & AI Toolkit --------------------------------------------------------------------------------

@app.get("/api/projects/{project_id}/checks")
def project_checks(project_id: str):
    s = S()
    images = s.db.images(project_id, columns=recipe.CHECK_COLUMNS, included_only=True)
    return JSONResponse(recipe.preflight(s.db.project(project_id), images))


@app.get("/api/projects/{project_id}/recipe")
def get_recipe(project_id: str):
    s = S()
    project = s.db.project(project_id)
    exports = s.db.exports(project_id)
    columns = recipe.CHECK_COLUMNS + ("identity_score",) + (("file",) if exports else ())
    images = s.db.images(project_id, columns=columns, included_only=True)
    params = recipe.resolve(project, images, s.gpu_vram_mb())
    config = recipe.build_job_config(project, params, "<AI Toolkit datasets folder>/" + params["name"],
                                     "<AI Toolkit training folder>")
    stale = False
    if exports:
        current = recipe.fingerprint(project, images, s.db.settings()["export_format"], params)
        stale = exports[0]["fingerprint"] != current
    return JSONResponse({
        "params": params, "yaml": recipe.to_yaml(config), "checks": recipe.preflight(project, images),
        "preset": recipe.PRESETS[params["preset"]], "subject_match": recipe.subject_match_share(project, images),
        "estimate_minutes": recipe.estimate_minutes(params), "included": len(images), "exports": exports, "stale": stale,
    })


@app.post("/api/projects/{project_id}/export")
def export(project_id: str):
    s = S()
    s.db.project(project_id)
    return s.tasks.submit("export", lambda ctx: recipe.export_dataset(s, ctx, project_id), project_id=project_id,
                          label="Export dataset")


@app.get("/api/projects/{project_id}/exports/{export_id}/zip")
async def export_zip(project_id: str, export_id: str):
    item = S().db.export(project_id, export_id)
    path = await run_in_threadpool(recipe.zip_export, Path(item["directory"]))
    return FileResponse(path, media_type="application/zip", filename=path.name)


@app.get("/api/projects/{project_id}/exports/{export_id}/file/{name}")
def export_file(project_id: str, export_id: str, name: str):
    if name not in ("recipe.yaml", "recipe.json", "manifest.json", "README.md"):
        raise KeyError("Unknown file.")
    item = S().db.export(project_id, export_id)
    return FileResponse(Path(item["directory"]) / name, media_type="text/plain; charset=utf-8")


@app.post("/api/projects/{project_id}/exports/{export_id}/handoff")
def handoff(project_id: str, export_id: str, data: schemas.Handoff = schemas.Handoff()):
    s = S()
    s.db.export(project_id, export_id)
    start = data.start
    return s.tasks.submit("handoff", lambda ctx: toolkit.handoff(s, ctx, project_id, export_id, start_training=start),
                          project_id=project_id, label="Send to AI Toolkit")


@app.get("/api/projects/{project_id}/exports/{export_id}/job")
async def job(project_id: str, export_id: str):
    s = S()
    item = s.db.export(project_id, export_id)
    if not item["toolkit"]:
        raise KeyError("This export has not been sent to AI Toolkit.")
    return await run_in_threadpool(toolkit.job_state, s.db.settings(), item["toolkit"])


@app.post("/api/projects/{project_id}/exports/{export_id}/job/{action}")
async def job_action(project_id: str, export_id: str, action: str):
    s = S()
    item = s.db.export(project_id, export_id)
    if not item["toolkit"]:
        raise KeyError("This export has not been sent to AI Toolkit.")
    if action in ("start", "start_queue"):
        await run_in_threadpool(toolkit.release_worker, s)
    await run_in_threadpool(toolkit.job_action, s.db.settings(), item["toolkit"], action)
    return await run_in_threadpool(toolkit.job_state, s.db.settings(), item["toolkit"])


@app.get("/api/projects/{project_id}/exports/{export_id}/lora")
def download_lora(project_id: str, export_id: str):
    record = S().db.export(project_id, export_id)["toolkit"]
    if not record:
        raise KeyError("Not sent to AI Toolkit.")
    path = toolkit.lora_path(record)
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.get("/api/projects/{project_id}/exports/{export_id}/samples/{name}")
def job_sample(project_id: str, export_id: str, name: str, job: str):
    item = S().db.export(project_id, export_id)
    if not item["toolkit"]:
        raise KeyError("Not sent to AI Toolkit.")
    return FileResponse(toolkit.sample_path(item["toolkit"], job, name), headers=IMMUTABLE)


@app.get("/api/toolkit")
def toolkit_status():
    return toolkit.status(S().db.settings(), fresh=True)


@app.post("/api/toolkit/start")
async def toolkit_start():
    return await run_in_threadpool(toolkit.start, S().db.settings())


@app.post("/api/toolkit/stop")
async def toolkit_stop():
    return await run_in_threadpool(toolkit.stop, S().db.settings())


# --- static UI ------------------------------------------------------------------------------------------------------

STATIC = static_dir()
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/{path:path}")
def index(path: str = ""):
    if path.startswith("api/"):
        raise HTTPException(404)
    return FileResponse(STATIC / "index.html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                   "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    })
