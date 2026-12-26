"""Bridge to Ostris AI Toolkit's web UI (default http://127.0.0.1:8675).

Handoff copies the exported dataset into Toolkit's datasets folder and creates
a job through its own API, so the job appears in Toolkit's queue exactly like
one made in its editor. Training is only started when the user asks.
"""
from __future__ import annotations

import heapq
import json
import math
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from .recipe import dataset_pairs

_status_cache: dict = {"at": 0.0, "url": None, "value": None}
_start_lock = threading.Lock()


class ToolkitError(RuntimeError):
    pass


def _base(url: str) -> str:
    try:
        parts = urlsplit((url or "").strip())
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                or parts.port == 0):
            raise ValueError()
    except ValueError:
        raise ToolkitError("AI Toolkit URL must look like http://127.0.0.1:8675") from None
    return f"{parts.scheme}://{parts.netloc}"


def request(url: str, path: str, payload=None, *, timeout=6.0, method=None):
    base = _base(url)
    # Never send an environment secret to an arbitrary URL configured via the UI.
    headers = {}
    token = os.environ.get("AI_TOOLKIT_AUTH")
    if token and base.lower() in ("http://127.0.0.1:8675", "http://localhost:8675"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False, headers=headers) as client:
            response = client.request(method or ("POST" if payload is not None else "GET"), base + path, json=payload)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise ToolkitError(f"Cannot reach AI Toolkit at {base}. Start it from the Train step or run its UI.") from exc
    if response.status_code == 401:
        raise ToolkitError("AI Toolkit rejected authentication. Use the same AI_TOOLKIT_AUTH in both apps on localhost:8675.")
    if response.status_code == 409:
        raise ToolkitError("conflict")
    if response.status_code >= 400:
        raise ToolkitError(f"AI Toolkit returned HTTP {response.status_code}: {response.text[:200]}")
    try:
        return response.json()
    except ValueError as exc:
        raise ToolkitError("That address answered, but it is not AI Toolkit.") from exc


def status(settings: dict, *, fresh=False) -> dict:
    url = settings.get("toolkit_url") or "http://127.0.0.1:8675"
    now = time.monotonic()
    cache_key = (url, settings.get("toolkit_root"))
    if not fresh and _status_cache["url"] == cache_key and now - _status_cache["at"] < 3:
        return _status_cache["value"]
    root = Path(settings.get("toolkit_root") or "")
    installed = bool(settings.get("toolkit_root")) and (root / "run.py").is_file()
    built = installed and (root / "ui" / ".next" / "BUILD_ID").is_file() and (root / "ui" / "dist" / "cron" / "worker.js").is_file()
    result = {"url": url, "online": False, "installed": installed, "startable": built, "root": str(root) if installed else "",
              "managed": _managed_pid(settings) is not None, "active_jobs": [], "datasets_folder": None,
              "training_folder": None, "error": None}
    try:
        native = request(url, "/api/settings", timeout=1.5)
        if not isinstance(native, dict) or "TRAINING_FOLDER" not in native:
            raise ToolkitError("That address answered, but it is not AI Toolkit.")
        response = request(url, "/api/jobs?only_active=true", timeout=1.5)
        if not isinstance(response, dict) or not isinstance(response.get("jobs"), list):
            raise ToolkitError("AI Toolkit returned an invalid job list. Check its URL and version.")
        result.update(online=True, datasets_folder=native.get("DATASETS_FOLDER"),
                      training_folder=native.get("TRAINING_FOLDER"))
        result["active_jobs"] = [{"id": j["id"], "name": j["name"], "status": j["status"], "step": j.get("step")}
                                 for j in response["jobs"] if isinstance(j, dict) and {"id", "name", "status"} <= j.keys()]
    except ToolkitError as exc:
        result["error"] = str(exc)
    _status_cache.update(at=now, url=cache_key, value=result)
    return result


# --- managed process -------------------------------------------------------------

def _pidfile(settings) -> Path:
    from .config import data_dir

    folder = data_dir() / "toolkit"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "managed.json"


def _managed_pid(settings) -> int | None:
    """A stale PID alone must never authorize stopping another process group."""
    try:
        record = json.loads(_pidfile(settings).read_text())
        pid = int(record["pid"])
        if pid <= 1 or os.getpgid(pid) != pid:
            return None
        args = subprocess.check_output(["ps", "-ww", "-p", str(pid), "-o", "command="],
                                       stderr=subprocess.DEVNULL, timeout=1)
        if b"dist/cron/worker.js" in args and b"node_modules/next/dist/bin/next" in args:
            return pid
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        pass
    return None


def start(settings: dict) -> dict:
    """Launch Toolkit's UI and queue worker on loopback (if not already up)."""
    with _start_lock:
        current = status(settings, fresh=True)
        if current["online"]:
            return current
        if current["managed"]:
            raise ToolkitError("A managed AI Toolkit is already running. Check its URL or stop it before restarting.")
        if not current["startable"]:
            raise ToolkitError("No built AI Toolkit found. Set its folder in Settings (it needs ui/.next and "
                               "ui/dist from `npm run build`), or start it yourself and set its URL.")
        root = Path(current["root"])
        parts = urlsplit(_base(settings["toolkit_url"]))
        if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ToolkitError("AutoLoRA only launches AI Toolkit on this computer (127.0.0.1).")
        if parts.scheme != "http" or not parts.port:
            raise ToolkitError("To launch AI Toolkit here, set an HTTP address with a port, e.g. http://127.0.0.1:8675.")
        host = "::1" if parts.hostname == "::1" else "127.0.0.1"
        # An authentication error or a service answering on the wrong port
        # must not start a second GPU queue worker.
        with socket.socket(socket.AF_INET6 if host == "::1" else socket.AF_INET) as probe:
            try:
                probe.bind((host, parts.port))
            except OSError as exc:
                raise ToolkitError(f"Cannot bind the AI Toolkit port. {current['error'] or exc}") from exc
        node = shutil.which("node")
        if not node:
            raise ToolkitError("Node.js 20+ is required to run the AI Toolkit UI.")
        from .config import data_dir

        log_path = data_dir() / "logs" / "toolkit.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "NEXT_TELEMETRY_DISABLED": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "AUTOLORA_ORIGIN": os.environ.get("AUTOLORA_ORIGIN", "http://127.0.0.1:7860")}
        # Managed startup invokes Next directly, so supply the read key secret
        # that Toolkit's own launcher would generate in authenticated mode.
        if env.get("AI_TOOLKIT_AUTH") and not env.get("AI_TOOLKIT_READ_SECRET"):
            env["AI_TOOLKIT_READ_SECRET"] = secrets.token_hex(32)
        marker = root / ".autolora-integration.json"
        if marker.is_file():
            # Managed installs patched by the previous AutoLoRA keep their private database.
            database = data_dir() / "toolkit" / "aitk_db.db"
            env.update(DATABASE_URL="file:" + str(database), AI_TOOLKIT_DB_PATH=str(database))
            python = root / ".venv" / "bin" / "python"
            if python.is_file():
                env["AUTOLORA_TOOLKIT_PYTHON"] = str(python)
        ui = root / "ui"
        with open(log_path, "a", encoding="utf-8") as log:
            try:
                subprocess.run([node, "node_modules/prisma/build/index.js", "db", "push", "--skip-generate"],
                               cwd=ui, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               timeout=60, check=True)
            except subprocess.SubprocessError as exc:
                raise ToolkitError(f"AI Toolkit database setup failed. See {log_path}.") from exc
            # One process group: the worker and the Next server live and die together.
            command = """
                "$1" dist/cron/worker.js &
                worker=$!
                trap 'kill "$worker" 2>/dev/null || true' EXIT
                "$1" node_modules/next/dist/bin/next start --hostname "$2" --port "$3"
            """
            process = subprocess.Popen(["bash", "-c", command, "autolora-toolkit", node, host, str(parts.port)],
                                       cwd=ui, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _pidfile(settings).write_text(json.dumps({"pid": process.pid, "started": time.time(), "root": str(root)}))
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise ToolkitError(f"AI Toolkit exited during startup. See {log_path}.")
            current = status(settings, fresh=True)
            if current["online"]:
                return current
            time.sleep(0.5)
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise ToolkitError(f"AI Toolkit did not come up within 45 s. See {log_path}.")


def stop(settings: dict) -> dict:
    with _start_lock:
        pid = _managed_pid(settings)
        if pid is not None:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            _pidfile(settings).unlink(missing_ok=True)
    return status(settings, fresh=True)


# --- handoff ------------------------------------------------------------------------

def _copy_dataset(ctx, source: Path, destination: Path) -> int:
    """Hard-link images (instant, no extra disk) and copy captions so edits in
    Toolkit's caption editor never alter AutoLoRA's export."""
    try:
        manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf-8"))
        pairs = list(dataset_pairs(source.parent, manifest))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ToolkitError("This export is incomplete. Export the dataset again before sending.") from exc
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for index, (image, caption) in enumerate(pairs, start=1):
            ctx.check()
            target = destination / image.name
            try:
                os.link(image, target)
            except OSError:
                shutil.copy2(image, target)
            shutil.copy2(caption, destination / caption.name)
            ctx.update(progress=index, total=len(pairs))
        ctx.check()
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return len(pairs)


def handoff(app, ctx, project_id: str, export_id: str, *, start_training=False) -> dict:
    db = app.db
    settings = db.settings()
    export = db.export(project_id, export_id)
    url = settings["toolkit_url"]
    ctx.update(message="Connecting to AI Toolkit", force=True)
    native = request(url, "/api/settings")
    if not isinstance(native, dict) or any(not isinstance(native.get(k), str)
                                           for k in ("DATASETS_FOLDER", "TRAINING_FOLDER")):
        raise ToolkitError("AI Toolkit did not return its dataset and training folders. Check its URL.")
    datasets_root = Path(native.get("DATASETS_FOLDER") or "")
    training_root = native.get("TRAINING_FOLDER") or ""
    if not datasets_root.is_absolute() or not Path(training_root).is_absolute():
        raise ToolkitError("AI Toolkit's datasets/training folders are not configured. Set them in its Settings page.")
    source = Path(export["directory"]) / "dataset"
    if not source.is_dir():
        raise ToolkitError("The export folder is missing. Export the dataset again.")
    # Use the selected version even if the user has since edited the project.
    try:
        config = json.loads((source.parent / "recipe.json").read_text(encoding="utf-8"))
        process = config["config"]["process"][0]
        dataset = process["datasets"][0]
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ToolkitError("Missing or invalid recipe.json. Export the dataset again.") from exc
    gpu_ids = settings.get("toolkit_gpu_ids") or "0"
    base_name = re.sub(r"[^A-Za-z0-9_-]+", "_", export["name"])[:64]
    name = base_name
    for attempt in range(2, 50):
        if not (datasets_root / name).exists():
            break
        name = f"{base_name}_v{attempt}"
    ctx.check()
    ctx.update(message="Copying dataset into AI Toolkit")
    copied = _copy_dataset(ctx, source, datasets_root / name)
    dataset["folder_path"] = str((datasets_root / name).resolve())
    process["training_folder"] = training_root
    ctx.update(message="Creating the AI Toolkit job")
    job = None
    for attempt in range(1, 20):
        job_name = name if attempt == 1 else f"{name}_{attempt}"
        config["config"]["name"] = job_name
        try:
            job = request(url, "/api/jobs", {"name": job_name, "gpu_ids": gpu_ids,
                                             "job_config": config, "job_type": "train",
                                             "job_ref": f"autolora:{project_id}:{export_id}"}, timeout=20)
            break
        except ToolkitError as exc:
            if str(exc) != "conflict":
                raise
    if not isinstance(job, dict) or not job.get("id") or not job.get("name"):
        raise ToolkitError("AI Toolkit did not return a job id.")
    record = {"job_id": job["id"], "job_name": job["name"], "url": _base(url), "dataset": str(datasets_root / name),
              "training_folder": training_root, "images": copied, "started": False,
              "gpu_ids": job.get("gpu_ids") or gpu_ids, "trigger": process["trigger_word"],
              "created_at": time.time()}

    def save_record():
        with db.tx() as conn:
            conn.execute("UPDATE exports SET toolkit=? WHERE id=?", (json.dumps(record), export_id))

    # Preserve access to the job if starting it fails or the user cancels.
    save_record()
    if start_training:
        ctx.check()
        ctx.update(message="Queueing training")
        release_worker(app)
        job_action(settings, record, "start")
        record["started"] = True
        save_record()
    return record


def release_worker(app):
    worker = app.captions.worker
    if not worker.lock.acquire(blocking=False):
        raise ToolkitError("Wait for captioning or object matching to finish before starting training.")
    try:
        worker.shutdown()
    finally:
        worker.lock.release()


def output_dir(record: dict) -> Path:
    root = Path(record["training_folder"]).resolve()
    name = record["job_name"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or (root / name).is_symlink():
        raise ToolkitError("Invalid training output folder.")
    return root / name


def lora_path(record: dict) -> Path:
    path = output_dir(record) / (record["job_name"] + ".safetensors")
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ToolkitError("The final LoRA file is unavailable. Check the output folder in AI Toolkit.")
    return path


def _loss_points(response: dict) -> list:
    """Normalize the series and legacy points responses to the same chart data."""
    if not isinstance(response, dict):
        return []
    series = response.get("series") or {}
    if isinstance(series, dict) and series:
        loss = series.get("loss/loss") or series.get("loss")
        if not isinstance(loss, dict):
            return []
        steps, values = loss.get("steps"), loss.get("values")
        if not isinstance(steps, list) or not isinstance(values, list):
            return []
        pairs = zip(steps, values)
    else:
        points = response.get("points")
        if not isinstance(points, list):
            return []
        pairs = ((p.get("step"), p.get("value")) for p in points if isinstance(p, dict))
    return [[step, value] for step, value in pairs
            if type(step) is int and type(value) in (int, float) and math.isfinite(value)][-400:]


def _recent_samples(folder: Path) -> list[str]:
    """Only rank actual samples. Files may rotate while a job is running."""
    if folder.is_symlink() or not folder.is_dir():
        return []

    def timestamps():
        with os.scandir(folder) as entries:
            for entry in entries:
                if not entry.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        yield entry.stat(follow_symlinks=False).st_mtime_ns, entry.name
                except FileNotFoundError:
                    continue

    try:
        return [name for _, name in heapq.nlargest(24, timestamps())]
    except OSError:
        return []


def job_state(settings: dict, record: dict) -> dict:
    url = record.get("url") or settings["toolkit_url"]
    job_id = quote(record["job_id"], safe="")
    job = request(url, f"/api/jobs?id={job_id}", timeout=3)
    if not job:
        return {"status": "missing", "error": "This job was deleted in AI Toolkit."}
    if not isinstance(job, dict) or not job.get("id"):
        raise ToolkitError("AI Toolkit returned an invalid job. Check its URL and version.")
    total = None
    try:
        config = job.get("job_config")
        if isinstance(config, str):
            config = json.loads(config)
        total = config["config"]["process"][0]["train"]["steps"]
    except (ValueError, KeyError, IndexError, TypeError):
        pass
    step = job.get("step") if type(job.get("step")) is int else 0
    state = {"status": job.get("status"), "step": step, "total": job.get("total_steps") or total,
             "info": job.get("info"), "speed": job.get("speed_string"), "name": job.get("name"),
             "link": f"{_base(url)}/jobs/{job['id']}"}
    try:
        # Older Toolkit versions use limit. Newer versions return every metric
        # since the requested step and ignore limit, so bound both formats.
        since = max(0, state["step"] - 400)
        loss = request(url, f"/api/jobs/{job_id}/loss?key=loss&limit=400&stride=1&since_step={since}", timeout=3)
        state["loss"] = _loss_points(loss)
    except ToolkitError:
        state["loss"] = []
    folder = output_dir(record) / "samples"
    state["output_dir"] = str(folder.parent)
    state["lora"] = None
    if state["status"] == "completed":
        try:
            state["lora"] = lora_path(record).name
        except ToolkitError:
            pass
    state["samples"] = _recent_samples(folder)
    return state


def job_action(settings: dict, record: dict, action: str) -> dict:
    if action not in ("start", "start_queue", "stop", "sample_now", "save_now"):
        raise ToolkitError("Unknown action.")
    url = record.get("url") or settings["toolkit_url"]
    gpu_ids = record.get("gpu_ids") or settings.get("toolkit_gpu_ids") or "0"
    if action != "start_queue":
        result = request(url, f"/api/jobs/{quote(record['job_id'], safe='')}/{action}", timeout=10)
        if action != "start":
            return result
        if isinstance(result, dict):
            gpu_ids = result.get("gpu_ids") or gpu_ids
    # Enqueuing a job does not start a stopped GPU queue.
    try:
        return request(url, f"/api/queue/{quote(gpu_ids, safe='')}/start", timeout=10)
    except ToolkitError as exc:
        raise ToolkitError(f"Job queued. Start the GPU queue in AI Toolkit. {exc}") from exc


def sample_path(record: dict, job_name: str, filename: str) -> Path:
    folder = output_dir(record) / "samples"
    path = folder / filename
    if (job_name != record["job_name"] or Path(filename).name != filename
            or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp")
            or folder.is_symlink() or path.is_symlink() or not path.is_file()):
        raise ToolkitError("Sample not found.")
    return path
