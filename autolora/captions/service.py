"""Caption backends and the caption task.

* ``local``: a persistent worker process in the ML environment. The model is
  loaded once, reused across runs and released after an idle timeout.
* ``openai``: any OpenAI-compatible vision server (Ollama, LM Studio,
  llama.cpp, vLLM). Requests run concurrently for throughput.
"""
from __future__ import annotations

import base64
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path

import httpx
import numpy as np

from ..db import validate_object_type
from ..events import bus
from ..imaging import encode_jpeg, render_preview_crop
from ..models import resolve_caption_model, resolve_subject_model, subject_query
from .prompts import build_prompt, clean_caption

WORKER = Path(__file__).with_name("worker.py")


class WorkerError(RuntimeError):
    pass


class LocalWorker:
    """Owns the long-lived caption subprocess."""

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.proc: subprocess.Popen | None = None
        self.events: queue.Queue = queue.Queue()
        self.lock = threading.RLock()       # one caption run at a time
        self.state = "stopped"
        self.info: dict = {}
        self.model_key = None
        self.python = None
        self.last_used = 0.0
        self.idle_seconds = 180
        self._timer: threading.Timer | None = None
        self._stderr_tail: list[str] = []

    # -- process lifecycle -------------------------------------------------------
    def _spawn(self, python: str):
        if not python or not Path(python).is_file():
            raise WorkerError("No ML Python environment found. Run scripts/setup_ml.sh (installs torch + transformers "
                              "into .venv-ml) or set 'Caption Python' in Settings.")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        self.events = queue.Queue()
        self._stderr_tail = []
        self.python = python
        self.model_key = None
        self.info = {}
        self.proc = subprocess.Popen([python, "-u", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, env=env, start_new_session=True)
        proc, events = self.proc, self.events
        threading.Thread(target=self._read_stdout, args=(proc, events), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(proc,), daemon=True).start()
        self._set_state("starting")
        try:
            event = self._wait({"ready"}, timeout=90)
        except WorkerError:
            self.shutdown()
            raise
        self.info = {"pid": event.get("pid"), "fake": event.get("fake")}

    def _read_stdout(self, proc, events):
        for line in proc.stdout:
            if line.startswith("@@"):
                try:
                    events.put(json.loads(line[2:]))
                except ValueError:
                    pass
        events.put({"event": "exit", "code": proc.wait()})

    def _read_stderr(self, proc):
        log = (self.log_dir / "caption-worker.log").open("a", encoding="utf-8")
        try:
            for line in proc.stderr:
                log.write(line)
                log.flush()
                stripped = line.strip()
                if stripped:
                    self._stderr_tail = (self._stderr_tail + [stripped])[-30:]
        finally:
            log.close()

    def _wait(self, kinds: set, timeout: float, cancelled=lambda: False) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            if cancelled():
                raise InterruptedError()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerError("The caption worker stopped responding.")
            try:
                event = self.events.get(timeout=min(0.25, remaining))
            except queue.Empty:
                continue
            kind = event.get("event")
            if kind == "exit":
                self.proc = None
                self._set_state("stopped")
                tail = "\n".join(self._stderr_tail[-6:])
                raise WorkerError(f"The caption worker exited (code {event.get('code')}). {tail}".strip())
            if kind == "error":
                raise WorkerError(event.get("error") or "Caption worker error.")
            if kind in kinds:
                return event

    def _send(self, message: dict):
        proc = self.proc
        if not proc or proc.poll() is not None:
            raise WorkerError("The caption worker is not running.")
        try:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            raise WorkerError("Lost the connection to the caption worker.") from exc

    def _set_state(self, state: str, **extra):
        self.state = state
        self.info.update(extra)
        bus.publish("worker", worker=self.status())

    def status(self) -> dict:
        idle_in = None
        if self.state in ("ready", "idle") and self.idle_seconds:
            idle_in = max(0, round(self.last_used + self.idle_seconds - time.time()))
        return {"state": self.state, "model": self.info.get("model"), "quantization": self.info.get("quantization"),
                "vram_mb": self.info.get("vram_mb"), "load_seconds": self.info.get("seconds"),
                "fake": self.info.get("fake"), "idle_unload_in": idle_in}

    def ensure(self, python: str, model_path: str, quantization: str, cancelled=lambda: False):
        key = (python, model_path, quantization)
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
        if self.proc is not None and self.model_key == key:
            return
        if self.proc is not None and self.python != python:
            self.shutdown()
        if self.proc is None:
            self._spawn(python)
        self._set_state("loading", model=Path(model_path).name)
        try:
            self._send({"op": "load", "model_path": model_path, "quantization": quantization})
            event = self._wait({"loaded"}, timeout=1800, cancelled=cancelled)
        except (OSError, WorkerError):
            self.shutdown()
            raise
        self.model_key = key
        self.info.update({k: event.get(k) for k in ("quantization", "vram_mb", "seconds")})
        self._set_state("ready", model=Path(model_path).name)

    def caption(self, items, system, prompt, *, max_tokens, temperature, batch_size, cancelled):
        """Yield (id, text, error) per item. Cancellation is honored between batches."""
        self._cancel_timer()
        self._set_state("busy")
        try:
            items = iter(items)
            while not cancelled() and (batch := list(islice(items, batch_size))):
                request_id = os.urandom(6).hex()
                self._send({"op": "caption", "request_id": request_id, "items": batch, "system": system,
                            "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
                            "batch_size": batch_size})
                pending = {item["id"] for item in batch}
                while True:
                    event = self._wait({"result", "done"}, timeout=900)
                    if event.get("request_id") != request_id:
                        continue
                    if event["event"] == "done":
                        if pending:
                            raise WorkerError("The caption worker returned an incomplete batch.")
                        # Carry a successful OOM fallback forward for this run.
                        batch_size = event.get("batch_size", batch_size)
                        break
                    if event.get("id") not in pending:
                        raise WorkerError("The caption worker returned an unexpected photo.")
                    pending.remove(event["id"])
                    yield event["id"], event.get("text"), event.get("error")
        except (OSError, WorkerError):
            self.shutdown()
            raise
        finally:
            self.last_used = time.time()
            if self.proc is not None:
                self._set_state("ready")
                self._schedule_idle()

    def embed(self, python: str, model_path: str, items, cancelled=lambda: False, batch_size: int = 16,
              detector_path: str | None = None, query: str = "", *, with_boxes=False):
        """Yield (id, float32 vector, error) per item. The embedding model shares
        this process with the captioner and needs no caption model loaded. With a
        detector, each photo is cropped to the ``query`` subject first. With
        with_boxes=True, append the normalized detection box or None."""
        self._cancel_timer()
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
        if self.proc is not None and self.python != python:
            self.shutdown()
        if self.proc is None:
            self._spawn(python)
            self.model_key = None
        self._set_state("busy")
        try:
            for start in range(0, len(items), batch_size):
                if cancelled():
                    return
                batch = items[start:start + batch_size]
                request_id = os.urandom(6).hex()
                self._send({"op": "embed", "request_id": request_id, "model_path": model_path, "items": batch,
                            "detector_path": detector_path, "query": query})
                while True:
                    # The first request also loads the model.
                    event = self._wait({"embedding", "done"}, timeout=600)
                    if event.get("request_id") != request_id:
                        continue
                    if event["event"] == "done":
                        break
                    vector = (np.frombuffer(base64.b64decode(event["vector"]), dtype="<f4").astype(np.float32)
                              if event.get("vector") else None)
                    result = (event["id"], vector, event.get("error"))
                    yield (*result, event.get("box")) if with_boxes else result
        except WorkerError:
            self.shutdown()
            raise
        finally:
            self.last_used = time.time()
            if self.proc is not None:
                self._set_state("ready" if self.model_key else "idle")
                self._schedule_idle()

    # -- idle unload ---------------------------------------------------------------
    def _cancel_timer(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _schedule_idle(self):
        self._cancel_timer()
        if self.idle_seconds > 0:
            self._timer = threading.Timer(self.idle_seconds, self._idle_unload)
            self._timer.daemon = True
            self._timer.start()

    def _idle_unload(self):
        if self.lock.acquire(blocking=False):
            try:
                if time.time() - self.last_used >= self.idle_seconds - 1:
                    self.shutdown()
            finally:
                self.lock.release()

    def shutdown(self):
        self._cancel_timer()
        proc, self.proc = self.proc, None
        self.model_key = None
        if proc and proc.poll() is None:
            try:
                proc.stdin.write(json.dumps({"op": "exit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=8)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
        self.info = {}
        self._set_state("stopped")


# --- OpenAI compatible ----------------------------------------------------------

def openai_models(url: str, api_key: str = "") -> list[str]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=5, follow_redirects=False, trust_env=False) as client:
        response = client.get(url.rstrip("/") + "/models", headers=headers)
        response.raise_for_status()
        data = response.json()
    return sorted(str(m.get("id")) for m in data.get("data", []) if m.get("id"))


def openai_caption(client: httpx.Client, settings: dict, system: str, prompt: str, crop: bytes,
                   max_tokens: int, temperature: float) -> str:
    url = "data:image/jpeg;base64," + base64.b64encode(crop).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
    payload = {"model": settings.get("openai_model") or "default",
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
               "max_tokens": max_tokens, "temperature": temperature}
    headers = {"Authorization": f"Bearer {settings['openai_api_key']}"} if settings.get("openai_api_key") else {}
    response = client.post(settings["openai_url"].rstrip("/") + "/chat/completions", json=payload, headers=headers)
    if not response.is_success:
        # A proxy or endpoint may echo the request (including credentials or
        # photo bytes). Never persist the response body in task history.
        hint = {401: "Check the API key.", 403: "Check model access.", 404: "Check the URL and model.",
                429: "Reduce concurrency or wait and retry."}.get(response.status_code, "Check the server log.")
        raise RuntimeError(f"Vision server returned HTTP {response.status_code}. {hint}")
    try:
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
    except (ValueError, TypeError, KeyError, IndexError):
        raise RuntimeError("Expected an OpenAI-compatible chat response. Check the server URL and model.") from None
    if choice.get("finish_reason") == "length":
        raise RuntimeError("The server cut the caption short. Increase the token limit and retry.")
    if isinstance(text, list):
        text = " ".join(part["text"] for part in text if isinstance(part, dict) and isinstance(part.get("text"), str))
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("The vision server returned an empty caption.")
    return text


# --- task ------------------------------------------------------------------------

class CaptionService:
    def __init__(self, app):
        self.app = app
        self.worker = LocalWorker(app.data_dir / "logs")

    def status(self) -> dict:
        settings = self.app.db.settings()
        self.worker.idle_seconds = int(settings["caption_idle_unload"])
        status = {"backend": settings["caption_backend"], "worker": self.worker.status()}
        if settings["caption_backend"] == "local":
            try:
                status["model_path"] = str(resolve_caption_model(self.app.data_dir, settings))
                status["ready"] = Path(settings.get("caption_python") or "").is_file()
                status["problem"] = None if status["ready"] else "ML Python environment not found."
            except ValueError as exc:
                status["ready"], status["problem"] = False, str(exc)
        else:
            status["ready"] = bool(settings.get("openai_url"))
            status["problem"] = None if status["ready"] else "Set the server URL."
        return status

    def _unchanged(self, project, original) -> bool:
        """Check the crop, inclusion decision and object label for this request."""
        db = self.app.db
        try:
            current = db.image(project["id"], original["id"])
            current_project = db.project(project["id"])
        except KeyError:
            return False
        return (all(current[key] == original[key] for key in ("caption", "caption_status", "reviewed", "crop", "included"))
                and all(current_project[key] == project[key] for key in ("trigger", "class_word")))

    def _save_caption(self, project, original, caption) -> bool:
        """An edit made during inference always wins over a model result."""
        db = self.app.db
        pid, image_id = project["id"], original["id"]
        with db.tx() as conn:
            if not self._unchanged(project, original):
                return False
            db.update_image(image_id, conn, caption=caption, caption_status="auto", reviewed=False)
            db.touch_project(pid, conn)
        self.app.publish_images(pid, [image_id])
        return True

    def run(self, ctx, project_id: str, image_ids: list[str], *, extra: str = "", preview=False,
            missing_only=False) -> dict:
        app = self.app
        db = app.db
        settings = db.settings()
        project = db.project(project_id)
        validate_object_type(project["class_word"])
        images = db.images(project_id, image_ids, columns=(
            "id", "filename", "included", "crop", "caption", "caption_status", "reviewed",
        ))
        if not images:
            raise ValueError("No images to caption.")
        total = len(images)
        images = [i for i in images if i["included"] and (not missing_only or not i["caption"].strip())]
        snapshots = {image["id"]: image for image in images}
        skipped = total - len(images)
        if not images:
            ctx.update(message="No eligible photos left")
            return {"captioned": 0, "failed": 0, "skipped": skipped, "results": {} if preview else None}
        ctx.update(progress=skipped, total=total, message="Preparing crops", force=True)
        results: dict[str, dict] = {}
        failures: list[str] = []
        previews = app.project_dir(project_id) / "previews"
        with tempfile.TemporaryDirectory(prefix="caption-", dir=app.data_dir) as temp:
            temp_dir = Path(temp)
            system, prompt = build_prompt(project, extra=extra)

            def render(image):
                crop = image["crop"]
                if not crop:
                    raise ValueError("Set the training crop in Frame before captioning this photo.")
                return render_preview_crop(previews / f"{image['id']}.jpg", crop, int(settings["caption_image_size"]))

            def accept(image_id, text, error, changed=False):
                nonlocal skipped
                if ctx.cancelled:
                    return
                if not error and not changed:
                    try:
                        caption = clean_caption(text, project)
                    except ValueError as exc:
                        error = str(exc)
                if changed:
                    skipped += 1
                    if preview:
                        results[image_id] = {"error": "This photo changed while waiting for a caption."}
                elif error:
                    failures.append(error)
                    if preview:
                        results[image_id] = {"error": error}
                elif preview:
                    results[image_id] = {"raw": text, "caption": caption}
                elif not self._save_caption(project, snapshots[image_id], caption):
                    skipped += 1
                del snapshots[image_id]
                done = total - len(snapshots)
                ctx.update(progress=done, message=f"Captioned {done - len(failures) - skipped} of {total}"
                           + (f" · {len(failures)} failed" if failures else "")
                           + (f" · {skipped} changed or removed" if skipped else ""))

            if settings["caption_backend"] == "openai":
                self._run_openai(ctx, settings, project, images, system, prompt, render, accept)
            else:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="caption-crop") as pool:
                    items = self._local_items(pool, ctx, images, render, temp_dir, accept, settings["caption_batch_size"])
                    self._run_local(ctx, settings, items, system, prompt, temp_dir, accept)
        ctx.check()
        if failures and len(failures) == len(images):
            raise RuntimeError(failures[0])
        return {"captioned": total - len(failures) - skipped, "failed": len(failures), "skipped": skipped,
                "results": results if preview else None}

    @staticmethod
    def _local_items(pool, ctx, images, render, temp_dir, accept, batch_size):
        """Overlap CPU cropping with inference. Only the active batch goes to disk."""
        def encode(image):
            ctx.check()
            with render(image) as picture:
                return encode_jpeg(picture)

        # Cap speculative work even after an out-of-memory retry reduces the
        # worker's batch size. Keep compressed crops, never decoded previews.
        window = min(int(batch_size), 4)
        pending = deque(pool.submit(encode, image) for image in images[:window])
        for index, image in enumerate(images):
            ctx.check()
            encoded = pending.popleft()
            if index + window < len(images):
                pending.append(pool.submit(encode, images[index + window]))
            path = temp_dir / f"{image['id']}.jpg"
            try:
                path.write_bytes(encoded.result())
            except Exception as exc:
                ctx.check()
                accept(image["id"], None, f"Could not prepare {image['filename']}: {exc}")
                continue
            ctx.check()
            yield {"id": image["id"], "image": str(path)}

    def _acquire(self, ctx, settings):
        self.worker.idle_seconds = int(settings["caption_idle_unload"])
        while not self.worker.lock.acquire(timeout=0.3):
            ctx.update(message="Waiting for the caption worker")
            ctx.check()

    def embed(self, ctx, items, class_word: str):
        """Yield (id, vector, error, box) for [{id, image}] with the local subject models,
        cropping each photo to the detected ``class_word`` first."""
        settings = self.app.db.settings()
        model_path, detector_path = resolve_subject_model(self.app.data_dir)
        self._acquire(ctx, settings)
        try:
            yield from self.worker.embed(settings.get("caption_python") or "", str(model_path), items,
                                         cancelled=lambda: ctx.cancelled,
                                         detector_path=str(detector_path), query=subject_query(class_word), with_boxes=True)
        finally:
            self.worker.lock.release()

    def _run_local(self, ctx, settings, items, system, prompt, temp_dir, accept):
        model_path = str(resolve_caption_model(self.app.data_dir, settings))
        python = settings.get("caption_python") or ""
        worker = self.worker
        self._acquire(ctx, settings)
        try:
            ctx.check()
            ctx.update(message=f"Loading {Path(model_path).name} (first run takes a while)", force=True)
            try:
                worker.ensure(python, model_path, settings["caption_quantization"], cancelled=lambda: ctx.cancelled)
            except InterruptedError:
                ctx.check()
            ctx.update(message="Captioning")
            for image_id, text, error in worker.caption(items, system, prompt,
                                                        max_tokens=int(settings["caption_max_tokens"]),
                                                        temperature=float(settings["caption_temperature"]),
                                                        batch_size=int(settings["caption_batch_size"]),
                                                        cancelled=lambda: ctx.cancelled):
                (temp_dir / f"{image_id}.jpg").unlink(missing_ok=True)
                accept(image_id, text, error)
            ctx.check()
        finally:
            worker.lock.release()

    def _run_openai(self, ctx, settings, project, items, system, prompt, render, accept):
        max_tokens = int(settings["caption_max_tokens"])
        temperature = float(settings["caption_temperature"])
        concurrency = int(settings["openai_concurrency"])
        with httpx.Client(timeout=httpx.Timeout(20, read=600), trust_env=False) as client, \
                ThreadPoolExecutor(max_workers=concurrency) as pool:
            def work(item):
                if ctx.cancelled:
                    return item["id"], None, "cancelled"
                try:
                    with render(item) as picture:
                        crop = encode_jpeg(picture)
                    # A long queue can outlive the user's crop or exclusion
                    # decision. Check again immediately before uploading.
                    if not self._unchanged(project, item):
                        return item["id"], None, None, True
                    if ctx.cancelled:
                        return item["id"], None, "cancelled"
                    return item["id"], openai_caption(client, settings, system, prompt, crop,
                                                      max_tokens, temperature), None
                except httpx.ConnectError:
                    return item["id"], None, (f"Cannot reach the vision server at {settings['openai_url']}. "
                                              "Is Ollama / LM Studio running?")
                except Exception as exc:  # noqa: BLE001
                    return item["id"], None, str(exc) or exc.__class__.__name__

            # Never enqueue a large folder all at once. Drain completed
            # requests promptly and stop scheduling new ones on cancellation.
            remaining = iter(items)
            pending = {pool.submit(work, item) for item in islice(remaining, concurrency)}
            while pending and not ctx.cancelled:
                ready, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    ctx.check()
                    accept(*future.result())
                    if not ctx.cancelled and (item := next(remaining, None)) is not None:
                        pending.add(pool.submit(work, item))
        ctx.check()
