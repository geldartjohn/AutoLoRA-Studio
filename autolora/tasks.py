"""Background tasks with live progress, cooperative cancellation and history."""
from __future__ import annotations

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from .db import Database, new_id
from .events import bus


class TaskCancelled(Exception):
    pass


class TaskContext:
    def __init__(self, manager: TaskManager, task: dict):
        self.manager = manager
        self.task = task
        self.cancel_event = threading.Event()
        self._last_emit = 0.0

    @property
    def id(self) -> str:
        return self.task["id"]

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise TaskCancelled()

    def update(self, progress=None, total=None, message=None, force=False) -> None:
        if progress is not None:
            self.task["progress"] = int(progress)
        if total is not None:
            self.task["total"] = int(total)
        if message is not None:
            self.task["message"] = str(message)
        self.task["updated_at"] = time.time()
        # Throttle UI traffic; the final state is always emitted.
        now = time.monotonic()
        if force or now - self._last_emit > 0.15:
            self._last_emit = now
            bus.publish("task", task=self.manager.public(self.task))

    def advance(self, step=1, message=None) -> None:
        self.update(progress=self.task["progress"] + step, message=message)


class TaskManager:
    def __init__(self, db: Database, workers: int = 6):
        self.db = db
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="task")
        self._active: dict[str, TaskContext] = {}
        self._lock = threading.Lock()
        stamp = time.time()
        with db.tx() as conn:
            conn.execute("UPDATE tasks SET status='failed', error='Interrupted when the app stopped.', updated_at=? "
                         "WHERE status IN ('queued','running')", (stamp,))

    @staticmethod
    def public(task: dict) -> dict:
        return {k: task.get(k) for k in ("id", "project_id", "kind", "label", "status", "progress", "total",
                                         "message", "error", "result", "created_at", "updated_at")}

    def submit(self, kind: str, func, *, project_id=None, label=None, exclusive=True) -> dict:
        with self._lock:
            if exclusive:
                for ctx in self._active.values():
                    if ctx.task["kind"] == kind and ctx.task.get("project_id") == project_id:
                        raise ValueError(f"A {label or kind} task is already running for this project.")
            stamp = time.time()
            task = {"id": new_id(), "project_id": project_id, "kind": kind, "label": label or kind,
                    "status": "queued", "progress": 0, "total": 0, "message": "Queued", "error": None,
                    "result": None, "created_at": stamp, "updated_at": stamp}
            ctx = TaskContext(self, task)
            # The restart recovery query needs a durable row even if a task
            # never reaches its final update.
            self.db.save_task(task)
            self._active[task["id"]] = ctx
        bus.publish("task", task=self.public(task))
        self._executor.submit(self._run, ctx, func)
        return self.public(task)

    def _run(self, ctx: TaskContext, func) -> None:
        task = ctx.task
        try:
            ctx.check()
            task["status"] = "running"
            ctx.update(message="Starting", force=True)
            result = func(ctx)
            task["result"] = result
            task["status"] = "completed"
            if task["total"]:
                task["progress"] = task["total"]
            if not task["message"] or task["message"] in ("Starting",):
                task["message"] = "Done"
        except TaskCancelled:
            task["status"] = "cancelled"
            task["message"] = "Cancelled"
        except Exception as exc:  # surfaced to the UI verbatim
            traceback.print_exc()
            task["status"] = "failed"
            task["error"] = str(exc) or exc.__class__.__name__
            task["message"] = "Failed"
        finally:
            ctx.update(force=True)
            try:
                self.db.save_task(task)
            except Exception:
                traceback.print_exc()
            finally:
                with self._lock:
                    self._active.pop(task["id"], None)

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            ctx = self._active.get(task_id)
        if ctx is None:
            return False
        ctx.cancel_event.set()
        ctx.update(message="Cancelling…", force=True)
        return True

    def active(self, project_id=None) -> list[dict]:
        with self._lock:
            tasks = [self.public(ctx.task) for ctx in self._active.values()]
        return [t for t in tasks if project_id is None or t["project_id"] == project_id]

    def recent(self, project_id=None, limit=20) -> list[dict]:
        import json
        if project_id:
            rows = self.db.query("SELECT * FROM tasks WHERE project_id=? AND status NOT IN ('queued','running') ORDER BY created_at DESC LIMIT ?", (project_id, limit))
        else:
            rows = self.db.query("SELECT * FROM tasks WHERE status NOT IN ('queued','running') ORDER BY created_at DESC LIMIT ?", (limit,))
        history = []
        for row in rows:
            item = dict(row)
            item["result"] = json.loads(item["result"]) if item["result"] else None
            history.append(item)
        active = self.active(project_id)
        seen = {task["id"] for task in active}
        return active + [task for task in history if task["id"] not in seen]

    def shutdown(self) -> None:
        with self._lock:
            for ctx in self._active.values():
                ctx.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
