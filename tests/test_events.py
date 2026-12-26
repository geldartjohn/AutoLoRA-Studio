import asyncio

from autolora.events import _offer
from autolora.tasks import TaskManager


def test_full_event_queue_signals_snapshot_reload():
    queue = asyncio.Queue(maxsize=2)
    for message in ("image1", "image2", "refresh"):
        _offer(queue, message)
    assert queue.get_nowait() is None


def test_interrupted_task_is_recovered_once(studio):
    studio.db.save_task({"id": "pending", "kind": "export", "status": "queued", "progress": 0, "total": 0,
                         "message": "Queued", "created_at": 0, "updated_at": 0})
    restored = TaskManager(studio.db)
    try:
        task, = restored.recent()
        assert task["status"] == "failed" and "Interrupted" in task["error"]
    finally:
        restored.shutdown()
