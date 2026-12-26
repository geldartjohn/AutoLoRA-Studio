"""Thread-safe publish/subscribe bridge from worker threads to SSE clients."""
from __future__ import annotations

import asyncio
import json
import threading


class EventBus:
    def __init__(self):
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.add((asyncio.get_running_loop(), queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = {entry for entry in self._subscribers if entry[1] is not queue}

    def has_subscribers(self) -> bool:
        with self._lock:
            return bool(self._subscribers)

    def publish(self, event_type: str, **payload) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        if not subscribers:
            return
        message = json.dumps({"type": event_type, **payload}, default=str)
        for loop, queue in subscribers:
            try:
                loop.call_soon_threadsafe(_offer, queue, message)
            except RuntimeError:
                self.unsubscribe(queue)  # loop closed


def _offer(queue: asyncio.Queue, message: str) -> None:
    if queue.full():
        # A stalled client must not silently miss edits. Drop the backlog and
        # force a reconnect so the client fetches a consistent snapshot.
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(None)
        return
    queue.put_nowait(message)


bus = EventBus()
