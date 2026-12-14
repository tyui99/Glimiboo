"""Session event bus.

One bus per server process. Events are typed (input / model / interrupt / tool /
visual / session), appended to a JSONL sink and fanned out to any websocket subscriber.
Producers run in worker threads (model calls, tools), so `publish` is thread-safe and
never blocks: it hands the event to the event loop.

Why a bus instead of more fields on the turn message: the UI, the tutor panel, the tool
results and the logs all need the same ordered stream, but with different consumers.
Keeping one append-only stream means the JSONL on disk and what the browser saw are the
same facts.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time

KINDS = ("session", "input", "model", "interrupt", "tool", "visual")


class EventBus:
    def __init__(self, sink_path: str | None = None) -> None:
        self.sink_path = sink_path
        self._subs: set[asyncio.Queue] = set()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._fh = None
        self.t0 = time.time()
        if sink_path:
            os.makedirs(os.path.dirname(sink_path), exist_ok=True)
            self._fh = open(sink_path, "a", encoding="utf-8")

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    # -- producers ---------------------------------------------------------
    def publish(self, kind: str, event: dict) -> None:
        if kind not in KINDS:
            raise ValueError("unknown event kind: %s" % kind)
        rec = {"t": round(time.time() - self.t0, 4), "wall": round(time.time(), 6),
               "kind": kind, **event}
        with self._lock:
            if self._fh:
                self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._fh.flush()
        loop = self._loop
        if loop is None:
            return
        for q in list(self._subs):
            try:
                loop.call_soon_threadsafe(q.put_nowait, rec)
            except RuntimeError:  # loop closed while shutting down
                pass

    # -- consumers ---------------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=512)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def close(self) -> None:
        with self._lock:
            if self._fh:
                self._fh.close()
                self._fh = None
