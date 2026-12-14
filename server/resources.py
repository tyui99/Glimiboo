"""Resource management for one GPU with a hard realtime path.

The GPU serialises model calls, so the interesting question is not "how many workers"
but "who gets the lock next". Realtime turns must never queue behind a 30 s background
job, and background work must not start when a realtime turn is imminent.

Two pieces:

`PriorityLock` — a condition-variable lock with two priorities. `realtime` acquires
before `bg`, and a waiting realtime caller blocks new `bg` acquisitions. A bg holder is
never interrupted (model calls are not preemptible), so worst-case realtime wait equals
one background model call; that wait is measured and reported instead of hidden.

`ResourceManager` — admission for background work: one model job at a time, queue depth,
per-job timeouts, cancellation, and counters for wait/exec/timeout/cancel. CPU-only tools
do not need it (they run in the thread pool), which is why they are not routed here.
"""
from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import Counter, deque


class PriorityLock:
    REALTIME, BG = 0, 1

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._holder: int | None = None
        self._waiting = {self.REALTIME: 0, self.BG: 0}
        self.wait_s = {self.REALTIME: 0.0, self.BG: 0.0}
        self.holds = Counter()
        self.max_wait_s = {self.REALTIME: 0.0, self.BG: 0.0}

    @contextlib.contextmanager
    def hold(self, priority: int):
        t0 = time.time()
        with self._cond:
            self._waiting[priority] += 1
            while self._holder is not None or (
                    priority == self.BG and self._waiting[self.REALTIME] > 0):
                self._cond.wait()
            self._waiting[priority] -= 1
            self._holder = priority
            self.holds[priority] += 1
        waited = time.time() - t0
        self.wait_s[priority] += waited
        self.max_wait_s[priority] = max(self.max_wait_s[priority], waited)
        try:
            yield
        finally:
            with self._cond:
                self._holder = None
                self._cond.notify_all()

    def stats(self) -> dict:
        with self._cond:
            return {
                "holds": {"realtime": self.holds[self.REALTIME], "bg": self.holds[self.BG]},
                "waiting": {"realtime": self._waiting[self.REALTIME], "bg": self._waiting[self.BG]},
                "wait_s": {"realtime": round(self.wait_s[self.REALTIME], 3),
                           "bg": round(self.wait_s[self.BG], 3)},
                "max_wait_s": {"realtime": round(self.max_wait_s[self.REALTIME], 3),
                               "bg": round(self.max_wait_s[self.BG], 3)},
            }


class BackgroundJob:
    def __init__(self, job_id: str, kind: str, coro_fn, timeout: float) -> None:
        self.id = job_id
        self.kind = kind
        self._fn = coro_fn
        self.timeout = timeout
        self.status = "pending"
        self.result = None
        self.error = None
        self.created = time.time()
        self.started: float | None = None
        self.ended: float | None = None
        self.progress: dict = {}
        self._task: asyncio.Task | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "status": self.status,
            "queue_wait_s": round((self.started or self.ended or time.time()) - self.created, 3),
            "exec_s": round((self.ended - self.started), 3) if self.started and self.ended else None,
            "progress": self.progress, "result": self.result, "error": self.error,
        }


class ResourceManager:
    """Admission control + metrics for GPU background jobs (one at a time)."""

    def __init__(self, max_jobs: int = 8, history: int = 64) -> None:
        self._sem = asyncio.Semaphore(1)
        self._jobs: dict[str, BackgroundJob] = {}
        self._order: deque[str] = deque(maxlen=history)
        self._max_jobs = max_jobs
        self._seq = 0
        self.counters = Counter()
        self.lock = PriorityLock()

    # -- submission --------------------------------------------------------
    def submit(self, kind: str, coro_fn, timeout: float = 120.0) -> BackgroundJob:
        running = sum(1 for j in self._jobs.values() if j.status in ("pending", "running"))
        if running >= self._max_jobs:
            raise RuntimeError("queue full (%d jobs); backpressure" % running)
        self._seq += 1
        job = BackgroundJob("bg-%04d" % self._seq, kind, coro_fn, timeout)
        self._jobs[job.id] = job
        self._order.append(job.id)
        job._task = asyncio.create_task(self._run(job))
        self.counters["submitted"] += 1
        return job

    async def _run(self, job: BackgroundJob) -> None:
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=job.timeout)
        except asyncio.TimeoutError:
            job.status = "timeout"
            job.error = "queue wait exceeded %.1fs" % job.timeout
            job.ended = time.time()
            self.counters["timeout"] += 1
            return
        try:
            job.started = time.time()
            job.status = "running"
            job.result = await asyncio.wait_for(job._fn(job), timeout=job.timeout)
            job.status = "done"
            self.counters["done"] += 1
        except asyncio.CancelledError:
            job.status = "cancelled"
            self.counters["cancelled"] += 1
            raise
        except asyncio.TimeoutError:
            job.status = "timeout"
            job.error = "execution exceeded %.1fs" % job.timeout
            self.counters["timeout"] += 1
        except Exception as exc:  # report, do not swallow
            job.status = "error"
            job.error = "%s: %s" % (type(exc).__name__, exc)
            self.counters["error"] += 1
        finally:
            job.ended = time.time()
            self._sem.release()

    async def run(self, kind: str, coro_fn, timeout: float = 120.0):
        """Submit and await; used by callers that need the value inline (tutor, summary)."""
        job = self.submit(kind, coro_fn, timeout)
        while job.status in ("pending", "running"):
            await asyncio.sleep(0.05)
        if job.status != "done":
            raise RuntimeError("%s %s: %s" % (kind, job.status, job.error or ""))
        return job.result

    # -- control -----------------------------------------------------------
    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if not job or job.status not in ("pending", "running"):
            return False
        if job._task:
            job._task.cancel()
        return True

    def get(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        return job.as_dict() if job else None

    def recent(self, n: int = 20) -> list[dict]:
        out = []
        for jid in reversed(self._order):
            job = self._jobs.get(jid)
            if job:
                out.append(job.as_dict())
            if len(out) >= n:
                break
        return out

    def snapshot(self) -> dict:
        active = [j.as_dict() for j in self._jobs.values() if j.status in ("pending", "running")]
        durations = sorted(
            (j.ended - j.started) for j in self._jobs.values()
            if j.started and j.ended
        )
        def q(p):
            if not durations:
                return None
            idx = min(len(durations) - 1, int(round(p * (len(durations) - 1))))
            return round(durations[idx], 3)
        waits = sorted((j.started - j.created) for j in self._jobs.values() if j.started)
        return {
            "active": active,
            "queue_depth": len(active),
            "counters": dict(self.counters),
            "exec_s": {"p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "n": len(durations)},
            "queue_wait_max_s": round(max(waits), 3) if waits else None,
            "lock": self.lock.stats(),
        }
