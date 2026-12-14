"""Background job registry: async artifact work with versioning, progress and cancel.

Jobs run in a thread pool so the realtime audio path never waits on a 30–80 s generation.
A job records the task version it started from; publishing checks the version again, so a
job that lost a race cannot overwrite newer state.
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid


class Job:
    def __init__(self, *, session_id: str, task_id: str, task_version: int,
                 kind: str, args: str, deadline_s: float = 300.0) -> None:
        self.job_id = "job-" + uuid.uuid4().hex[:8]
        self.session_id = session_id
        self.task_id = task_id
        self.task_version = task_version
        self.kind = kind
        self.args = args
        self.status = "queued"
        self.progress = 0
        self.created = time.time()
        self.deadline = self.created + deadline_s
        self.result = None
        self.error = None
        self.cancelled = threading.Event()

    def as_dict(self) -> dict:
        return {"job_id": self.job_id, "kind": self.kind, "args": self.args[:120],
                "status": self.status, "progress": self.progress,
                "task_id": self.task_id, "task_version": self.task_version,
                "created": self.created, "deadline": self.deadline,
                "result": self.result if self.status == "done" else None,
                "error": self.error}


class JobRegistry:
    def __init__(self, max_jobs: int = 200, max_concurrent: int = 2) -> None:
        self.jobs: dict[str, Job] = {}
        self.order: list[str] = []
        self.max_jobs = max_jobs
        self.sem = asyncio.Semaphore(max_concurrent)

    def create(self, **kw) -> Job:
        job = Job(**kw)
        self.jobs[job.job_id] = job
        self.order.append(job.job_id)
        while len(self.order) > self.max_jobs:
            old = self.order.pop(0)
            self.jobs.pop(old, None)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None or job.status in ("done", "cancelled", "failed"):
            return False
        job.cancelled.set()
        job.status = "cancelled"
        return True

    def expired(self) -> list[str]:
        now = time.time()
        return [j.job_id for j in self.jobs.values()
                if j.status in ("queued", "running") and now > j.deadline]
