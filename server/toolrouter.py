"""Async tool router: every tool call is a task with an id, progress, timeout, cancel.

Split of duties:
- CPU-only tools (calc/find/ls/read/search) run in the thread pool; they never touch the
  audio loop and cannot be preempted mid-read, but they are bounded (line/file/hit caps).
- Model-backed work (`summarize`, tutor generation) goes through `ResourceManager`, which
  serialises it with background priority behind realtime turns.

The router keeps an audit line per task (who asked, what, duration, outcome) so tool use
is traceable after the fact.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

DEFAULT_TIMEOUT = {"calc": 2.0, "find": 20.0, "ls": 5.0, "read": 5.0,
                   "search": 20.0, "summarize": 180.0}

CPU_TOOLS = {"calc", "find", "ls", "read", "search"}


class ToolTask:
    def __init__(self, name: str, args: str, audit_path: str) -> None:
        self.id = "tool-" + uuid.uuid4().hex[:8]
        self.name = name
        self.args = args
        self.status = "pending"
        self.created = time.time()
        self.started: float | None = None
        self.ended: float | None = None
        self.result = None
        self.error = None
        self.progress: dict = {}
        self._task: asyncio.Task | None = None
        self._audit = audit_path

    def as_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "args": self.args, "status": self.status,
                "queued_s": round((self.started or time.time()) - self.created, 3),
                "exec_s": round(self.ended - self.started, 3) if self.started and self.ended else None,
                "progress": self.progress, "result": self.result, "error": self.error}

    def audit(self) -> None:
        try:
            with open(self._audit, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": round(time.time(), 3), "id": self.id, "name": self.name,
                                     "args": self.args[:200], "status": self.status,
                                     "exec_s": self.as_dict()["exec_s"]}, ensure_ascii=False) + "\n")
        except OSError:
            pass


class ToolRouter:
    def __init__(self, registry, resources, engine, audit_path: str, max_concurrent: int = 2,
                 text_backend=None) -> None:
        self.registry = registry
        self.resources = resources
        self.engine = engine
        self.text = text_backend
        self.audit_path = audit_path
        self.tasks: dict[str, ToolTask] = {}
        self._slots = asyncio.Semaphore(max_concurrent)   # CPU tool concurrency cap
        self._order: list[str] = []
        self.counters = {"submitted": 0, "done": 0, "error": 0, "cancelled": 0, "timeout": 0}

    # -- public ------------------------------------------------------------
    def submit(self, name: str, args: str) -> ToolTask:
        task = ToolTask(name, args, self.audit_path)
        self.tasks[task.id] = task
        self._order.append(task.id)
        self.counters["submitted"] += 1
        task._task = asyncio.create_task(self._run(task))
        return task

    def cancel(self, task_id: str) -> bool:
        task = self.tasks.get(task_id)
        if not task or task.status not in ("pending", "running"):
            return False
        if task._task:
            task._task.cancel()
        task.status = "cancelled"
        task.ended = time.time()
        self.counters["cancelled"] += 1
        task.audit()
        return True

    def get(self, task_id: str) -> dict | None:
        task = self.tasks.get(task_id)
        return task.as_dict() if task else None

    def recent(self, n: int = 10) -> list[dict]:
        return [self.tasks[t].as_dict() for t in self._order[-n:] if t in self.tasks]

    def stats(self) -> dict:
        execs = sorted(t.ended - t.started for t in self.tasks.values()
                       if t.started and t.ended)
        def q(p):
            if not execs:
                return None
            return round(execs[min(len(execs) - 1, int(round(p * (len(execs) - 1))))], 3)
        return {"counters": dict(self.counters),
                "exec_s": {"p50": q(0.5), "p95": q(0.95), "p99": q(0.99), "n": len(execs)},
                "active": sum(1 for t in self.tasks.values() if t.status in ("pending", "running"))}

    # -- execution ---------------------------------------------------------
    async def _run(self, task: ToolTask) -> None:
        timeout = DEFAULT_TIMEOUT.get(task.name, 30.0)
        try:
            task.started = time.time()
            task.status = "running"
            if task.name in CPU_TOOLS:
                async with self._slots:
                    res = await asyncio.wait_for(
                        asyncio.to_thread(self.registry.execute, task.name, task.args),
                        timeout=timeout)
            elif task.name == "summarize":
                res = await asyncio.wait_for(self._summarize(task), timeout=timeout)
            else:
                raise ValueError("unknown tool: %s" % task.name)
            task.result = res
            task.status = "done" if res.get("ok") else "error"
            if not res.get("ok"):
                task.error = res.get("error")
            self.counters["done" if res.get("ok") else "error"] += 1
        except asyncio.TimeoutError:
            task.status = "timeout"
            task.error = "exceeded %.1fs" % timeout
            self.counters["timeout"] += 1
        except asyncio.CancelledError:
            task.status = "cancelled"
            self.counters["cancelled"] += 1
            raise
        except Exception as exc:  # tool failure is reported, never swallowed
            task.status = "error"
            task.error = "%s: %s" % (type(exc).__name__, exc)
            self.counters["error"] += 1
        finally:
            task.ended = time.time()
            task.audit()

    async def _summarize(self, task: ToolTask) -> dict:
        """Read a text file (bounded) and summarise it with the shared text model."""
        path = task.args.strip()
        if not path:
            return {"ok": False, "error": "usage: /summarize <path>"}
        read = self.registry.execute("read", "%s 1 200" % path)
        if not read.get("ok"):
            return read
        text = read["result"]["text"][:6000]
        task.progress = {"stage": "read", "chars": len(text)}

        async def call(_job):
            task.progress = {"stage": "model"}
            prompt = ("Summarise the following file in 5 short bullet points, in the same "
                      "language as the file. Do not invent facts.\\n\\n" + text)
            res = await asyncio.to_thread(self.text.complete, prompt, 400)
            return {"text": res["text"]}

        task.progress = {"stage": "queued"}
        out = await self.resources.run("summarize", call, timeout=175.0)
        return {"ok": True, "result": {"path": path, "summary": out["text"]}}
