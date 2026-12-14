"""Unified tool runtime: one registry, one lifecycle, both chat and voice paths.

Lifecycle: requested -> validated -> authorized -> admitted -> scheduled -> running ->
committed | failed | cancelled. A fast intent route may skip *planning*, never the
permission/validation/commit checks.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

STATUSES = ("requested", "validated", "authorized", "admitted", "scheduled", "running",
            "committed", "failed", "cancelled")


class ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolSpec:
    name: str
    version: str = "1"
    description: str = ""
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)
    permission_scope: str = "public"
    execution_mode: str = "sync"          # sync | job
    timeout_s: float = 30.0
    side_effects: str = "none"            # none | canvas | session
    cancel_policy: str = "cooperative"
    handler: Callable[..., Any] | None = None


class ToolCall:
    def __init__(self, name: str, args: dict, *, session_id: str, task_id: str | None = None,
                 version: int = 1) -> None:
        self.call_id = "call-" + uuid.uuid4().hex[:8]
        self.name = name
        self.args = args
        self.session_id = session_id
        self.task_id = task_id
        self.version = version
        self.status = "requested"
        self.result: Any = None
        self.error: str | None = None
        self.t0 = time.time()
        self.trace: list[tuple[str, float]] = []

    def move(self, status: str) -> None:
        if status not in STATUSES:
            raise ValueError("bad status " + status)
        self.status = status
        self.trace.append((status, round(time.time() - self.t0, 3)))

    def as_dict(self) -> dict:
        return {"call_id": self.call_id, "name": self.name, "args": self.args,
                "status": self.status, "result": self.result, "error": self.error,
                "task_id": self.task_id, "task_version": self.version,
                "elapsed_s": round(time.time() - self.t0, 3),
                "trace": [{"status": s, "t": t} for s, t in self.trace]}


class ToolRuntime:
    def __init__(self, *, scope: str = "public") -> None:
        self.scope = scope
        self.registry: dict[str, ToolSpec] = {}
        self.calls: dict[str, ToolCall] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.handler is None:
            raise ValueError("tool needs a handler: " + spec.name)
        self.registry[spec.name] = spec

    def describe(self) -> list[dict]:
        return [{"name": s.name, "version": s.version, "description": s.description,
                 "execution_mode": s.execution_mode, "permission_scope": s.permission_scope,
                 "side_effects": s.side_effects}
                for s in self.registry.values()]

    def _validate(self, spec: ToolSpec, args: dict) -> None:
        required = (spec.input_schema or {}).get("required") or []
        for key in required:
            if key not in args:
                raise ToolError("invalid_args", "missing argument: %s" % key)
        if spec.execution_mode == "sync" and spec.timeout_s <= 0:
            raise ToolError("invalid_spec", "sync tool needs a positive timeout")

    def invoke(self, name: str, args: dict, *, session_id: str,
               task_id: str | None = None, version: int = 1) -> ToolCall:
        call = ToolCall(name, args, session_id=session_id, task_id=task_id, version=version)
        self.calls[call.call_id] = call
        spec = self.registry.get(name)
        if spec is None:
            call.move("failed")
            call.error = "unknown tool: %s" % name
            return call
        call.move("validated")
        try:
            self._validate(spec, args)
        except ToolError as exc:
            call.move("failed"); call.error = "%s: %s" % (exc.code, exc.message)
            return call
        call.move("authorized")
        if spec.permission_scope not in ("public", self.scope):
            call.move("failed"); call.error = "permission denied for scope %s" % spec.permission_scope
            return call
        call.move("admitted")
        call.move("scheduled")
        call.move("running")
        try:
            call.result = spec.handler(**args)
            call.move("committed")
        except ToolError as exc:
            call.move("failed"); call.error = "%s: %s" % (exc.code, exc.message)
        except Exception as exc:
            call.move("failed"); call.error = "%s: %s" % (type(exc).__name__, exc)
        return call
