"""Unified context store: one session, one task/version space, one UI state.

Every model call (fast chat, planner, artifact) receives a **ContextSnapshot** built from
this store, so they see the same world state instead of their own private history. Models
do not share KV caches; they share semantic events and versioned references.

Versioning rules:
- a task has a monotonically increasing `version`;
- a background job records the version it started from;
- results are only committed if their version still equals the task's current version —
  a stale generation cannot overwrite a newer instruction or artifact.
"""
from __future__ import annotations

import time
import uuid


def _now() -> float:
    return round(time.time(), 3)


class Task:
    def __init__(self, kind: str, *, deadline_s: float = 300.0) -> None:
        self.task_id = "task-" + uuid.uuid4().hex[:8]
        self.kind = kind
        self.version = 1
        self.status = "pending"
        self.created = _now()
        self.deadline = self.created + deadline_s
        self.instruction = ""
        self.artifact_version = 0

    def as_dict(self) -> dict:
        return {"task_id": self.task_id, "kind": self.kind, "version": self.version,
                "status": self.status, "created": self.created, "deadline": self.deadline,
                "instruction": self.instruction[:200], "artifact_version": self.artifact_version}


class ContextStore:
    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or ("s" + uuid.uuid4().hex[:10])
        self.events: list[dict] = []          # semantic events only, bounded below
        self.max_events = 500
        self.ui_state: dict = {
            "page": "/", "panel": None, "selected_object": None,
            "canvas_version": 0, "params": {}, "last_action": None, "ts": None,
        }
        self.tasks: dict[str, Task] = {}
        self.artifact_ref: dict = {"id": None, "version": 0}
        self.project_context_ref = "project:glimiboo@head"

    # -- evidence ----------------------------------------------------------
    def record(self, kind: str, *, source: str, text: str = "", refs: dict | None = None,
               ts: float | None = None) -> dict:
        ev = {"id": "ev-" + uuid.uuid4().hex[:8], "kind": kind, "source": source,
              "text": (text or "")[:400], "refs": refs or {}, "ts": ts or _now()}
        self.events.append(ev)
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events:]
        return ev

    def record_ui(self, action: str, *, target: str | None = None, params: dict | None = None) -> dict:
        self.ui_state.update({"last_action": action, "ts": _now()})
        if target is not None:
            self.ui_state["selected_object"] = target
        if params:
            self.ui_state["params"].update(params)
        return self.record("ui", source="browser", text="%s %s" % (action, target or ""),
                           refs={"action": action, "target": target})

    def set_artifact(self, artifact_id: str, version: int) -> None:
        self.artifact_ref = {"id": artifact_id, "version": version}
        self.ui_state["canvas_version"] = version

    # -- tasks -------------------------------------------------------------
    def begin_task(self, kind: str, instruction: str, *, deadline_s: float = 300.0) -> Task:
        t = Task(kind, deadline_s=deadline_s)
        t.instruction = instruction
        t.artifact_version = self.artifact_ref["version"]
        self.tasks[t.task_id] = t
        self.record("task", source="harness", text="begin %s: %s" % (kind, instruction[:80]),
                    refs={"task_id": t.task_id, "version": t.version})
        return t

    def bump_task(self, task_id: str, instruction: str) -> Task | None:
        t = self.tasks.get(task_id)
        if t is None:
            return None
        t.version += 1
        t.instruction = instruction
        t.status = "pending"
        self.record("task", source="user", text="update v%d: %s" % (t.version, instruction[:80]),
                    refs={"task_id": task_id, "version": t.version})
        return t

    def commit_result(self, task_id: str, version: int, *, artifact_id: str = "",
                      artifact_version: int = 0) -> bool:
        """Reject stale results: only the current task version may publish."""
        t = self.tasks.get(task_id)
        if t is None or t.version != version or t.status in ("done", "cancelled"):
            if t is not None:
                self.record("task.reject", source="harness",
                            text="stale v%d (current v%d)" % (version, t.version),
                            refs={"task_id": task_id})
            return False
        t.status = "done"
        if artifact_id:
            t.artifact_version = artifact_version
            self.set_artifact(artifact_id, artifact_version)
        self.record("task.done", source="harness", text="commit v%d" % version,
                    refs={"task_id": task_id, "version": version})
        return True

    def cancel(self, task_id: str) -> bool:
        t = self.tasks.get(task_id)
        if t is None or t.status in ("done", "cancelled"):
            return False
        t.status = "cancelled"
        t.version += 1
        self.record("task.cancel", source="user", text="cancel %s" % task_id,
                    refs={"task_id": task_id, "version": t.version})
        return True

    # -- snapshots ---------------------------------------------------------
    def snapshot(self, *, task_id: str | None = None, cutoff: float | None = None,
                 max_events: int = 12) -> dict:
        cutoff = cutoff if cutoff is not None else _now()
        visible = [e for e in self.events if e["ts"] <= cutoff][-max_events:]
        t = self.tasks.get(task_id) if task_id else None
        return {
            "schema": "ctx-v1",
            "session_id": self.session_id,
            "task_id": t.task_id if t else None,
            "task_version": t.version if t else None,
            "context_snapshot_id": "ctx-" + uuid.uuid4().hex[:8],
            "observable_cutoff": cutoff,
            "scene_ref": {"ui": dict(self.ui_state)},
            "history_ref": {"events": [e["id"] for e in visible]},
            "artifact_ref": dict(self.artifact_ref),
            "artifact_version": self.artifact_ref["version"],
            "project_context_ref": self.project_context_ref,
            "input_evidence_ids": [e["id"] for e in visible],
            "recent": [{"kind": e["kind"], "source": e["source"], "text": e["text"][:160],
                        "ts": e["ts"]} for e in visible],
        }

    def render(self, snap: dict) -> str:
        """Compact text view of a snapshot for a model prompt."""
        lines = ["Session %s | task %s v%s | artifact %s v%s" % (
            snap["session_id"], snap["task_id"], snap["task_version"],
            snap["artifact_ref"]["id"], snap["artifact_version"])]
        ui = snap["scene_ref"]["ui"]
        lines.append("UI: page=%s panel=%s selected=%s canvas_v=%s last=%s" % (
            ui["page"], ui["panel"], ui["selected_object"], ui["canvas_version"], ui["last_action"]))
        for e in snap["recent"]:
            lines.append("- [%s/%s] %s" % (e["kind"], e["source"], e["text"]))
        return "\n".join(lines)
