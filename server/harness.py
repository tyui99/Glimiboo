"""Unified harness: one session, one event stream, one context for every input.

The problem this fixes: voice (duplex), typed text (small model), vision (MiniCPM), tools
and the canvas each had their own little history, so the assistant behaved like several
unrelated bots.

Design:
- **One session id** for the whole app (single-user gateway). WS, HTTP streaming, tools
  and artifacts all write to it. `new_session()` rotates it.
- **One event log** (`EventMemory`) with source tags: `voice | text | vision | tool | canvas`.
  The log is the shared truth; models keep their own KV caches and never exchange tensors.
- **One context builder**: recent events + lexical retrieval + active artifact + latest
  frame freshness, capped by characters so it cannot blow up the prompt.
- **Vision stays evidence-based**: the text model never "sees" pixels; the harness either
  routes the question to the vision-capable model with the actual frame, or injects the
  frame's metadata/freshness and lets the text model say it cannot see.
"""
from __future__ import annotations

import json
import time

CONTEXT_BUDGET = 2400
RECENT_EVENTS = 8
RELEVANT_EVENTS = 4
FRAME_TTL_S = 20.0

PROJECT_BLURB = (
    "Project: local-omni — a local-first realtime omni assistant. Realtime audio/video "
    "runs on MiniCPM-o 4.5 duplex; typed chat and teaching artifacts run on a separate "
    "small text model; tools are permissioned and read-only unless stated. "
    "The user is the owner of this machine and is testing the live system."
)


class Harness:
    def __init__(self, memory, artifacts, sessions=None) -> None:
        self.memory = memory
        self.artifacts = artifacts
        self.sessions = sessions
        self.session_id = self._new_id()
        self.created = time.time()
        self.active_artifact: dict = {"id": None, "kind": None, "title": None, "version": None}
        self._last_frame: dict | None = None

    # -- session -----------------------------------------------------------
    _seq = 0

    @classmethod
    def _new_id(cls) -> str:
        cls._seq += 1
        return "s-" + time.strftime("%Y%m%d-%H%M%S") + "-%02d" % (cls._seq % 100)

    def new_session(self) -> str:
        self.session_id = self._new_id()
        self.created = time.time()
        self.active_artifact = {"id": None, "kind": None, "title": None, "version": None}
        self._last_frame = None
        self.record("session", "system", "session rotated")
        return self.session_id

    # -- events ------------------------------------------------------------
    def record(self, kind: str, source: str, text: str, refs: dict | None = None) -> dict:
        ev = self.memory.add(self.session_id, kind, text, refs={"source": source, **(refs or {})})
        return ev

    def record_voice_turn(self, text: str, *, audio_s: float, rtf: float | None) -> None:
        if text:
            self.record("assistant", "voice", text, refs={"audio_s": audio_s, "rtf": rtf})

    def record_tool(self, name: str, args: str, task_id: str, status: str, summary: str = "") -> None:
        self.record("tool", "tool", "%s(%s) -> %s %s" % (name, args[:120], status, summary[:200]),
                    refs={"task": task_id, "tool": name, "status": status})

    # -- vision ------------------------------------------------------------
    def update_frame(self, frame, mode: str, diff: float | None) -> dict:
        self._last_frame = {"frame": frame, "mode": mode, "t": time.time(),
                            "diff": None if diff is None else round(diff, 4)}
        self.record("visual", "vision", "frame captured (%s, diff=%s)" % (mode, diff),
                    refs={"mode": mode})
        return self._last_frame

    def frame_age_s(self) -> float | None:
        if not self._last_frame:
            return None
        return round(time.time() - self._last_frame["t"], 1)

    def frame(self):
        return self._last_frame["frame"] if self._last_frame else None

    def frame_is_fresh(self) -> bool:
        age = self.frame_age_s()
        return age is not None and age <= FRAME_TTL_S

    # -- context -----------------------------------------------------------
    def context(self, query: str = "", *, include_frame: bool = True) -> str:
        parts = [PROJECT_BLURB, "Session: %s (started %.0f s ago)" % (
            self.session_id, time.time() - self.created)]

        recent = self.memory.recent(self.session_id, RECENT_EVENTS)
        if recent:
            lines = []
            for ev in recent[:-1] if query else recent:
                age = int(time.time() - ev["t"])
                lines.append("- [%s %s %ds] %s" % (ev["kind"], ev["refs"].get("source", "?"), age,
                                                   ev["text"][:180]))
            parts.append("Recent events (newest last):\n" + "\n".join(lines))

        if query:
            hits = self.memory.search(self.session_id, query, RELEVANT_EVENTS)
            if hits:
                parts.append("Relevant earlier events:\n" + "\n".join(
                    "- [%s %ds] %s" % (h["kind"], int(time.time() - h["t"]), h["text"][:180])
                    for h in hits))

        if self.active_artifact["id"]:
            parts.append("Active artifact: %s (%s v%s) — use the canvas commands to modify it."
                         % (self.active_artifact["title"], self.active_artifact["kind"],
                            self.active_artifact["version"]))

        if include_frame:
            age = self.frame_age_s()
            if age is None:
                parts.append("Visual: no frame captured in this session.")
            elif age > FRAME_TTL_S:
                parts.append("Visual: last frame is %.0f s old (stale, do not describe it as "
                             "current)." % age)
            else:
                parts.append("Visual: a fresh frame exists (%.0f s old, source %s)." % (
                    age, self._last_frame["mode"]))

        text = "\n\n".join(parts)
        if len(text) > CONTEXT_BUDGET:
            text = text[-CONTEXT_BUDGET:]
        return text

    # -- artifacts ---------------------------------------------------------
    def set_artifact(self, rec: dict) -> None:
        self.active_artifact = {"id": rec["id"], "kind": rec["kind"],
                                "title": rec.get("title"), "version": rec.get("version")}
        self.record("canvas", "canvas", "artifact %s v%s (%s)" % (rec["id"], rec.get("version"), rec["kind"]),
                    refs={"artifact": rec["id"], "version": rec.get("version")})

    def state(self) -> dict:
        return {"session_id": self.session_id, "age_s": round(time.time() - self.created, 1),
                "events": self.memory.stats(self.session_id),
                "frame_age_s": self.frame_age_s(), "frame_fresh": self.frame_is_fresh(),
                "active_artifact": self.active_artifact,
                "recent": self.memory.recent(self.session_id, 6)}
