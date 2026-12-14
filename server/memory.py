"""Bounded event memory (L1/L2) with deterministic retrieval.

Layers this implements:
  L0  frame/audio ring      — exists in `vision.VisualHistory` and the gateway buffers
  L1  recent interaction    — `recent()`: the last N events of a session
  L2  structured events     — `add()` with kind, timestamp, source, refs (turn id, frame ts)
  L3  long-term summary     — NOT implemented; `sessions.py` only keeps a truncated log

Design constraints:
- bounded by count per session, so a long call cannot grow memory without limit;
- retrieval is lexical + recency, deterministic, and returns the evidence (timestamps,
  refs) with the answer. When nothing matches it returns an empty list so the caller can
  say "no record" instead of inventing history;
- no model call here: keeping memory cheap is the point.
"""
from __future__ import annotations

import json
import time
from collections import deque

MAX_EVENTS = 400
MAX_TEXT = 400


class EventMemory:
    def __init__(self, max_events: int = MAX_EVENTS) -> None:
        self.max_events = max_events
        self._by_session: dict[str, deque] = {}
        self._seq = 0
        self.dropped = 0

    def add(self, session_id: str, kind: str, text: str, *, refs: dict | None = None,
            ts: float | None = None) -> dict:
        self._seq += 1
        ev = {"id": "ev-%05d" % self._seq, "session": session_id, "kind": kind,
              "t": round(ts or time.time(), 3), "text": (text or "")[:MAX_TEXT],
              "refs": refs or {}}
        q = self._by_session.setdefault(session_id, deque(maxlen=self.max_events))
        if len(q) == self.max_events:
            self.dropped += 1
        q.append(ev)
        return ev

    def recent(self, session_id: str, n: int = 12) -> list[dict]:
        q = self._by_session.get(session_id)
        return list(q)[-n:] if q else []

    def search(self, session_id: str, query: str, k: int = 5) -> list[dict]:
        """Lexical match with a recency tie-break. Empty list means 'not recorded'."""
        q = self._by_session.get(session_id)
        if not q or not query.strip():
            return []
        terms = [t for t in query.lower().replace("？", " ").replace("?", " ").split() if t]
        now = time.time()
        scored = []
        for ev in q:
            text = ev["text"].lower()
            hits = sum(1 for t in terms if t in text)
            if not hits:
                continue
            recency = max(0.0, 1.0 - (now - ev["t"]) / 3600.0)
            scored.append((hits + 0.25 * recency, ev))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ev for _, ev in scored[:k]]

    def stats(self, session_id: str | None = None) -> dict:
        if session_id:
            q = self._by_session.get(session_id)
            return {"session": session_id, "events": len(q) if q else 0,
                    "capacity": self.max_events, "dropped": self.dropped}
        return {"sessions": len(self._by_session),
                "events": sum(len(q) for q in self._by_session.values()),
                "capacity_per_session": self.max_events, "dropped": self.dropped}

    def clear(self, session_id: str) -> int:
        q = self._by_session.pop(session_id, None)
        return len(q) if q else 0

    def export(self, session_id: str) -> str:
        return json.dumps(self.recent(session_id, self.max_events), ensure_ascii=False)
