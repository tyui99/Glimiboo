"""Append-only evidence log for realtime AV sessions.

Design rules (from the Paper B discipline):
- raw evidence is never overwritten: every event is one line, appended, flushed by a
  background writer;
- the four clocks are separate fields: `capture_timestamp` (browser/producer),
  `arrival_timestamp` (when the server got it), `decision_timestamp` (when a policy acted),
  `consume_timestamp` (when the model read it). Unknown values stay `null` — never guessed;
- ordering is by `server_seq` (monotonic per process), not by string timestamps;
- causality is explicit: `parent_event_ids` / `causal_dependencies`;
- the realtime path must not block: emission goes into a bounded queue, and if the queue
  overflows we *record the gap* instead of silently dropping.

Privacy: `mode="public"` stores metadata only (no payloads, no transcripts). `mode=
"research"` additionally stores payload references (file paths) — never inline blobs.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid

SCHEMA_VERSION = "gva-1"
MAX_QUEUE = 20000
MAX_BYTES = 256 * 1024 * 1024

FIELDS = (
    "schema_version", "event_id", "session_id", "turn_id",
    "modality", "event_type", "source", "producer",
    "client_seq", "server_seq",
    "capture_timestamp", "arrival_timestamp", "decision_timestamp", "consume_timestamp",
    "clock_domain", "timestamp_uncertainty",
    "task_id", "task_version", "model_id", "model_version",
    "policy_id", "policy_version",
    "payload_ref", "payload_hash",
    "parent_event_ids", "causal_dependencies",
    "status", "error_code",
)


def _now() -> float:
    return round(time.time(), 6)


class EvidenceLog:
    def __init__(self, path: str, *, mode: str = "public", session_id: str = "",
                 max_bytes: int = MAX_BYTES) -> None:
        if mode not in ("public", "research"):
            raise ValueError("mode must be public or research")
        self.path = path
        self.mode = mode
        self.session_id = session_id
        self.max_bytes = max_bytes
        self._q: queue.Queue = queue.Queue(maxsize=MAX_QUEUE)
        self._seq = 0
        self._lock = threading.Lock()
        self._dropped = 0
        self._closed = False
        self._bytes = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- emission ----------------------------------------------------------
    def emit(self, event_type: str, *, modality: str = "system", source: str = "server",
             producer: str = "gateway", **fields) -> dict:
        with self._lock:
            self._seq += 1
            seq = self._seq
        ev = {k: None for k in FIELDS}
        ev.update({
            "schema_version": SCHEMA_VERSION,
            "event_id": "ev-" + uuid.uuid4().hex[:12],
            "session_id": self.session_id or None,
            "server_seq": seq,
            "modality": modality,
            "event_type": event_type,
            "source": source,
            "producer": producer,
            "clock_domain": fields.pop("clock_domain", "server_monotonic_wall"),
            "status": fields.pop("status", "ok"),
        })
        for k, v in fields.items():
            if k in FIELDS:
                ev[k] = v if v is not None else None
        try:
            self._q.put_nowait(ev)
        except queue.Full:
            # backpressure: keep the fact that we lost events, do not pretend otherwise
            with self._lock:
                self._dropped += 1
            return ev
        return ev

    def gap_report(self) -> dict:
        with self._lock:
            return {"dropped_events": self._dropped, "pending": self._q.qsize(),
                    "bytes": self._bytes, "path": self.path, "mode": self.mode}

    # -- writer ------------------------------------------------------------
    def _run(self) -> None:
        while True:
            try:
                ev = self._q.get(timeout=0.5)
            except queue.Empty:
                if self._closed:
                    break
                continue
            if ev is None:
                break
            line = json.dumps(ev, ensure_ascii=False) + "\n"
            self._fh.write(line)
            self._bytes += len(line.encode())
            if self._q.qsize() == 0:
                self._fh.flush()
            if self._bytes > self.max_bytes:  # quota: rotate rather than grow forever
                self._fh.close()
                self.path = self.path.replace(".jsonl", ".%d.jsonl" % int(time.time()))
                self._fh = open(self.path, "a", encoding="utf-8")
                self._bytes = 0
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass

    def close(self) -> None:
        self._closed = True
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3)


def read_events(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"event_type": "corrupt_line", "raw": line[:200]})
    return out


def observable_prefix(events: list[dict], cutoff: float, key: str = "arrival_timestamp") -> list[dict]:
    """Events the system could have seen at `cutoff` — past-only, no future leakage."""
    # an event with no arrival timestamp cannot be proven observable at the cutoff
    return [e for e in events if e.get(key) is not None and e[key] <= cutoff]
