"""Unit tests for the evidence log protocol (no model, no GPU)."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.evidence import EvidenceLog, read_events, observable_prefix, FIELDS  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "s1.jsonl")
log = EvidenceLog(path, mode="public", session_id="sess-1")

e1 = log.emit("input.audio.chunk", modality="audio", source="browser", producer="gateway",
              arrival_timestamp=time.time(), client_seq=7,
              payload_ref=None, parent_event_ids=[])
e2 = log.emit("decision.drop", modality="audio", source="policy", producer="scheduler",
              arrival_timestamp=time.time(), decision_timestamp=time.time(), status="dropped",
              parent_event_ids=[e1["event_id"]])
log.close()
time.sleep(0.6)

events = read_events(path)
check("append-only: 2 lines", len(events) == 2, len(events))
check("schema: all fields present", all(set(FIELDS) <= set(e) for e in events))
check("schema version", all(e["schema_version"] == "gva-1" for e in events))
check("server_seq monotonic", [e["server_seq"] for e in events] == [1, 2])
check("unknown fields stay null", events[0]["capture_timestamp"] is None)
check("causality by id, not time", events[1]["parent_event_ids"] == [e1["event_id"]])
check("modality/source kept", events[0]["modality"] == "audio" and events[0]["source"] == "browser")

# past-only filter
now = time.time()
prefix = observable_prefix(events, now + 10)
check("past-only: cutoff includes earlier events", len(prefix) == 2)
check("past-only: cutoff excludes future",
      observable_prefix(events, events[0]["arrival_timestamp"] - 1) == [])

# backpressure: tiny queue must report a gap instead of silently dropping
log2 = EvidenceLog(os.path.join(tmp, "s2.jsonl"), mode="research", session_id="sess-2")
log2._q = __import__("queue").Queue(maxsize=1)
for i in range(5):
    log2.emit("input.audio.chunk", arrival_timestamp=time.time())
report = log2.gap_report()
check("backpressure recorded as gap", report["dropped_events"] >= 1, report)
log2.close()

# research mode allows payload refs; public mode never inlines blobs
check("research payload ref", "payload_ref" in FIELDS)
check("privacy: no inline blob field", "payload_blob" not in FIELDS)

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("evidence: all assertions passed")
