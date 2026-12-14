"""Unit tests for the unified context store (no model)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.context import ContextStore  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


cs = ContextStore("sess-a")
cs.record("speech", source="asr", text="我的屏幕上是什么")
cs.record_ui("click", target="card-2")
snap = cs.snapshot()
required = ["session_id", "task_id", "task_version", "context_snapshot_id",
            "observable_cutoff", "scene_ref", "history_ref", "artifact_ref",
            "artifact_version", "project_context_ref", "input_evidence_ids"]
check("snapshot has every required field", all(k in snap for k in required))
check("snapshot carries UI selection", snap["scene_ref"]["ui"]["selected_object"] == "card-2")
check("snapshot is past-only", all(e["ts"] <= snap["observable_cutoff"] for e in snap["recent"]))

# two models asking at the same time see the same world state
snap_a = cs.snapshot()
snap_b = cs.snapshot()
check("same semantic state for two consumers",
      [e["text"] for e in snap_a["recent"]] == [e["text"] for e in snap_b["recent"]])

# task versioning
t = cs.begin_task("artifact", "解释 KV Cache")
check("task starts at v1", t.version == 1)
cs.bump_task(t.task_id, "改成对比图")
check("version bumps on new instruction", cs.tasks[t.task_id].version == 2)
check("stale commit rejected", cs.commit_result(t.task_id, 1) is False)
check("current commit accepted",
      cs.commit_result(t.task_id, 2, artifact_id="art-1", artifact_version=3) is True)
check("artifact ref updated", cs.artifact_ref == {"id": "art-1", "version": 3})
check("double commit rejected", cs.commit_result(t.task_id, 2) is False)

# cancel invalidates in-flight work
t2 = cs.begin_task("html", "做一个模拟器")
cs.cancel(t2.task_id)
check("cancelled task rejects commit", cs.commit_result(t2.task_id, t2.version) is False)

# isolation between visitors
other = ContextStore("sess-b")
check("sessions isolated", other.snapshot()["recent"] == [] and other.artifact_ref["id"] is None)
check("no shared task ids", all(tid not in other.tasks for tid in cs.tasks))

# bounded history
for i in range(700):
    cs.record("tick", source="test", text=str(i))
check("events bounded", len(cs.events) == cs.max_events)

# prompt rendering includes UI + task
text = cs.render(cs.snapshot(task_id=t.task_id))
check("render includes task version", "task" in text and "v2" in text)
check("render includes UI state", "UI:" in text and "art-1" in text)

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("context: all assertions passed")
