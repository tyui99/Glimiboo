"""Unit tests for the unified harness and the tool planner (no model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.harness import Harness, FRAME_TTL_S
from server.memory import EventMemory
from server.planner import validate_plan, looks_like_action

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


class FakeArtifacts:
    def get(self, aid):
        return None


h = Harness(EventMemory(), FakeArtifacts())
check("harness: one session id", h.session_id.startswith("s-"))

h.record("user", "text", "帮我查一下 KV Cache")
h.record("assistant", "voice", "KV Cache 是键值缓存")
ctx = h.context("KV Cache")
check("context: includes session", h.session_id in ctx)
check("context: includes recent events", "KV Cache" in ctx)
check("context: marks missing frame", "no frame" in ctx.lower())

class Img:
    width = 640
    height = 360

h.update_frame(Img(), "screen", 0.12)
check("frame: fresh right after capture", h.frame_is_fresh())
check("frame: context mentions it", "fresh frame" in h.context())
h._last_frame["t"] -= (FRAME_TTL_S + 5)
check("frame: stale after TTL", not h.frame_is_fresh())
check("context: stale frame flagged", "stale" in h.context().lower())

h.set_artifact({"id": "art-1", "kind": "scene", "title": "KV", "version": 2})
check("artifact: recorded in context", "art-1" in h.context())

old = h.session_id
h.new_session()
check("session: rotation changes id", h.session_id != old)
check("session: context no longer has artifact", "art-1" not in h.context())

# planner validation
ok, err = validate_plan({"calls": [{"tool": "calc", "args": "1+1"}]})
check("plan: accepts calc", ok and not err)
bad, err = validate_plan({"calls": [{"tool": "shell", "args": "rm -rf /"}]})
check("plan: rejects unknown tool", bad is None and "unknown tool" in err)
bad, err = validate_plan({"calls": [{"tool": "calc", "args": 5}]})
check("plan: rejects non-string args", bad is None)
bad, err = validate_plan({"calls": [{"tool": "calc", "args": "1"}, {"tool": "calc", "args": "2", "depends_on": [5]}]})
check("plan: rejects forward dependency", bad is None)
check("plan: empty plan allowed", validate_plan({"calls": []})[0] == [])
check("gate: math is actionable", looks_like_action("帮我算一下 123×456"))
check("gate: chat is not actionable", not looks_like_action("你好，介绍一下你自己"))

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("harness+planner: all assertions passed")
