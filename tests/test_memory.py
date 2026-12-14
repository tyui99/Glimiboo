"""Unit tests for the bounded event memory (no model, deterministic)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.memory import EventMemory

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


m = EventMemory(max_events=5)
for i in range(7):
    m.add("s1", "speech", "第 %d 段内容 about elevator" % i)
check("bounded: keeps capacity", len(m.recent("s1", 99)) == 5, len(m.recent("s1", 99)))
check("bounded: drop counted", m.dropped == 2, m.dropped)
check("recent: newest last", "第 6 段" in m.recent("s1", 1)[0]["text"])

m.add("s1", "tool", "find MiniCPM-o docs returned 3 hits", refs={"task": "tool-1"})
hit = m.search("s1", "MiniCPM-o docs")
check("search: finds tool event", hit and hit[0]["kind"] == "tool", hit)
check("search: keeps evidence refs", hit and hit[0]["refs"].get("task") == "tool-1")
check("search: miss returns empty (no invention)", m.search("s1", "quantum banana") == [])
check("search: other session isolated", m.search("s2", "MiniCPM-o") == [])

m2 = EventMemory(max_events=3)
m2.add("a", "visual", "screen shows loss 0.42")
m2.add("b", "visual", "camera shows a door")
check("isolation: session a only", len(m2.search("a", "loss")) == 1 and m2.search("b", "loss") == [])
check("stats: per session", m2.stats("a")["events"] == 1)
check("clear: removes session", m2.clear("a") == 1 and m2.recent("a") == [])

big = EventMemory(max_events=400)
for i in range(1200):
    big.add("long", "speech", "tick %d" % i)
check("long call: memory bounded", big.stats("long")["events"] == 400, big.stats("long"))
check("long call: drop counter grows", big.dropped == 800, big.dropped)

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("memory: all assertions passed")
