import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.tool_runtime import ToolError, ToolRuntime, ToolSpec  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


rt = ToolRuntime(scope="public")
rt.register(ToolSpec(name="echo", description="echo", input_schema={"required": ["text"]},
                     handler=lambda text: {"echo": text}))
rt.register(ToolSpec(name="denied", permission_scope="internal",
                     handler=lambda: "nope"))
rt.register(ToolSpec(name="boom", handler=lambda: (_ for _ in ()).throw(ToolError("bad", "nope"))))

c1 = rt.invoke("echo", {"text": "hi"}, session_id="s1")
check("happy path commits", c1.status == "committed" and c1.result == {"echo": "hi"})
check("trace records lifecycle",
      [s for s, _ in c1.trace][:3] == ["validated", "authorized", "admitted"])
check("all statuses are from the enum", all(s in __import__("server.tool_runtime", fromlist=["STATUSES"]).STATUSES for s, _ in c1.trace))

c2 = rt.invoke("echo", {}, session_id="s1")
check("missing arg fails validation", c2.status == "failed" and "invalid_args" in c2.error)
c3 = rt.invoke("nope", {}, session_id="s1")
check("unknown tool fails", c3.status == "failed")
c4 = rt.invoke("denied", {}, session_id="s1")
check("permission scope enforced", c4.status == "failed" and "permission" in c4.error)
c5 = rt.invoke("boom", {}, session_id="s1")
check("handler error surfaces as failed", c5.status == "failed" and "bad" in c5.error)
check("describe exposes contracts", {"name", "permission_scope", "execution_mode"} <= set(rt.describe()[0]))

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("tool runtime: all assertions passed")
