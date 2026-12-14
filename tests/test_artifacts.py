"""Unit tests for the artifact store and HTML sandbox rules (no model, no network)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.artifacts import ArtifactStore
from server.tutor_service import validate_html, inject_csp, validate_scene

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


tmp = tempfile.mkdtemp()
store = ArtifactStore(tmp)

scene = {"id": "s1", "title": "t", "cards": [
    {"id": "c1", "type": "steps", "title": "s", "steps": [{"id": "a", "label": "one", "state": "todo"}]}]}
rec = store.create("demo", "scene", [{"id": "b1", "type": "scene", "scene": scene}])
check("artifact: created v1", rec["version"] == 1 and len(rec["blocks"]) == 1)

html = "<!doctype html><html><head><title>x</title></head><body><input type=range></body></html>"
check("html: valid document", validate_html(html) == [])
check("html: rejects external script",
      any("forbidden" in e for e in validate_html(html.replace("</body>", '<script src="https://x/y.js"></script></body>'))))
check("html: rejects fetch",
      any("forbidden" in e for e in validate_html(html.replace("</body>", "<script>fetch('/x')</script></body>"))))
check("html: rejects incomplete", validate_html("<div>hi</div>") != [])

csp = inject_csp(html)
check("html: csp injected into head", "Content-Security-Policy" in csp and csp.index("Content-Security-Policy") < csp.index("<body"))
check("html: csp blocks network by default", "default-src 'none'" in csp)

v2 = store.update(rec["id"], blocks=[{"id": "b1", "type": "scene", "scene": scene},
                                     {"id": "b2", "type": "html", "html": html}],
                  note="add html")
check("artifact: version bumped", v2["version"] == 2 and len(v2["blocks"]) == 2)
check("artifact: history kept", len(v2["versions"]) == 1 and v2["versions"][0]["version"] == 1)

v3 = store.update(rec["id"], title="renamed", note="title only")
check("artifact: title update keeps blocks", v3["title"] == "renamed" and len(v3["blocks"]) == 2)

rb = store.rollback(rec["id"], 1)
check("artifact: rollback restores blocks", len(rb["blocks"]) == 1 and rb["version"] == 4)

try:
    store.update(rec["id"], blocks=[{"id": "b9", "type": "html", "html": "not html"}])
    check("artifact: invalid html rejected", False)
except ValueError:
    check("artifact: invalid html rejected", True)

try:
    store.update(rec["id"], blocks=[{"id": "b9", "type": "video", "src": "x"}])
    check("artifact: unknown block type rejected", False)
except ValueError:
    check("artifact: unknown block type rejected", True)

listed = store.list()
check("artifact: listed once", len(listed) == 1 and listed[0]["id"] == rec["id"])
check("artifact: delete works", store.delete(rec["id"]) and store.get(rec["id"]) is None)

# history is bounded
big = store.create("bounded", "scene", [{"id": "b1", "type": "scene", "scene": scene}])
for i in range(20):
    store.update(big["id"], blocks=[{"id": "b1", "type": "scene", "scene": dict(scene, title="v%d" % i)}])
check("artifact: history bounded to 12", len(store.get(big["id"])["versions"]) == 12)

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("artifacts: all assertions passed")
