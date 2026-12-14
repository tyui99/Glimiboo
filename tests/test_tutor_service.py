"""Unit tests for the tutor service's deterministic half (no model, no network).

Covers: safe expression evaluation, curve computation, schema validation, patch
application with id preservation, and patch rejection of unknown ids / bad states.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.tools import evaluate_expression, _calc
from server.tutor_service import (validate_scene, compute_curve, TutorService,
                                  _extract_json)

failures = []


def check(name, cond, detail=""):
    if cond:
        print("ok   %s" % name)
    else:
        failures.append(name)
        print("FAIL %s %s" % (name, detail))


# --- arithmetic -------------------------------------------------------------
check("expr: precedence", evaluate_expression("2*x+1", {"x": 3}) == 7.0)
check("expr: refuses calls", _calc("__import__('os').system('id')")["ok"] is False)
check("expr: refuses huge pow", _calc("2**99999")["ok"] is False)
check("expr: division by zero", _calc("1/0")["ok"] is False)

# --- curves ----------------------------------------------------------------
pts = compute_curve("x*x", 0, 2, 5)
check("curve: 5 points", len(pts) == 5, str(len(pts)))
check("curve: deterministic", pts[0] == {"x": 0.0, "y": 0.0} and pts[-1] == {"x": 2.0, "y": 4.0}, str(pts))
try:
    compute_curve("x if x else 0", 0, 1, 3)
    check("curve: refuses ternary", False)
except ValueError:
    check("curve: refuses ternary", True)

# --- schema ----------------------------------------------------------------
good = {
    "id": "s", "title": "t",
    "cards": [
        {"id": "c1", "type": "flowchart", "title": "f",
         "nodes": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "edges": [["a", "b"]]},
        {"id": "c2", "type": "timeline", "title": "t", "events": [{"t": "0 s", "label": "start"}]},
        {"id": "c3", "type": "curve", "title": "c", "expr": "x+1", "x_range": [0, 4], "n": 5},
        {"id": "c4", "type": "steps", "title": "s", "steps": [{"id": "s1", "label": "one", "state": "todo"}]},
    ],
}
scene = json.loads(json.dumps(good))
errs = validate_scene(scene)
check("schema: valid scene, expr expanded", not errs and len(scene["cards"][2]["points"]) == 5, str(errs))

bad_edge = json.loads(json.dumps(good))
bad_edge["cards"][0]["edges"] = [["a", "zzz"]]
check("schema: unknown edge target rejected", any("unknown node" in e for e in validate_scene(bad_edge)))

bad_type = json.loads(json.dumps(good))
bad_type["cards"][0]["type"] = "video"
check("schema: unknown card type rejected", any("unsupported type" in e for e in validate_scene(bad_type)))

dup = json.loads(json.dumps(good))
dup["cards"].append(json.loads(json.dumps(dup["cards"][0])))
check("schema: duplicate card id rejected", any("duplicate card id" in e for e in validate_scene(dup)))

bad_state = json.loads(json.dumps(good))
bad_state["cards"][3]["steps"][0]["state"] = "exploded"
check("schema: bad step state rejected", any("bad step state" in e for e in validate_scene(bad_state)))

# --- patch application ------------------------------------------------------
svc = TutorService(engine=None, resources=None)
base = json.loads(json.dumps(good))
base["cards"][2]["points"] = compute_curve("x+1", 0, 4, 5)
patched = svc._apply_patch(base, {"node_label": {"card_id": "c1", "node_id": "b", "label": "B2"},
                                  "step_state": {"card_id": "c4", "step_id": "s1", "state": "done"},
                                  "curve_expr": {"card_id": "c3", "expr": "x*x", "x_range": [0, 2], "n": 5}})
check("patch: node label changed, ids kept",
      patched["cards"][0]["nodes"][1]["label"] == "B2"
      and [n["id"] for n in patched["cards"][0]["nodes"]] == ["a", "b"])
check("patch: step state flipped", patched["cards"][3]["steps"][0]["state"] == "done")
check("patch: curve recomputed deterministically",
      patched["cards"][2]["points"][-1] == {"x": 2.0, "y": 4.0}, str(patched["cards"][2]["points"][-1]))
check("patch: untouched card unchanged",
      patched["cards"][1]["events"][0]["label"] == "start")

# --- json extraction --------------------------------------------------------
check("json: extracts from prose", _extract_json('here: {"a": {"b": "}"}} done') == {"a": {"b": "}"}})
check("json: none when absent", _extract_json("no json here") is None)

print()
if failures:
    print("FAILED:", failures)
    raise SystemExit(1)
print("tutor_service: all assertions passed")
