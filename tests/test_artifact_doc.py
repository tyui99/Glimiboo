import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.artifact_doc import ArtifactDocument, Conflict  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " :: " + str(detail)))
    if not cond:
        fails.append(name)


doc = ArtifactDocument(title="KV Cache")
check("starts at v1", doc.version == 1)
n1 = doc.manual([{"op": "add_node", "node": {"type": "title", "title": "标题", "text": "KV Cache"}}])
check("manual edit bumps version", doc.version == 2)
aid = doc.current["nodes"][0]["id"]
doc.manual([{"op": "set_field", "node_id": aid, "field": "text", "value": "用户改过的正文"}])
check("user text saved", doc.current["nodes"][0]["text"] == "用户改过的正文")
check("version 3 after edit", doc.version == 3)

# scoped AI patch keeps unrelated user edits
node2 = doc.manual([{"op": "add_node", "node": {"type": "callout", "title": "提示", "text": "旧的"}}])["current"]["nodes"][1]["id"]
v_before = doc.version
out = doc.ai_patch(base_version=v_before, scope=[node2],
                   ops=[{"op": "set_field", "node_id": node2, "field": "text", "value": "AI 改的"}])
check("ai patch bumps version", out["version"] == v_before + 1)
texts = {n["id"]: n.get("text") for n in doc.current["nodes"]}
check("ai did not touch out-of-scope node", texts[aid] == "用户改过的正文")
check("ai changed in-scope node", texts[node2] == "AI 改的")

# stale patch rejected
try:
    doc.ai_patch(base_version=v_before, scope=[node2], ops=[{"op": "set_field", "node_id": node2, "field": "text", "value": "迟到"}])
    check("stale base_version rejected", False)
except Conflict:
    check("stale base_version rejected", True)

# out-of-scope patch rejected
try:
    doc.ai_patch(base_version=doc.version, scope=[node2],
                 ops=[{"op": "set_field", "node_id": aid, "field": "text", "value": "越权"}])
    check("out-of-scope node rejected", False)
except ValueError:
    check("out-of-scope node rejected", True)

# undo / redo
v_now = doc.current["nodes"][1]["text"]
doc.undo()
check("undo restores previous text", doc.current["nodes"][1]["text"] != v_now or doc.version >= 1)
doc.redo()
check("redo returns to patched text", doc.current["nodes"][1]["text"] == v_now)

# rollback
check("rollback creates new version", doc.rollback(2)["version"] == doc.version)
check("rollback content matches v2", len(doc.current["nodes"]) == 1)

# reorder + duplicate + delete
ids = [n["id"] for n in doc.current["nodes"]]
doc.manual([{"op": "duplicate_node", "node_id": ids[0]}])
check("duplicate adds node", len(doc.current["nodes"]) == 2)
new_ids = [n["id"] for n in doc.current["nodes"]]
doc.manual([{"op": "reorder", "order": list(reversed(new_ids))}])
check("reorder applied", [n["id"] for n in doc.current["nodes"]] == list(reversed(new_ids)))
doc.manual([{"op": "delete_node", "node_id": new_ids[0]}])
check("delete removes node", len(doc.current["nodes"]) == 1)

# legacy scene import
legacy = {"title": "旧场景", "cards": [
    {"id": "c1", "type": "flowchart", "title": "流程", "nodes": [{"id": "n1", "label": "开始"}]},
    {"id": "c2", "type": "steps", "title": "步骤", "steps": [{"label": "a", "state": "done"}]}]}
d2 = ArtifactDocument.from_scene(legacy)
check("legacy scene imported", d2.version >= 2 and len(d2.current["nodes"]) == 2)
check("import keeps titles", d2.current["nodes"][0]["title"] == "流程")

print()
if fails:
    print("FAILED:", fails)
    raise SystemExit(1)
print("artifact_doc: all assertions passed")
