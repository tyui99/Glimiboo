"""Editable artifact document: stable node ids, version snapshots, undo/redo, scoped patches.

The old system generated a new artifact every time. This model keeps one document per
canvas, mutates it by node id, and stores a full snapshot per version so edits are
reversible and user changes survive an AI patch that only touches the selected nodes.
"""
from __future__ import annotations

import copy
import time
import uuid

NODE_TYPES = ("title", "text", "stat", "list", "steps", "table", "callout", "chart", "html")


def _nid() -> str:
    return "n-" + uuid.uuid4().hex[:6]


class Conflict(Exception):
    """base_version does not match the document's current version."""


class ArtifactDocument:
    def __init__(self, *, doc_id: str | None = None, title: str = "未命名", kind: str = "cards") -> None:
        self.doc_id = doc_id or ("doc-" + uuid.uuid4().hex[:8])
        self.kind = kind
        self.versions: list[dict] = []
        self.cursor = -1          # index into versions (undo/redo pointer)
        self._append({"title": title, "nodes": [], "design_tokens": {}, "source": "created",
                      "actor": "system"})

    # -- state -------------------------------------------------------------
    @property
    def version(self) -> int:
        return len(self.versions)

    @property
    def current(self) -> dict:
        return copy.deepcopy(self.versions[self.cursor])

    def as_dict(self) -> dict:
        return {"doc_id": self.doc_id, "kind": self.kind, "version": self.version,
                "cursor": self.cursor + 1, "current": self.current,
                "can_undo": self.cursor > 0,
                "can_redo": self.cursor < len(self.versions) - 1,
                "version_count": len(self.versions)}

    def history(self) -> list[dict]:
        return [{"v": i + 1, "source": s.get("source"), "actor": s.get("actor"),
                 "at": s.get("at")} for i, s in enumerate(self.versions)]

    # -- versions ----------------------------------------------------------
    def _append(self, state: dict) -> None:
        state = copy.deepcopy(state)
        state["at"] = round(time.time(), 3)
        self.versions.append(state)
        self.cursor = len(self.versions) - 1

    def _mutate(self, state: dict, *, source: str, actor: str) -> None:
        state["source"] = source
        state["actor"] = actor
        self._append(state)

    # -- editing -----------------------------------------------------------
    def manual(self, ops: list[dict], *, actor: str = "user") -> dict:
        """Apply user edits; always creates a new version."""
        state = self.current
        for op in ops:
            self._apply_op(state, op)
        self._mutate(state, source="manual", actor=actor)
        return self.as_dict()

    def ai_patch(self, *, base_version: int, scope: list[str], ops: list[dict],
                 actor: str = "model") -> dict:
        """Apply a scoped AI patch. Stale base_version is rejected, not merged."""
        if base_version != self.version:
            raise Conflict("base_version %s != current %s" % (base_version, self.version))
        state = self.current
        by_id = {n["id"]: n for n in state["nodes"]}
        for node_id in scope:
            if node_id not in by_id:
                raise ValueError("scope node not found: %s" % node_id)
        for op in ops:
            target = op.get("node_id")
            if target is not None and target not in scope:
                raise ValueError("patch touches a node outside scope: %s" % target)
            self._apply_op(state, op)
        self._mutate(state, source="ai_patch", actor=actor)
        return self.as_dict()

    def _apply_op(self, state: dict, op: dict) -> None:
        kind = op.get("op")
        nodes = state["nodes"]
        if kind == "set_title":
            state["title"] = str(op.get("value", ""))[:200]
        elif kind == "set_design":
            state.setdefault("design_tokens", {}).update(op.get("value") or {})
        elif kind == "add_node":
            node = copy.deepcopy(op.get("node") or {})
            node["id"] = node.get("id") or _nid()
            if node.get("type") not in NODE_TYPES:
                raise ValueError("unknown node type: %s" % node.get("type"))
            nodes.append(node)
        elif kind == "delete_node":
            state["nodes"] = [n for n in nodes if n["id"] != op.get("node_id")]
        elif kind == "duplicate_node":
            src = next((n for n in nodes if n["id"] == op.get("node_id")), None)
            if src is None:
                raise ValueError("node not found")
            dup = copy.deepcopy(src)
            dup["id"] = _nid()
            nodes.insert(nodes.index(src) + 1, dup)
        elif kind == "reorder":
            order = op.get("order") or []
            if sorted(order) != sorted(n["id"] for n in nodes):
                raise ValueError("order must list every node exactly once")
            state["nodes"] = [next(n for n in nodes if n["id"] == i) for i in order]
        elif kind == "set_field":
            node = next((n for n in nodes if n["id"] == op.get("node_id")), None)
            if node is None:
                raise ValueError("node not found: %s" % op.get("node_id"))
            field = op.get("field")
            if field not in ("title", "text", "value", "type"):
                raise ValueError("unsupported field: %s" % field)
            node[field] = op.get("value")
        else:
            raise ValueError("unknown op: %s" % kind)

    # -- undo / redo / rollback -------------------------------------------
    def undo(self) -> dict:
        if self.cursor == 0:
            raise ValueError("nothing to undo")
        self.cursor -= 1
        return self.as_dict()

    def redo(self) -> dict:
        if self.cursor >= len(self.versions) - 1:
            raise ValueError("nothing to redo")
        self.cursor += 1
        return self.as_dict()

    def rollback(self, version: int) -> dict:
        if not 1 <= version <= len(self.versions):
            raise ValueError("no such version")
        restored = copy.deepcopy(self.versions[version - 1])
        restored["source"] = "rollback"
        restored["actor"] = "user"
        self._append(restored)
        return self.as_dict()

    # -- compatibility -----------------------------------------------------
    @classmethod
    def from_scene(cls, scene: dict, *, title: str | None = None) -> "ArtifactDocument":
        """Read a legacy scene ({cards:[...]}) into the editable model."""
        doc = cls(title=title or scene.get("title") or "未命名")
        nodes = []
        for card in scene.get("cards") or []:
            ctype = card.get("type") or "text"
            if ctype == "flowchart":
                label = ", ".join(n.get("label", "") for n in card.get("nodes") or [])[:180]
                nodes.append({"id": _nid(), "type": "text", "title": card.get("title", "流程图"),
                              "text": label, "legacy": "flowchart"})
            elif ctype == "steps":
                items = ["%s:%s" % (s.get("label", ""), s.get("state", "todo"))
                         for s in card.get("steps") or []]
                nodes.append({"id": _nid(), "type": "steps", "title": card.get("title", "步骤"),
                              "items": items})
            elif ctype == "timeline":
                items = ["%s %s" % (e.get("t", ""), e.get("label", ""))
                         for e in card.get("events") or []]
                nodes.append({"id": _nid(), "type": "list", "title": card.get("title", "时间线"),
                              "items": items})
            else:
                nodes.append({"id": _nid(), "type": "text", "title": card.get("title", ctype),
                              "text": card.get("y_unit") or ""})
        doc.manual([{"op": "add_node", "node": n} for n in nodes], actor="import")
        return doc
