"""Artifact store: one workspace holding scene / html / image blocks, with versions.

An artifact is data (JSON) plus, for html blocks, a stored document served from its own
URL behind a strict CSP. The renderer never injects generated markup into the main page:
html blocks run in a sandboxed iframe without same-origin, so page scripts cannot reach
the host DOM, storage or network.

Kept deliberately small: create / update (new version) / rollback / delete / export.
Images are stored as files next to the JSON; nothing here generates them.
"""
from __future__ import annotations

import json
import os
import time

MAX_VERSIONS = 12
MAX_HTML_BYTES = 200_000
BLOCK_TYPES = ("scene", "html", "image", "text")


class ArtifactStore:
    def __init__(self, root: str) -> None:
        self.root = root
        self.images = os.path.join(root, "images")
        os.makedirs(self.images, exist_ok=True)

    def _path(self, aid: str) -> str:
        return os.path.join(self.root, "%s.json" % aid)

    # -- lifecycle ---------------------------------------------------------
    def create(self, title: str, kind: str = "mixed", blocks: list | None = None) -> dict:
        aid = time.strftime("art-%Y%m%d-%H%M%S") + "-" + str(int(time.time() * 1000) % 1000)
        rec = {"id": aid, "title": title or aid, "kind": kind, "created": round(time.time(), 3),
               "updated": round(time.time(), 3), "version": 1,
               "blocks": blocks or [], "versions": []}
        self._write(rec)
        return rec

    def get(self, aid: str) -> dict | None:
        path = self._path(aid)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def list(self, limit: int = 40) -> list[dict]:
        out = []
        for name in sorted(os.listdir(self.root), reverse=True):
            if not name.endswith(".json"):
                continue
            rec = self.get(name[:-5])
            if rec:
                out.append({"id": rec["id"], "title": rec["title"], "kind": rec["kind"],
                            "version": rec["version"], "updated": rec["updated"],
                            "blocks": [b.get("type") for b in rec.get("blocks", [])]})
            if len(out) >= limit:
                break
        return out

    # -- mutation ----------------------------------------------------------
    def update(self, aid: str, *, title: str | None = None, blocks: list | None = None,
               note: str = "") -> dict:
        rec = self.get(aid)
        if rec is None:
            raise KeyError("no such artifact: %s" % aid)
        snapshot = {"version": rec["version"], "ts": rec["updated"],
                    "title": rec["title"], "blocks": json.loads(json.dumps(rec["blocks"])),
                    "note": note}
        rec["versions"].append(snapshot)
        rec["versions"] = rec["versions"][-MAX_VERSIONS:]
        if title is not None:
            rec["title"] = title
        if blocks is not None:
            self._validate_blocks(blocks)
            rec["blocks"] = blocks
        rec["version"] += 1
        rec["updated"] = round(time.time(), 3)
        self._write(rec)
        return rec

    def rollback(self, aid: str, version: int) -> dict:
        rec = self.get(aid)
        if rec is None:
            raise KeyError("no such artifact: %s" % aid)
        target = next((v for v in rec["versions"] if v["version"] == version), None)
        if target is None:
            raise ValueError("no version %s in history" % version)
        return self.update(aid, title=target["title"], blocks=target["blocks"],
                           note="rollback from v%s" % rec["version"])

    def delete(self, aid: str) -> bool:
        path = self._path(aid)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False

    # -- images ------------------------------------------------------------
    def add_image(self, aid: str, png: bytes, meta: dict) -> dict:
        rec = self.get(aid)
        if rec is None:
            raise KeyError("no such artifact: %s" % aid)
        name = "img-%s.png" % time.strftime("%Y%m%d-%H%M%S")
        with open(os.path.join(self.images, name), "wb") as fh:
            fh.write(png)
        block = {"id": "b%d" % (len(rec["blocks"]) + 1), "type": "image",
                 "src": "/artifacts/images/" + name, "meta": meta}
        return self.update(aid, blocks=rec["blocks"] + [block], note="image: %s" % meta.get("source"))

    # -- helpers -----------------------------------------------------------
    def _validate_blocks(self, blocks: list) -> None:
        for i, b in enumerate(blocks):
            if not isinstance(b, dict) or b.get("type") not in BLOCK_TYPES:
                raise ValueError("block %d has invalid type" % i)
            if b["type"] == "html":
                html = b.get("html") or ""
                if len(html.encode()) > MAX_HTML_BYTES:
                    raise ValueError("html block %d too large" % i)
                if "<html" not in html.lower():
                    raise ValueError("html block %d is not a document" % i)
            if b["type"] == "image" and not isinstance(b.get("src"), str):
                raise ValueError("image block %d needs src" % i)

    def _write(self, rec: dict) -> None:
        tmp = self._path(rec["id"]) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False)
        os.replace(tmp, self._path(rec["id"]))
