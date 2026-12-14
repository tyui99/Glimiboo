"""Session persistence and memory bounds.

Three different things are kept apart on purpose:

- **realtime buffers** (audio playback, frame queue) live in the browser/gateway for
  seconds and are never persisted;
- **short-term session state** is the turn log below (bounded, summarised, on disk);
- **long-term memory** does not exist yet — the model's own context is reset per session.

A session file is one JSON object: id, created/updated, mode history, turns (capped) and
a rolling `summary` of the dropped prefix, so history can be bounded without silently
forgetting that it was truncated.
"""
from __future__ import annotations

import json
import os
import time

MAX_TURNS = 200
SUMMARY_TURNS = 40
MAX_TEXT = 400


class SessionStore:
    def __init__(self, root: str, persist: bool = True) -> None:
        self.root = root
        self.persist = persist
        self._cache: dict[str, dict] = {}
        if persist:
            os.makedirs(root, exist_ok=True)

    # -- helpers -----------------------------------------------------------
    def _path(self, sid: str) -> str:
        return os.path.join(self.root, "%s.json" % sid)

    def _save(self, rec: dict) -> None:
        if not self.persist:
            return
        tmp = self._path(rec["id"]) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False)
        os.replace(tmp, self._path(rec["id"]))

    # -- api ---------------------------------------------------------------
    def create(self, name: str = "", sid: str | None = None) -> dict:
        sid = sid or time.strftime("%Y%m%d-%H%M%S") + "-" + str(int(time.time() * 1000) % 1000)
        rec = {"id": sid, "name": name or sid, "created": round(time.time(), 3),
               "updated": round(time.time(), 3), "turns": [], "summary": "",
               "dropped_turns": 0, "modes": []}
        self._cache[sid] = rec
        self._save(rec)
        return rec

    def get(self, sid: str) -> dict | None:
        if sid in self._cache:
            return self._cache[sid]
        if not self.persist:
            return None
        path = self._path(sid)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
        self._cache[sid] = rec
        return rec

    def append(self, sid: str, turn: dict) -> dict:
        rec = self.get(sid)
        if rec is None:
            raise KeyError("no such session: %s" % sid)
        entry = {k: turn.get(k) for k in
                 ("role", "text", "audio_s", "listen", "prefill_s", "generate_s",
                  "cost_llm", "cost_tts", "cost_token2wav", "mode", "kind", "ts")}
        entry["ts"] = entry.get("ts") or round(time.time(), 3)
        rec["turns"].append(entry)
        rec["updated"] = round(time.time(), 3)
        if len(rec["turns"]) > MAX_TURNS:
            dropped = rec["turns"][:len(rec["turns"]) - MAX_TURNS]
            rec["turns"] = rec["turns"][-MAX_TURNS:]
            rec["dropped_turns"] += len(dropped)
            tail = " ".join("%s: %s" % (d.get("role"), (d.get("text") or "")[:60]) for d in dropped[-SUMMARY_TURNS:])
            rec["summary"] = (rec["summary"] + " " + tail).strip()[-MAX_TEXT * 4:]
        self._save(rec)
        return rec

    def note_mode(self, sid: str, mode: str) -> None:
        rec = self.get(sid)
        if rec is not None and (not rec["modes"] or rec["modes"][-1] != mode):
            rec["modes"].append(mode)
            self._save(rec)

    def list(self, limit: int = 50) -> list[dict]:
        out = []
        if self.persist:
            for name in sorted(os.listdir(self.root), reverse=True):
                if not name.endswith(".json"):
                    continue
                sid = name[:-5]
                rec = self.get(sid)
                if not rec:
                    continue
                out.append({"id": rec["id"], "name": rec.get("name", rec["id"]),
                            "updated": rec["updated"], "turns": len(rec["turns"]),
                            "dropped_turns": rec.get("dropped_turns", 0),
                            "summary": (rec.get("summary") or "")[:200]})
                if len(out) >= limit:
                    break
        else:
            for rec in self._cache.values():
                out.append({"id": rec["id"], "name": rec.get("name", rec["id"]),
                            "updated": rec["updated"], "turns": len(rec["turns"]),
                            "dropped_turns": rec.get("dropped_turns", 0),
                            "summary": (rec.get("summary") or "")[:200]})
        return out

    def delete(self, sid: str) -> bool:
        self._cache.pop(sid, None)
        if self.persist and os.path.exists(self._path(sid)):
            os.remove(self._path(sid))
            return True
        return not self.persist

    def memory(self) -> dict:
        turns = sum(len(r["turns"]) for r in self._cache.values())
        return {"sessions_in_memory": len(self._cache), "turns_in_memory": turns,
                "persist": self.persist, "max_turns": MAX_TURNS}
