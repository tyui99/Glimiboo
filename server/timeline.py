"""Per-chunk timeline recording for the S2 realtime session.

Every event is one JSON line, appended immediately (flushed), so a crash still leaves
the usable prefix. Timestamps are Unix epoch seconds from the same clock as the
server's event loop; client-side send times arrive in the same message and are stored
as-is so transport delay can be separated from compute.
"""
from __future__ import annotations

import json
import os
import time


class Timeline:
    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self.t0 = time.time()

    def event(self, kind: str, **fields) -> None:
        rec = {"t": round(time.time() - self.t0, 6), "wall": round(time.time(), 6), "kind": kind}
        rec.update(fields)
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass
