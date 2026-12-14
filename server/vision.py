"""Visual frame utilities: change detection + a bounded, timestamped frame history.

Why not send every frame: at 1 fps a static desktop produces near-duplicate JPEGs and
each one costs a vision encode (~0.5 s of prefill). We fingerprint a downscaled grey
image and skip frames whose difference is below a threshold.

The history is *metadata only* (time, fingerprint, size, diff, mode) plus the last few
frames, capped in count — enough to answer "what changed recently?" without unbounded
memory. It does not pretend to know scene semantics.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque

import numpy as np


def _grey(img, size: int = 32) -> np.ndarray:
    small = img.convert("L").resize((size, size))
    return np.asarray(small, dtype=np.float32) / 255.0


def fingerprint(img) -> str:
    g = _grey(img, 16)
    q = np.clip((g * 63).astype(np.uint8), 0, 63)
    return hashlib.blake2b(q.tobytes(), digest_size=8).hexdigest()


def diff_score(prev, cur) -> float:
    """Mean absolute difference of 32x32 grey images, 0..1."""
    return float(np.abs(_grey(prev) - _grey(cur)).mean())


class FrameGate:
    """Decides whether an incoming frame is worth sending to the model."""

    def __init__(self, threshold: float = 0.02) -> None:
        self.threshold = threshold
        self._prev = None
        self.dropped = 0
        self.kept = 0
        self.last_diff = None

    def gate(self, img) -> tuple[bool, float]:
        score = None if self._prev is None else diff_score(self._prev, img)
        self.last_diff = score
        if score is not None and score < self.threshold:
            self.dropped += 1
            return False, score
        self._prev = img
        self.kept += 1
        return True, (score if score is not None else 1.0)


class VisualHistory:
    """Bounded ring of frame metadata + the last N frames for on-demand questions."""

    def __init__(self, max_items: int = 120, keep_frames: int = 3) -> None:
        self.items: deque = deque(maxlen=max_items)
        self._frames: deque = deque(maxlen=keep_frames)
        self.max_items = max_items

    def add(self, img, *, mode: str, diff: float | None, nbytes: int) -> dict:
        rec = {"t": round(time.time(), 3), "fp": fingerprint(img), "mode": mode,
               "diff": None if diff is None else round(diff, 4), "bytes": nbytes,
               "w": img.width, "h": img.height}
        self.items.append(rec)
        self._frames.append((rec, img))
        return rec

    def latest(self):
        return self._frames[-1] if self._frames else (None, None)

    def freshness_s(self) -> float | None:
        if not self.items:
            return None
        return round(time.time() - self.items[-1]["t"], 2)

    def changes(self, since_s: float = 60.0, max_n: int = 8) -> dict:
        now = time.time()
        recent = [r for r in self.items if now - r["t"] <= since_s]
        changed = [r for r in recent if r["diff"] is None or (r["diff"] or 0) >= 0]
        return {"window_s": since_s, "frames": len(recent),
                "ages_s": [round(now - r["t"], 1) for r in recent[-max_n:]],
                "diffs": [r["diff"] for r in recent[-max_n:]],
                "modes": sorted({r["mode"] for r in recent}),
                "freshness_s": self.freshness_s()}

    def summary_text(self, since_s: float = 60.0) -> str:
        c = self.changes(since_s)
        if not c["frames"]:
            return "no visual frames in the last %.0f s" % since_s
        diffs = [d for d in c["diffs"] if d is not None]
        moved = sum(1 for d in diffs if d and d > 0.02)
        return ("last %.0f s: %d frames kept, %d of them differed from the previous one, "
                "latest frame %.1f s old, source %s"
                % (since_s, c["frames"], moved, c["freshness_s"] or -1, "/".join(c["modes"])))
