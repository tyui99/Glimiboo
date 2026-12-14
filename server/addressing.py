"""Turn-taking / addressing state machine.

The point is to separate "the user started making noise" from "the user is talking to the
assistant". No ASR is needed for the coarse states; a hotword or an explicit push-to-talk
flag promotes a candidate turn to *addressed*.
"""
from __future__ import annotations

import time

STATES = ("idle", "listening", "candidate", "addressed", "user_turn",
          "assistant_speaking", "interrupted", "background_speech")

HOTWORDS = ("glimiboo", "格里姆布", "小幽灵", "嘿", "hello glimiboo")


class Addressing:
    def __init__(self, *, candidate_ms: int = 350) -> None:
        self.state = "idle"
        self.candidate_since: float | None = None
        self.candidate_ms = candidate_ms
        self.history: list[tuple[str, str, float]] = []

    def _set(self, state: str, reason: str) -> None:
        self.state = state
        self.history.append((state, reason, round(time.time(), 3)))

    def on_speech_start(self) -> str:
        if self.state == "assistant_speaking":
            self._set("interrupted", "user spoke while assistant speaking")
        else:
            self.candidate_since = time.time()
            self._set("candidate", "speech energy crossed threshold")
        return self.state

    def on_speech_frame(self, text_hint: str = "") -> str:
        lowered = (text_hint or "").lower()
        if any(h in lowered for h in HOTWORDS):
            self._set("addressed", "hotword in partial text")
        elif self.state == "candidate" and self.candidate_since is not None:
            if (time.time() - self.candidate_since) * 1000 >= self.candidate_ms:
                self._set("addressed", "sustained speech (no hotword)")
        return self.state

    def on_speech_end(self) -> str:
        self.candidate_since = None
        if self.state in ("candidate", "addressed", "user_turn"):
            self._set("user_turn", "speech ended, turn closed")
        elif self.state == "interrupted":
            self._set("user_turn", "interrupted turn becomes the user turn")
        return self.state

    def on_silence(self, seconds: float) -> str:
        if self.state in ("idle", "listening"):
            pass
        elif self.state in ("user_turn", "addressed", "candidate") and seconds > 0.8:
            self._set("listening", "silence after turn")
        return self.state

    def on_assistant_start(self) -> str:
        if self.state != "interrupted":
            self._set("assistant_speaking", "model produced speech")
        return self.state

    def on_assistant_end(self) -> str:
        if self.state == "assistant_speaking":
            self._set("listening", "assistant finished")
        return self.state

    def on_background(self) -> str:
        self._set("background_speech", "speech not sustained and no hotword")
        return self.state
