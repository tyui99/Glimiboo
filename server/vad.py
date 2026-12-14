"""Energy VAD + 160 ms framing + sequence-gap detection.

Deliberately small and deterministic: the goal is a *real* signal the control plane can
use (speech start/stop, addressed-or-not), not a neural VAD that would need another GPU.
"""
from __future__ import annotations

import numpy as np

FRAME_MS = 160
SAMPLE_RATE = 16000
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 2560


class RingBuffer:
    """Bounded buffer of the newest frames; drops oldest and reports gaps explicitly."""

    def __init__(self, capacity: int = 50) -> None:
        self.capacity = capacity
        self.frames: list[tuple[int, np.ndarray]] = []
        self.dropped = 0
        self.gaps: list[tuple[int, int]] = []   # (expected_seq, got_seq)
        self.last_seq: int | None = None

    def push(self, seq: int, frame: np.ndarray) -> None:
        if self.last_seq is not None and seq > self.last_seq + 1:
            self.gaps.append((self.last_seq + 1, seq))
        self.last_seq = seq
        if len(self.frames) >= self.capacity:
            self.frames.pop(0)
            self.dropped += 1
        self.frames.append((seq, frame))

    def take(self) -> list[tuple[int, np.ndarray]]:
        frames, self.frames = self.frames, []
        return frames


class EnergyVAD:
    def __init__(self, threshold: float = 0.012, hangover_frames: int = 5) -> None:
        self.threshold = threshold
        self.hangover_frames = hangover_frames
        self._hang = 0

    def is_speech(self, frame: np.ndarray) -> tuple[bool, float]:
        rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-9)
        voiced = rms >= self.threshold
        if voiced:
            self._hang = self.hangover_frames
        elif self._hang > 0:
            self._hang -= 1
            voiced = True
        return voiced, round(rms, 4)
