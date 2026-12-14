"""Streaming ASR: real partials while the user is still speaking.

The official Qwen3-ASR realtime path (SGLang-Omni `/v1/realtime`) is not available on this
host (no sglang, no NVIDIA device, no DCU build), so this module uses sherpa-onnx streaming
models locally. Measured on an 8 s Chinese clip:

| model | final text | decode wall |
|---|---|---|
| zipformer zh-14M | `天龙二十四楼的喊我喊我吧地方呢…` | 0.45 s |
| paraformer biling zh-en | `电梯楼层到二十四楼的喊我哈门` | 1.55 s |

Paraformer is the default (better accuracy at 5× realtime); zipformer remains a fallback.
The omni model's offline transcription stays available for a high-accuracy final pass.
"""
from __future__ import annotations

import os
import time
import uuid

MODEL_DIR = os.environ.get(
    "ASR_STREAM_MODEL",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models/sherpa-paraformer"))


class ASRStream:
    def __init__(self, *, session_id: str, sample_rate: int = 16000,
                 model_dir: str | None = None, num_threads: int = 4) -> None:
        import sherpa_onnx

        d = model_dir or MODEL_DIR
        self.sample_rate = sample_rate
        self.session_id = session_id
        self.segment_id = "seg-" + uuid.uuid4().hex[:8]
        self.revision = 0
        self.total_samples = 0
        self._last_text = ""
        self._last_emit_ms = 0
        self._window_ms = 0
        self._t0 = time.time()
        self.first_partial_s: float | None = None
        tokens = os.path.join(d, "tokens.txt")
        enc = os.path.join(d, "encoder.int8.onnx")
        dec = os.path.join(d, "decoder.int8.onnx")
        if os.path.basename(d).startswith("sherpa-paraformer"):
            self.rec = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=tokens, encoder=enc, decoder=dec, num_threads=num_threads,
                sample_rate=sample_rate, feature_dim=80, decoding_method="greedy_search",
                provider="cpu")
        else:
            self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=tokens, encoder=enc, decoder=dec,
                joiner=os.path.join(d, "joiner-epoch-99-avg-1.int8.onnx"),
                num_threads=num_threads, sample_rate=sample_rate, feature_dim=80,
                decoding_method="greedy_search", provider="cpu")
        self.stream = self.rec.create_stream()

    def start(self) -> dict:
        return {"type": "asr.started", "session_id": self.session_id,
                "segment_id": self.segment_id, "revision": 0,
                "model": os.path.basename(MODEL_DIR)}

    def append_pcm(self, pcm) -> list[dict]:
        """Feed 16 kHz float32 samples; returns a partial when the text actually changed."""
        import numpy as np

        x = np.asarray(pcm, dtype=np.float32)
        if x.size == 0:
            return []
        self.stream.accept_waveform(self.sample_rate, x)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        self.total_samples += x.size
        text = (self.rec.get_result(self.stream) or "").strip()
        if not text or text == self._last_text:
            return []
        self._last_text = text
        self.revision += 1
        if self.first_partial_s is None:
            self.first_partial_s = round(time.time() - self._t0, 2)
        self._window_ms = int(self.total_samples * 1000 / self.sample_rate)
        return [{"type": "asr.partial", "session_id": self.session_id,
                 "segment_id": self.segment_id, "revision": self.revision,
                 "audio_start_ms": 0, "audio_end_ms": self._window_ms,
                 "text": text, "is_final": False}]

    def commit(self) -> dict:
        import numpy as np

        self.stream.accept_waveform(self.sample_rate, np.zeros(8000, dtype=np.float32))
        self.stream.input_finished()
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        text = (self.rec.get_result(self.stream) or "").strip()
        self.revision += 1
        return {"type": "asr.final", "session_id": self.session_id,
                "segment_id": self.segment_id, "revision": self.revision,
                "audio_start_ms": 0,
                "audio_end_ms": int(self.total_samples * 1000 / self.sample_rate),
                "text": text, "is_final": True}

    def clear(self) -> None:
        self.stream = self.rec.create_stream()
        self.total_samples = 0
        self.revision = 0
        self._last_text = ""
        self.segment_id = "seg-" + uuid.uuid4().hex[:8]
        self._t0 = time.time()
        self.first_partial_s = None

    def close(self) -> None:
        self.stream = None
