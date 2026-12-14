"""Speech-to-text using the omni model's audio encoder (separate instance).

Measured constraint: the vision instance is loaded with `init_audio=False`, so it cannot
transcribe. This backend loads its own MiniCPM-o with the audio tower enabled and vision /
TTS disabled, on its own device, and stays out of the duplex path.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import torch

from . import compat

compat.apply()

MODEL_ROOT = os.environ.get(
    "MINICPMO_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models/MiniCPM-o-4_5"),
)
PROMPT = "请把这段语音完整转写成文字，只输出转写结果，不要解释。"


class ASRBackend:
    def __init__(self, device: int | None = None) -> None:
        self.device = int(device if device is not None else os.environ.get("ASR_DEVICE", "2"))
        self.model = None
        self.load_s: float | None = None
        self.load_error: str | None = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> dict:
        with self._lock:
            if self.model is not None:
                return {"ok": True, "loaded_s": self.load_s, "device": self.device}
            from transformers import AutoModel
            t0 = time.time()
            try:
                model = AutoModel.from_pretrained(
                    MODEL_ROOT, trust_remote_code=True,
                    attn_implementation="sdpa", torch_dtype=torch.bfloat16,
                    init_vision=False, init_audio=True, init_tts=False,
                    low_cpu_mem_usage=True, device_map={"": self.device})
                model.eval()
            except Exception as exc:
                self.load_error = "%s: %s" % (type(exc).__name__, exc)
                raise
            self.model = model
            self.load_s = round(time.time() - t0, 1)
            return {"ok": True, "loaded_s": self.load_s, "device": self.device}

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> dict:
        self.ensure_loaded()
        t0 = time.time()
        out = self.model.chat(
            msgs=[{"role": "user", "content": [audio, PROMPT]}],
            max_new_tokens=128, do_sample=False, num_beams=1,
            use_tts_template=False, generate_audio=False)
        text = out if isinstance(out, str) else str(out)
        return {"text": text.strip(), "latency_s": round(time.time() - t0, 2)}
