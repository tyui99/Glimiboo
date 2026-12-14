"""Text backend: MiniCPM-o in half-duplex chat mode, as a separate model instance.

Why this exists (measured, not assumed): feeding a prompt into the *duplex* API via
`streaming_prefill(text_list=[...])` tokenises the raw string with no chat template and
the model just continues the stream — the first probe came back as
`{"role":"assistant","` and a tutor prompt produced empty text. That is not a usable
text channel, so typed messages use the model's ordinary `chat()` path in a second,
half-duplex instance.

Consequences, stated plainly:
- text answers are the model's native text ability, but **not** the native duplex audio
  path; they are labelled `text_backend` in turns, events and docs;
- the instance costs ~17 GiB of VRAM in addition to the duplex model;
- if free VRAM is below `MIN_FREE_GIB`, the backend refuses to load instead of letting
  the allocator OOM the live session.
"""
from __future__ import annotations

import os
import threading
import time

import torch

from . import compat

compat.apply()

MODEL_ROOT = os.environ.get(
    "MINICPMO_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models/MiniCPM-o-4_5"),
)
MIN_FREE_GIB = float(os.environ.get("TEXT_BACKEND_MIN_FREE_GIB", "20"))


class TextBackend:
    def __init__(self, device: int = 0, attn: str = "sdpa") -> None:
        self.device = device
        self.attn = attn
        self.model = None
        self.load_s: float | None = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # -- lifecycle ---------------------------------------------------------
    def _free_gib(self) -> float:
        free, _total = torch.cuda.mem_get_info(self.device)
        return free / 2**30

    def ensure_loaded(self) -> dict:
        with self._lock:
            if self.model is not None:
                return self.info
            free = self._free_gib()
            if free < MIN_FREE_GIB:
                self.load_error = ("refusing to load text backend: %.1f GiB free < %.1f GiB "
                                   "reserved for the live duplex session" % (free, MIN_FREE_GIB))
                raise RuntimeError(self.load_error)
            from transformers import AutoModel

            t0 = time.time()
            model = AutoModel.from_pretrained(
                MODEL_ROOT,
                trust_remote_code=True,
                attn_implementation=self.attn,
                torch_dtype=torch.bfloat16,
                init_vision=True,     # needed for screen questions
                init_audio=False,     # audio understanding stays on the duplex model
                init_tts=False,       # text replies are text; speech is optional output
                low_cpu_mem_usage=True,
                device_map={"": self.device},
            )
            model.eval()
            self.model = model
            self.load_s = round(time.time() - t0, 1)
            self.load_error = None
            return self.info

    @property
    def info(self) -> dict:
        return {"loaded": self.model is not None, "load_s": self.load_s,
                "vram_gib": round(torch.cuda.memory_allocated(self.device) / 2**30, 2),
                "free_gib": round(self._free_gib(), 2), "error": self.load_error}

    def unload(self) -> dict:
        with self._lock:
            if self.model is None:
                return self.info
            del self.model
            self.model = None
            torch.cuda.empty_cache()
            return self.info

    # -- inference ---------------------------------------------------------
    def complete(self, prompt: str, max_new_tokens: int = 256, image=None,
                 temperature: float = 0.0) -> dict:
        """One chat completion. `image` is a PIL image for vision questions."""
        self.ensure_loaded()
        content = ([image] if image is not None else []) + [prompt]
        msgs = [{"role": "user", "content": content}]
        t0 = time.time()
        out = self.model.chat(msgs=msgs, use_tts_template=False,
                              max_new_tokens=max_new_tokens,
                              do_sample=temperature > 0,
                              temperature=max(temperature, 0.01),
                              num_beams=1)
        return {"text": out if isinstance(out, str) else str(out),
                "latency_s": round(time.time() - t0, 2),
                "vram_gib": round(torch.cuda.memory_allocated(self.device) / 2**30, 2)}
