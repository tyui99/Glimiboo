"""Duplex model wrapper: realtime audio/video turns, native text turns, vision Q&A.

One MiniCPM-o on one DCU. Every model call takes the same priority lock: realtime
turns first, background text/tutor second (see `resources.PriorityLock`). The model is
loaded once; `prepare()` (system prompt + voice reference) doubles as a full session
reset because it calls `_reset_streaming_state()` and `decoder.reset()` inside the
model — measured cost is reported, not hidden.

Text input is **native**: the duplex API accepts `text_list` alongside audio and frames,
so a typed message goes through the same prefill/decode path as speech. Nothing here
converts text to speech to fake duplex input.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from . import compat
from .resources import PriorityLock

compat.apply()

MODEL_ROOT = os.environ.get(
    "MINICPMO_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models/MiniCPM-o-4_5"),
)
REF_AUDIO = os.path.join(MODEL_ROOT, "assets/HT_ref_audio.wav")
SAMPLE_RATE_IN = 16000
SAMPLE_RATE_OUT = 24000


class DuplexEngine:
    def __init__(self, device: int = 0, attn: str = "sdpa") -> None:
        self.device = device
        self.attn = attn
        self.model = None
        self.plock = PriorityLock()
        self._loaded_s = None
        self._prepared_s = None
        self._reset_s = None
        self._turn = 0

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        from transformers import AutoModel

        t0 = time.time()
        model = AutoModel.from_pretrained(
            MODEL_ROOT,
            trust_remote_code=True,
            attn_implementation=self.attn,
            torch_dtype=torch.bfloat16,
            init_vision=True,
            init_audio=True,
            init_tts=True,
            low_cpu_mem_usage=True,
            device_map={"": self.device},
        )
        model.eval()
        self._loaded_s = round(time.time() - t0, 1)
        model = model.as_duplex()
        self.model = model
        self._prepare()

    def _prepare(self) -> None:
        import librosa

        ref_audio, _ = librosa.load(REF_AUDIO, sr=SAMPLE_RATE_IN, mono=True)
        t0 = time.time()
        self.model.prepare(prefix_system_prompt="Streaming Omni Conversation.",
                           ref_audio=ref_audio, prompt_wav_path=REF_AUDIO)
        self._prepared_s = round(time.time() - t0, 1)

    def reset_session(self) -> dict:
        """Full context reset: system prompt + voice reference are re-fed, decoder cleared."""
        with self.plock.hold(PriorityLock.REALTIME):
            t0 = time.time()
            self.model.clear_break_event()
            self.model.clear_session_stop()
            self._prepare()
            self._reset_s = round(time.time() - t0, 1)
        return {"reset_s": self._reset_s}

    @property
    def info(self) -> dict:
        return {"loaded_s": self._loaded_s, "prepared_s": self._prepared_s,
                "last_reset_s": self._reset_s, "device": self.device, "attn": self.attn,
                "vram_gib": round(torch.cuda.memory_allocated(self.device) / 2**30, 2)}

    # ---- internals ---------------------------------------------------------
    def _shape(self, r: dict) -> dict:
        wave = r.get("audio_waveform")
        if wave is None:
            pcm, audio_s = b"", 0.0
        else:
            w = np.asarray(wave, dtype=np.float32).reshape(-1)
            pcm = np.clip(w * 32767.0, -32768, 32767).astype("<i2").tobytes()
            audio_s = round(len(w) / SAMPLE_RATE_OUT, 3)
        return {
            "pcm": pcm, "audio_s": audio_s,
            "listen": bool(r.get("is_listen")), "text": r.get("text") or "",
            "end_of_turn": bool(r.get("end_of_turn")),
            "current_time": r.get("current_time"),
            "n_tokens": r.get("n_tokens"), "n_tts_tokens": r.get("n_tts_tokens"),
            "cost_llm": round(float(r.get("cost_llm", 0.0)), 4),
            "cost_tts_prep": round(float(r.get("cost_tts_prep", 0.0)), 4),
            "cost_tts": round(float(r.get("cost_tts", 0.0)), 4),
            "cost_token2wav": round(float(r.get("cost_token2wav", 0.0)), 4),
            "cost_all": round(float(r.get("cost_all", 0.0)), 4),
        }

    # ---- realtime turn -----------------------------------------------------
    def feed(self, audio: np.ndarray | None, frames: list) -> dict:
        with self.plock.hold(PriorityLock.REALTIME):
            self._turn += 1
            self.model.clear_break_event()
            rec = {"turn": self._turn}
            t0 = time.time()
            self.model.streaming_prefill(audio_waveform=audio, frame_list=frames,
                                         max_slice_nums=1, batch_vision_feed=False)
            rec["prefill_s"] = round(time.time() - t0, 4)
            t0 = time.time()
            r = self.model.streaming_generate(prompt_wav_path=REF_AUDIO,
                                              max_new_speak_tokens_per_chunk=20,
                                              decode_mode="sampling")
            rec["generate_s"] = round(time.time() - t0, 4)
            rec["barge_in_applied"] = bool(self.model.is_break_set())
        rec.update(self._shape(r))
        # RTF: seconds of audio produced per second of compute. RTF < 1 means the model
        # keeps up with playback; > 1 means the queue drains and gaps are unavoidable.
        spent = rec["prefill_s"] + rec["generate_s"]
        # Two names, because "RTF" is used both ways in the wild:
        #   audio_per_compute_s < 1  => slower than realtime
        #   compute_per_audio_s > 1  => slower than realtime (this is the one we quote)
        rec["audio_per_compute_s"] = round(rec["audio_s"] / spent, 2) if spent > 0 else None
        rec["compute_per_audio_s"] = round(spent / rec["audio_s"], 2) if rec["audio_s"] else None
        rec["rtf"] = rec["audio_per_compute_s"]
        return rec

    # ---- native text turn --------------------------------------------------
    def text_turn(self, text: str, frame=None, max_speak_tokens: int = 20,
                  decode_mode: str = "sampling", max_rounds: int = 14) -> dict:
        """Typed message through the duplex path (text_list), optionally with one frame.

        One `streaming_generate` call only produces the next slice of an utterance
        (the model is built for 1 s chunks), so a full answer needs the decode loop
        below: keep generating until the model ends the turn or falls silent. The
        concatenated text/audio is what a typed message should return — without the
        loop the first call yields a single fragment (measured: "这是").
        """
        assert text.strip(), "empty text turn"
        with self.plock.hold(PriorityLock.BG):
            self._turn += 1
            self.model.clear_break_event()
            rec = {"turn": self._turn, "kind": "text" if frame is None else "vision_qa"}
            frames = [frame] if frame is not None else []
            t0 = time.time()
            self.model.streaming_prefill(audio_waveform=None, frame_list=frames,
                                         text_list=[text], max_slice_nums=1,
                                         batch_vision_feed=False)
            rec["prefill_s"] = round(time.time() - t0, 4)
            t0 = time.time()
            texts, pcm_parts, audio_s = [], [], 0.0
            rounds = 0
            for _ in range(max_rounds):
                r = self.model.streaming_generate(
                    prompt_wav_path=REF_AUDIO,
                    max_new_speak_tokens_per_chunk=max_speak_tokens,
                    decode_mode=decode_mode)
                rounds += 1
                piece = self._shape(r)
                if piece["text"]:
                    texts.append(piece["text"])
                if piece["pcm"]:
                    pcm_parts.append(piece["pcm"])
                    audio_s += piece["audio_s"]
                # The model emits an utterance in ~1 s slices. `end_of_turn` fires per
                # slice, so stopping there truncates answers (measured: "你好，我是你的AI助").
                # Keep going while text keeps appearing, and stop on the first silent round.
                if not piece["text"] and not piece["pcm"]:
                    break
                if not piece["text"] and rounds > 1:
                    break
            rec["generate_s"] = round(time.time() - t0, 4)
            rec["rounds"] = rounds
            merged = {"pcm": b"".join(pcm_parts), "audio_s": round(audio_s, 3),
                      "text": "".join(texts),
                      "listen": not bool(texts), "end_of_turn": True,
                      "cost_llm": 0.0}
        rec.update(merged)
        rec["cost_all"] = rec["prefill_s"] + rec["generate_s"]
        return rec

    # ---- text completion for tutor/summaries ------------------------------
    def complete_text(self, prompt: str, max_speak_tokens: int = 120) -> str:
        """Text-only completion on the same model (used by tutor generation/summaries).

        Shares the omni model rather than loading a second one; it goes through the same
        decode loop as `text_turn`, so long JSON answers are not cut after one slice.
        """
        rec = self.text_turn(prompt, frame=None, max_speak_tokens=max_speak_tokens,
                             decode_mode="greedy", max_rounds=16)
        return (rec.get("text") or "").strip()

    # ---- barge-in ----------------------------------------------------------
    def request_stop_speaking(self) -> None:
        self.model.set_break_event()

    def clear_stop(self) -> None:
        self.model.clear_break_event()
