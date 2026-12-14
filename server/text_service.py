"""Dedicated text model service (separate process, separate DCU).

Why: the omni model is the realtime audio engine. Making a second instance of it do
chat, tool planning, Scene JSON and HTML generation was slow (45 s cold load, 21-44 s
per generation) and competed with the duplex session. This service hosts a small
instruction model (default Qwen2.5-3B-Instruct) on its own card and its own process:

    python -m uvicorn server.text_service:app --port 8770
    TEXT_DEVICE_FOR_SERVICE=2   (or --device via env)

Endpoints
    GET  /healthz                 {"ok", "model", "device", "vram_gib", "loaded_s"}
    POST /v1/complete             {"prompt","max_tokens","temperature"} ->
                                  {"text","ttft_s","gen_s","decode_tps","prompt_tokens","output_tokens"}
    POST /v1/stream               same input, Server-Sent Events of {"delta": "..."} then {"done": true}

Nothing here is MiniCPM-o; that model keeps the realtime audio/video path.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import compat

compat.apply()

MODEL_PATH = os.environ.get(
    "TEXT_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "models/Qwen2.5-3B-Instruct"),
)
DEVICE = int(os.environ.get("TEXT_SERVICE_DEVICE", "2"))
MAX_NEW = int(os.environ.get("TEXT_SERVICE_MAX_NEW", "768"))

app = FastAPI(title="local-omni text service")
_state: dict = {"model": None, "tok": None, "loaded_s": None, "load_error": None}
_lock = threading.Lock()


def _load() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map={"": DEVICE},
        low_cpu_mem_usage=True, trust_remote_code=True)
    model.eval()
    _state.update({"model": model, "tok": tok, "loaded_s": round(time.time() - t0, 1)})
    # Warm the decode path once: the first real request otherwise pays ~15 s of kernel
    # setup/autotune (measured: 3.7 tok/s cold vs 16.2 tok/s warm).
    try:
        _generate(Req(prompt="hi", max_tokens=4))
        _state["warmed"] = True
    except Exception as exc:
        _state["load_error"] = "warmup failed: %s" % exc


@app.on_event("startup")
async def _startup() -> None:
    # load in a thread so /healthz can answer "loading" instead of hanging
    threading.Thread(target=_load, daemon=True).start()


class Req(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.0


@app.get("/healthz")
async def healthz() -> dict:
    m = _state["model"]
    return {"ok": m is not None, "model": MODEL_PATH, "device": DEVICE,
            "loaded_s": _state["loaded_s"], "warmed": _state.get("warmed", False),
            "load_error": _state["load_error"],
            "vram_gib": round(torch.cuda.memory_allocated(DEVICE) / 2**30, 2)}


def _generate(req: Req) -> dict:
    if _state["model"] is None:
        raise RuntimeError("model still loading")
    tok, model = _state["tok"], _state["model"]
    messages = [{"role": "user", "content": req.prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(DEVICE)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=min(req.max_tokens, MAX_NEW),
                             do_sample=req.temperature > 0,
                             temperature=max(req.temperature, 0.01),
                             pad_token_id=tok.eos_token_id)
    gen_s = time.time() - t0
    new = out[0][inputs["input_ids"].shape[1]:]
    answer = tok.decode(new, skip_special_tokens=True).strip()
    return {"text": answer, "gen_s": round(gen_s, 3),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(new.shape[0]),
            "decode_tps": round(int(new.shape[0]) / gen_s, 1) if gen_s > 0 else None,
            # first token is not separable from a batched generate(); report the generation
            # time and tokens so callers do not mistake this for a true TTFT.
            "ttft_s": None}


@app.post("/v1/complete")
async def complete(req: Req) -> JSONResponse:
    if _state["model"] is None:
        return JSONResponse({"error": "model still loading"}, status_code=503)
    try:
        return JSONResponse(await asyncio.to_thread(_generate, req))
    except Exception as exc:
        return JSONResponse({"error": "%s: %s" % (type(exc).__name__, exc)}, status_code=500)


@app.post("/v1/stream")
async def stream(req: Req) -> StreamingResponse:
    """SSE stream: incrementally decode so the UI can show text as it appears."""
    if _state["model"] is None:
        return JSONResponse({"error": "model still loading"}, status_code=503)
    from transformers import TextIteratorStreamer

    tok, model = _state["tok"], _state["model"]
    text = tok.apply_chat_template([{"role": "user", "content": req.prompt}],
                                   tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    def run():
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=min(req.max_tokens, MAX_NEW),
                           do_sample=req.temperature > 0,
                           temperature=max(req.temperature, 0.01),
                           pad_token_id=tok.eos_token_id, streamer=streamer)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    async def gen():
        t0 = time.time()
        first = None
        for piece in streamer:
            if first is None:
                first = round(time.time() - t0, 3)
                yield "data: " + json.dumps({"first_token_s": first}, ensure_ascii=False) + "\n\n"
            yield "data: " + json.dumps({"delta": piece}, ensure_ascii=False) + "\n\n"
            await asyncio.sleep(0)
        yield "data: " + json.dumps({"done": True,
                                     "gen_s": round(time.time() - t0, 3)}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
