"""Text service backed by an OpenAI-compatible endpoint.

Implements the same contract as `server/text_service.py` so `RemoteTextClient`, the
public gateway, the planner and the artifact generator work unchanged:
  GET  /healthz
  POST /v1/complete  {prompt, max_tokens, temperature} -> {text, gen_s, ...}
  POST /v1/stream    -> SSE lines {"delta": ...} ... {"done": true}

No silent fallback: upstream errors are returned as HTTP 502 with the upstream detail.
"""
from __future__ import annotations

import json
import os
import time

import urllib.error
import urllib.request

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("OPENAI_MODEL", "local-model")
API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
TIMEOUT = float(os.environ.get("OPENAI_TIMEOUT", "180"))
# Keep structured output in the content field for compatible chat templates.
DISABLE_THINKING = os.environ.get("OPENAI_DISABLE_THINKING", "1") != "0"

app = FastAPI(title="glimiboo-openai-text")
stats = {"calls": 0, "errors": 0}


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = "Bearer " + API_KEY
    return h


def _payload(prompt: str, max_tokens: int, temperature: float, stream: bool) -> dict:
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": temperature, "stream": stream}
    if DISABLE_THINKING:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _post(payload: dict, timeout: float) -> urllib.request.Request:
    return urllib.request.Request(UPSTREAM + "/v1/chat/completions",
                                  data=json.dumps(payload).encode(), headers=_headers())


@app.get("/healthz")
def health() -> dict:
    return {"ok": True, "model": MODEL, "upstream": UPSTREAM, "calls": stats["calls"],
            "errors": stats["errors"], "backend": "openai-compatible"}


@app.post("/v1/complete")
def complete(req: dict) -> JSONResponse:
    prompt = (req.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"error": "empty prompt"}, status_code=400)
    payload = _payload(prompt, int(req.get("max_tokens") or 256),
                       float(req.get("temperature") or 0.0), False)
    t0 = time.time()
    try:
        with urllib.request.urlopen(_post(payload, TIMEOUT), timeout=TIMEOUT) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as exc:
        stats["errors"] += 1
        return JSONResponse({"error": "upstream %s: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:300])},
                            status_code=502)
    except Exception as exc:
        stats["errors"] += 1
        return JSONResponse({"error": "%s: %s" % (type(exc).__name__, exc)}, status_code=502)
    stats["calls"] += 1
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        stats["errors"] += 1
        return JSONResponse({"error": "upstream returned no valid choice"}, status_code=502)
    choice = choices[0]
    message = choice.get("message")
    text = message.get("content") if isinstance(message, dict) else None
    if choice.get("finish_reason") != "stop":
        stats["errors"] += 1
        return JSONResponse({"error": "upstream did not finish normally",
                             "finish_reason": choice.get("finish_reason")}, status_code=502)
    if not isinstance(text, str) or not text.strip():
        stats["errors"] += 1
        return JSONResponse({"error": "upstream returned empty or invalid content"}, status_code=502)
    usage = data.get("usage") or {}
    gen_s = round(time.time() - t0, 3)
    out_tokens = usage.get("completion_tokens")
    return JSONResponse({"text": text, "gen_s": gen_s,
                         "output_tokens": out_tokens,
                         "prompt_tokens": usage.get("prompt_tokens"),
                         "decode_tps": round(out_tokens / gen_s, 1) if out_tokens else None,
                         "backend": "openai-compatible"})


@app.post("/v1/stream")
def stream(req: dict) -> StreamingResponse:
    prompt = (req.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"error": "empty prompt"}, status_code=400)
    payload = _payload(prompt, int(req.get("max_tokens") or 256),
                       float(req.get("temperature") or 0.0), True)

    def gen():
        stats["calls"] += 1
        t0 = time.time()
        saw_done = False
        has_text = False
        finish_reason = None
        try:
            with urllib.request.urlopen(_post(payload, TIMEOUT), timeout=TIMEOUT) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    chunk = line[6:]
                    if chunk == "[DONE]":
                        saw_done = True
                        break
                    obj = json.loads(chunk)
                    if "error" in obj:
                        raise ValueError("upstream stream error: %s" % obj["error"])
                    choices = obj.get("choices")
                    if choices == [] and "usage" in obj:
                        continue  # OpenAI usage-only terminal chunk.
                    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                        raise ValueError("upstream stream has no valid choice")
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    delta = (choice.get("delta") or {}).get("content")
                    if delta is not None:
                        if not isinstance(delta, str):
                            raise ValueError("upstream returned a non-text delta")
                        has_text = has_text or bool(delta.strip())
                        yield "data: " + json.dumps({"delta": delta}, ensure_ascii=False) + "\n\n"
            if not saw_done:
                raise ValueError("upstream stream ended without [DONE]")
            if finish_reason != "stop":
                raise ValueError("upstream finish_reason=%r" % finish_reason)
            if not has_text:
                raise ValueError("upstream completed without text")
        except Exception as exc:
            stats["errors"] += 1
            yield "data: " + json.dumps({"error": "%s: %s" % (type(exc).__name__, exc)},
                                        ensure_ascii=False) + "\n\n"
            return
        yield "data: " + json.dumps({"done": True, "gen_s": round(time.time() - t0, 2)}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
