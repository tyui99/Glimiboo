"""HTTP client for the dedicated text model service.

Same call shape as `TextBackend.complete`, so the tutor service and tool router do not
care which backend answers. The remote model is text-only: image questions still go to
the in-process MiniCPM-o instance (the only vision-capable path we have).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class RemoteTextClient:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.counters = {"calls": 0, "errors": 0, "empty": 0}

    def complete(self, prompt: str, max_new_tokens: int = 256, image=None,
                 temperature: float = 0.0) -> dict:
        if image is not None:
            raise ValueError("remote text model is text-only; use the vision path")
        body = json.dumps({"prompt": prompt, "max_tokens": max_new_tokens,
                           "temperature": temperature}).encode()
        req = urllib.request.Request(self.base_url + "/v1/complete", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            self.counters["errors"] += 1
            detail = exc.read().decode("utf-8", "ignore")[:300]
            raise RuntimeError("text service HTTP %s: %s" % (exc.code, detail))
        except urllib.error.URLError as exc:
            self.counters["errors"] += 1
            raise RuntimeError("text service unreachable: %s" % exc.reason)
        self.counters["calls"] += 1
        if not isinstance(data.get("text"), str) or not data["text"].strip():
            self.counters["empty"] += 1
            self.counters["errors"] += 1
            raise RuntimeError("text service returned empty or invalid text")
        return {"text": data.get("text", ""),
                "latency_s": round(time.time() - t0, 3),
                "gen_s": data.get("gen_s"),
                "decode_tps": data.get("decode_tps"),
                "prompt_tokens": data.get("prompt_tokens"),
                "output_tokens": data.get("output_tokens"),
                "backend": "remote"}

    def stream(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.0):
        """Yield text deltas from the service's SSE endpoint."""
        body = json.dumps({"prompt": prompt, "max_tokens": max_new_tokens,
                           "temperature": temperature}).encode()
        req = urllib.request.Request(self.base_url + "/v1/stream", data=body,
                                     headers={"Content-Type": "application/json"})
        has_text = False
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if "error" in ev:
                    raise RuntimeError("text service stream error: %s" % ev["error"])
                if "delta" in ev:
                    if not isinstance(ev["delta"], str):
                        raise RuntimeError("text service returned a non-text delta")
                    has_text = has_text or bool(ev["delta"].strip())
                    yield ev["delta"]
                if ev.get("done"):
                    if not has_text:
                        raise RuntimeError("text service completed without text")
                    return
        raise RuntimeError("text service stream ended without done")

    def health(self) -> dict:
        try:
            with urllib.request.urlopen(self.base_url + "/healthz", timeout=5) as r:
                return json.loads(r.read())
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @property
    def info(self) -> dict:
        return {"url": self.base_url, **self.counters, "health": self.health()}
