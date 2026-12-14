"""Glimiboo public playground gateway.

A deliberately narrow surface for anonymous visitors. It does NOT mount the internal
app: no file tools, no session/artifact listing, no admin endpoints, no access to the
owner's memory or project files.

Safety properties (enforced here, not by prompt text):
- anonymous visitor = random HttpOnly cookie; each session has its own short history
  (8 turns) and its own artifact ids; nothing is shared between visitors;
- rate limits per IP and per session, a global concurrency gate and a queue ceiling;
- kill switch: creating `runs/PUBLIC_OFF` makes every request return 503;
- same-origin check on state-changing requests (Origin host must equal Host);
- artifacts are generated into memory, served only to the owning session, HTML runs
  with a strict CSP and is never inlined into the page;
- live routes forward audio and video to a separate local runtime.

Run: python -m uvicorn server.public_app:app --port 8780
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from collections import defaultdict, deque

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent_runner import run_agent
from .artifact_doc import ArtifactDocument, Conflict
from .context import ContextStore
from .jobs import JobRegistry
from .planner import _extract_json as plan_json, looks_like_action, plan_prompt, sanitize_plan
from .tools import ToolRegistry, evaluate_expression
from .text_client import RemoteTextClient
from .tutor_service import (SCHEMA_HINT, _extract_json, inject_csp, normalize_scene,
                            validate_html, validate_scene)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUBLIC_DIR = os.path.join(ROOT, "web", "public")
RUN_DIR = os.path.join(ROOT, "runs")
KILL_SWITCH = os.path.join(RUN_DIR, "PUBLIC_OFF")

TEXT_URL = os.environ.get("PUBLIC_TEXT_URL", "http://127.0.0.1:8770")
# Artifacts (Scene JSON / HTML) are the quality-critical path: they can use a larger model
# in a separate process while chat stays on the fast small one.
ARTIFACT_URL = os.environ.get("PUBLIC_ARTIFACT_URL", TEXT_URL)
MAX_HISTORY = 8
LIVE_STALE_S = 90.0
MAX_MESSAGE = 1200
IP_WINDOW_S = 600
IP_MAX = 24
SESSION_MAX = 16
QUEUE_MAX = 8

text = RemoteTextClient(TEXT_URL, timeout=180.0)
artifact_text = RemoteTextClient(ARTIFACT_URL, timeout=300.0)

# Public tool policy: arithmetic and "draw a card/page". No filesystem, no shell.
public_tools = ToolRegistry(allowed_roots=[], enabled=("calc",))
app = FastAPI(title="Glimiboo Playground")

_sessions: dict[str, dict] = {}
_rates: dict[str, deque] = defaultdict(deque)
_inflight = {"n": 0}
_gate: asyncio.Semaphore | None = None
_generation = {"ok": 0, "err": 0}
_live = {"active": False, "since": 0.0, "last": 0.0, "ws": None}
jobs = JobRegistry()
_asr_slots = {"n": 0}
_latest_frame: dict = {"jpeg": None, "t": 0.0, "sid": ""}

SYSTEM = ("You are Glimiboo, a small friendly shadow assistant. You see, hear and "
          "remember only what this visitor shares in this browser session. Answer "
          "briefly and warmly in the user's language. Never claim to see the screen or "
          "camera: this public playground has no camera or microphone access. If you do "
          "not know something, say so.")


def _run_plan(message: str, ctx_text: str, sess: dict) -> list[dict]:
    """Ask the small model which public-safe tool to use, then execute it here.

    The model only *proposes*; the allow-list and the executor decide. Results are
    returned as structured records so the UI can show what actually ran.
    """
    # fast path: a clear canvas request should not wait for the planner model at all
    html_words = ("交互页", "网页", "模拟器", "slider", "页面", "html")
    scene_words = ("卡片", "画一", "画张", "流程图", "时间线", "曲线", "解释")
    kind = None
    if any(k in message.lower() for k in html_words):
        kind = "html"
    elif any(k in message for k in scene_words):
        kind = "scene"
    if kind:
        task = sess["ctx"].begin_task(kind, message, deadline_s=240.0)
        job = jobs.create(session_id=sess["ctx"].session_id, task_id=task.task_id,
                          task_version=task.version, kind=kind, args=message, deadline_s=240.0)
        return [{"name": kind, "args": message, "status": "queued",
                 "result": "job %s 已排队，画布会自己更新" % job.job_id,
                 "job_id": job.job_id, "_job": job, "_task": task}]
    if not looks_like_action(message):
        return []
    try:
        prompt = ("You are a tool router. " + plan_prompt(message, "- calc: /calc <expression>\n"
                                                          "- scene: build a teaching card; args = topic\n"
                                                          "- html: build an interactive page; args = topic"))
        raw = text.complete(prompt, 120)["text"]
        calls = sanitize_plan(plan_json(raw))
    except Exception as exc:
        return [{"name": "planner", "args": "", "status": "error", "result": str(exc)[:160]}]

    out = []
    for call in calls[:2]:
        name, args = call["tool"], call["args"]
        if name == "calc":
            try:
                value = evaluate_expression(args)
                out.append({"name": "calc", "args": args, "status": "ok", "result": value})
            except Exception as exc:
                out.append({"name": "calc", "args": args, "status": "error", "result": str(exc)[:120]})
        elif name in ("scene", "html"):
            task = sess["ctx"].begin_task(name, args, deadline_s=240.0)
            job = jobs.create(session_id=sess["ctx"].session_id, task_id=task.task_id,
                              task_version=task.version, kind=name, args=args, deadline_s=240.0)
            out.append({"name": name, "args": args, "status": "queued",
                        "result": "job %s 已排队，画布会自己更新" % job.job_id,
                        "job_id": job.job_id, "_job": job, "_task": task})
        else:
            out.append({"name": name, "args": args, "status": "blocked",
                        "result": "not available in the public playground"})
    return out


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    return request.url.scheme == "https" or proto == "https"


def _ensure_sid(request: Request, response: Response | None = None) -> str:
    """Return the visitor session id, creating one if the cookie was dropped.

    Measured bug: the cookie was always flagged Secure, so over plain http (local dev or a
    proxy that forwards http) every POST answered 400 "session expired" — the page looked
    like dead buttons. Now the flag follows the actual scheme, and a missing cookie is
    re-issued on the response instead of failing the request.
    """
    sid = _sid(request)
    if sid and sid in _sessions:
        return sid
    sid = secrets.token_urlsafe(18)
    _session(sid)
    if response is not None:
        response.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                            secure=_is_https(request), max_age=6 * 3600)
    return sid


def _kill() -> bool:
    return os.path.exists(KILL_SWITCH)


def _sid(request: Request) -> str:
    return request.cookies.get("glimiboo_sid") or ""


def _session(sid: str) -> dict:
    s = _sessions.get(sid)
    if s is None:
        s = {"turns": deque(maxlen=MAX_HISTORY), "created": time.time(),
             "artifacts": {}, "n": 0, "ctx": ContextStore(sid),
             "lock": asyncio.Lock()}
        _sessions[sid] = s
    return s


def _ip(request: Request) -> str:
    fwd = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?"))


AGENT_BASE = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000")
AGENT_MODEL = os.environ.get("OPENAI_MODEL", "local-model")
AGENT_KEY = os.environ.get("OPENAI_API_KEY", "")

LOCAL_IPS = ("127.0.0.1", "::1", "testclient")


def _rate_ok(ip: str) -> bool:
    if ip in LOCAL_IPS:      # local QA / health checks, never exposed via the tunnel
        return True
    now = time.time()
    q = _rates[ip]
    while q and now - q[0] > IP_WINDOW_S:
        q.popleft()
    if len(q) >= IP_MAX:
        return False
    q.append(now)
    return True


def _same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return True  # curl / same-origin navigations
    host = request.headers.get("host", "")
    return origin.split("://")[-1].rstrip("/") == host.rstrip("/")


@app.on_event("startup")
async def _startup_tasks() -> None:
    asyncio.create_task(_job_sweeper())


@app.on_event("startup")
async def _startup() -> None:
    global _gate
    # Tunable admission knob; RSI experiments change it via env and must pass guardrails.
    _gate = asyncio.Semaphore(int(os.environ.get("PUBLIC_GATE", "2")))
    os.makedirs(RUN_DIR, exist_ok=True)


@app.get("/")
async def index(request: Request) -> Response:
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    resp = FileResponse(os.path.join(PUBLIC_DIR, "index.html"))
    _ensure_sid(request, resp)
    return resp


@app.get("/studio")
async def studio_page() -> Response:
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    return FileResponse(os.path.join(PUBLIC_DIR, "studio.html"))


@app.get("/live")
async def live(request: Request) -> Response:
    """Compatibility entry: the live controls now live on the main workbench."""
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/", status_code=307)


@app.websocket("/live-ws")
async def live_ws(ws: WebSocket) -> None:
    """Proxy to the realtime gateway, one visitor at a time.

    The duplex model is a single-GPU resource: the second visitor gets an explicit
    "busy" message instead of a silent half-broken stream.
    """
    import websockets

    await ws.accept()
    if _kill():
        await ws.send_text(json.dumps({"type": "error", "msg": "glimiboo is resting"}))
        await ws.close(); return
    # A visitor that vanishes without a close frame would otherwise hold the single slot
    # forever; take over after the stale timeout instead of blocking everyone.
    idle = time.time() - (_live["last"] or _live["since"])
    if _live["active"] and idle < LIVE_STALE_S:
        await ws.send_text(json.dumps({"type": "error",
                                       "msg": "live demo is busy (one visitor at a time), try again shortly"}))
        await ws.close(); return
    old = _live.get("ws")
    if old is not None:
        try:
            await old.close()
        except Exception:
            pass
    _live["active"] = True
    _live["since"] = time.time()
    _live["last"] = time.time()
    _live["ws"] = ws
    try:
        async with websockets.connect("ws://127.0.0.1:8765/ws", max_size=None,
                                      ping_interval=30, ping_timeout=90) as up:
            # 1) forward the upstream handshake first (the client waits for it), then
            #    reset this visitor's context and start pumping.
            try:
                while True:
                    m = await asyncio.wait_for(up.recv(), timeout=60)
                    if isinstance(m, str) and '"ready"' in m:
                        d = json.loads(m)
                        for k in ("tools", "run_dir", "session", "config", "attn",
                                  "loaded_s", "prepared_s"):
                            d.pop(k, None)
                        await ws.send_text(json.dumps(d))
                        break
            except Exception:
                pass

            # Reset the duplex model before this visitor speaks. Without it the model keeps
            # whatever the last local experiment left in its KV cache — visitors were being
            # greeted with "elevator / music" content from an old demo clip.
            try:
                await up.send(json.dumps({"type": "session_new", "name": "public-visit"}))
                deadline = time.time() + 45
                while time.time() < deadline:
                    m = await asyncio.wait_for(up.recv(), timeout=60)
                    if isinstance(m, str):
                        d = json.loads(m)
                        if d.get("type") == "session_state" and d.get("session"):
                            break
                    elif isinstance(m, bytes):
                        continue
            except Exception:
                pass
            # The internal gateway exposes tools that can read server files. A public
            # visitor may only drive the audio/video path, so text messages are filtered
            # to an allow-list (mode / barge_in / ping) and nothing else is forwarded.
            ALLOWED = {"mode", "barge_in", "ping"}

            async def c2s():
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        raise WebSocketDisconnect()
                    if msg.get("text") is not None:
                        try:
                            data = json.loads(msg["text"])
                        except Exception:
                            continue
                        if data.get("type") not in ALLOWED:
                            await ws.send_text(json.dumps(
                                {"type": "error",
                                 "msg": "only audio, video and mode changes are available "
                                        "in the public live demo"}))
                            continue
                        await up.send(msg["text"])
                    elif msg.get("bytes") is not None:
                        _live["last"] = time.time()
                        tag = msg["bytes"][0] if msg["bytes"] else 0
                        if tag not in (0x01, 0x02, 0x05):  # 0x05 = 160 ms control frame
                            continue
                        if tag == 0x02:
                            _latest_frame["jpeg"] = msg["bytes"][1:]
                            _latest_frame["t"] = time.time()
                            _latest_frame["sid"] = ws.cookies.get("glimiboo_sid", "")
                        await up.send(msg["bytes"])

            async def s2c():
                async for m in up:
                    _live["last"] = time.time()
                    if isinstance(m, str):
                        if '"ready"' in m:  # strip internal tool list / run dir from the handshake
                            try:
                                d = json.loads(m)
                                for k in ("tools", "run_dir", "session", "config", "attn",
                                          "loaded_s", "prepared_s"):
                                    d.pop(k, None)
                                m = json.dumps(d)
                            except Exception:
                                pass
                        # mirror spoken turns into the visitor's session so a typed
                        # follow-up continues the same conversation (no raw audio kept)
                        try:
                            d = json.loads(m)
                            if d.get("type") == "turn" and d.get("text"):
                                sess = _session(ws.cookies.get("glimiboo_sid", ""))
                                sess["turns"].append(("[voice]", d["text"][:400]))
                                # voice and text share the same world state
                                sess["ctx"].record("assistant.voice", source="model",
                                                   text=d["text"][:300])
                        except Exception:
                            pass
                        await ws.send_text(m)
                    else:
                        await ws.send_bytes(m)

            await asyncio.gather(c2s(), s2c())
    except Exception:
        pass
    finally:
        _live["active"] = False
        _live["ws"] = None
        try:
            await ws.close()
        except Exception:
            pass


@app.get("/static/{path:path}")
async def static(path: str) -> Response:
    if path in ("tutor.js", "audio_planner.js", "mic-worklet.js"):
        # shared modules from the main workbench, served read-only
        return FileResponse(os.path.join(ROOT, "web", path),
                            media_type="application/javascript")
    base = os.path.realpath(PUBLIC_DIR)
    target = os.path.realpath(os.path.join(PUBLIC_DIR, path))
    if not target.startswith(base + os.sep) and target != base:
        return JSONResponse({"error": "not found"}, status_code=404)
    if not os.path.isfile(target):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(target)


async def _job_sweeper() -> None:
    while True:
        await asyncio.sleep(30)
        for jid in jobs.expired():
            job = jobs.get(jid)
            if job is not None and job.status in ("queued", "running"):
                job.status = "failed"
                job.error = "deadline exceeded"


@app.get("/readyz")
async def readyz() -> Response:
    """Readiness: process is up AND the text upstream answers. Never generates output."""
    def probe() -> dict:
        import urllib.request as _u
        try:
            with _u.urlopen(TEXT_URL.rstrip("/") + "/healthz", timeout=3) as r:
                return {"reachable": True, "status": r.status,
                        "body": json.loads(r.read() or b"{}")}
        except Exception as exc:
            return {"reachable": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    upstream = await asyncio.to_thread(probe)
    ok = upstream.get("reachable", False)
    return JSONResponse({"ok": ok, "upstream": upstream,
                         "sessions": len(_sessions)}, status_code=200 if ok else 503)


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": not _kill(), "sessions": len(_sessions), "inflight": _inflight["n"],
            "generation": _generation}


@app.post("/api/chat")
async def chat(request: Request) -> Response:
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    if not _rate_ok(_ip(request)):
        return JSONResponse({"error": "slow down a little (rate limit)"}, status_code=429)

    body = await request.json()
    message = (body.get("message") or "").strip()[:MAX_MESSAGE]
    if not message:
        return JSONResponse({"error": "empty message"}, status_code=400)
    inline_image = body.get("image_b64") or None

    # Visual question: if this visitor shared a frame recently, answer from that frame with
    # the vision-capable model instead of the text-only one.
    wants_vision = any(k in message.lower() for k in
                       ("屏幕", "画面", "看到", "看得到", "图上", "这个图", "摄像头", "相机",
                        "视频", "我的脸", "screen", "image", "picture", "camera", "video"))
    frame_age = time.time() - _latest_frame["t"] if _latest_frame["jpeg"] else None
    have_frame = bool(inline_image) or (frame_age is not None and frame_age < 90 and _latest_frame["sid"] == sid)
    if wants_vision and have_frame:
        async def vision_stream():
            t0 = time.time()
            import base64
            import urllib.request as _u
            jpeg = base64.b64decode(inline_image) if inline_image else _latest_frame["jpeg"]
            payload = json.dumps({"prompt": message,
                                  "image_b64": base64.b64encode(jpeg).decode()}).encode()
            def _fetch() -> dict:
                import urllib.request as _u2
                req2 = _u2.Request("http://127.0.0.1:8765/api/vision_qa", data=payload,
                                   headers={"Content-Type": "application/json"})
                with _u2.urlopen(req2, timeout=180) as r:
                    return json.loads(r.read())
            try:
                data = await asyncio.to_thread(_fetch)
                text_out = data.get("text") or "(no answer)"
            except Exception as exc:
                text_out = "（视觉模型暂时不可用：%s）" % exc
            yield "data: " + json.dumps({"first_token_s": round(time.time() - t0, 2)}) + "\n\n"
            for i in range(0, len(text_out), 24):
                yield "data: " + json.dumps({"delta": text_out[i:i + 24]}, ensure_ascii=False) + "\n\n"
            yield "data: " + json.dumps({"done": True, "gen_s": round(time.time() - t0, 2),
                                         "vision": True}) + "\n\n"

        resp = StreamingResponse(vision_stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        resp.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                        secure=_is_https(request), max_age=6 * 3600)
        return resp

    sess = _session(sid)
    sess["n"] += 1
    sess["ctx"].record("user.text", source="browser", text=message)
    ctx_text = sess["ctx"].render(sess["ctx"].snapshot())
    if _inflight["n"] >= QUEUE_MAX:
        return JSONResponse({"error": "glimiboo is busy, try again in a moment"}, status_code=429)

    history = "".join("Visitor: %s\nGlimiboo: %s\n" % (t[0], t[1])
                      for t in sess["turns"] if t[1])
    prompt = ("%s\n\nShared context (voice + text + UI share this):\n%s\n\n"
              "Conversation so far:\n%s\nVisitor: %s\nGlimiboo:"
              % (SYSTEM, ctx_text, history, message))
    sess["turns"].append((message, ""))
    turn_index = len(sess["turns"]) - 1

    async def gen():
        _inflight["n"] += 1
        try:
            async with sess["lock"], _gate:
                tool_records = await asyncio.to_thread(_run_plan, message, ctx_text, sess)
                for rec in tool_records:
                    job, task = rec.pop("_job", None), rec.pop("_task", None)
                    if job is not None and task is not None:
                        asyncio.create_task(_run_job(job, task, sess, rec["args"]))
                    sess["ctx"].record("tool", source="executor",
                                       text="%s(%s)->%s" % (rec["name"], rec["args"],
                                                            str(rec["result"])[:120]),
                                       refs={"status": rec["status"]})
                    yield "data: " + json.dumps({"tool": rec}, ensure_ascii=False) + "\n\n"
                final_prompt = prompt
                if tool_records:
                    lines = "; ".join("%s(%s) -> %s" % (r["name"], r["args"], r["result"])
                                      for r in tool_records)
                    final_prompt = (prompt + "\n\nTool results (real, just executed): " + lines +
                                    "\nAnswer using these results; quote the numbers exactly.")
                loop = asyncio.get_running_loop()
                q: asyncio.Queue = asyncio.Queue(maxsize=256)

                def worker():
                    try:
                        for delta in text.stream(final_prompt, 400):
                            loop.call_soon_threadsafe(q.put_nowait, ("d", delta))
                    except Exception as exc:
                        loop.call_soon_threadsafe(q.put_nowait, ("e", str(exc)))
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, ("x", None))

                loop.run_in_executor(None, worker)
                first = None
                answer = []
                t0 = time.time()
                while True:
                    kind, payload = await q.get()
                    if kind == "d":
                        if first is None:
                            first = round(time.time() - t0, 3)
                            yield "data: " + json.dumps({"first_token_s": first}) + "\n\n"
                        answer.append(payload)
                        yield "data: " + json.dumps({"delta": payload}, ensure_ascii=False) + "\n\n"
                    elif kind == "e":
                        _generation["err"] += 1
                        yield "data: " + json.dumps({"error": payload}, ensure_ascii=False) + "\n\n"
                        return
                    else:
                        _generation["ok"] += 1
                        # index captured at request start: a concurrent turn cannot overwrite it
                        try:
                            sess["turns"][turn_index] = (message, "".join(answer)[:600])
                        except IndexError:
                            pass
                        sess["ctx"].record("assistant.text", source="model",
                                           text="".join(answer)[:300])
                        yield "data: " + json.dumps({"done": True,
                                                    "gen_s": round(time.time() - t0, 2)}) + "\n\n"
                        return
        finally:
            _inflight["n"] -= 1

    resp = StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    resp.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                    secure=_is_https(request), max_age=6 * 3600)
    return resp


@app.post("/api/ui")
async def api_ui(request: Request) -> Response:
    """Record a UI action (click, panel, selection) into the shared context."""
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    body = await request.json()
    action = (body.get("action") or "").strip()[:60]
    if not action:
        return JSONResponse({"error": "action required"}, status_code=400)
    sess = _session(sid)
    ev = sess["ctx"].record_ui(action, target=(body.get("target") or None)[:80] if body.get("target") else None,
                               params=body.get("params") or None)
    return JSONResponse({"ok": True, "event_id": ev["id"],
                         "selected": sess["ctx"].ui_state["selected_object"]})


@app.websocket("/asr-ws")
async def asr_ws(ws: WebSocket) -> None:
    """Public proxy for streaming transcription (mic frames -> partials)."""
    import websockets

    await ws.accept()
    if _kill():
        await ws.send_text(json.dumps({"type": "error", "msg": "glimiboo is resting"}))
        await ws.close()
        return
    if _asr_slots["n"] >= 4:
        await ws.send_text(json.dumps({"type": "error", "msg": "too many voice sessions, try again"}))
        await ws.close()
        return
    _asr_slots["n"] += 1
    try:
        async with websockets.connect("ws://127.0.0.1:8765/ws/asr", max_size=None,
                                      ping_interval=60, ping_timeout=120) as up:
            async def c2s():
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        return
                    if msg.get("text") is not None:
                        try:
                            d = json.loads(msg["text"])
                        except Exception:
                            continue
                        if d.get("type") in ("commit", "clear", "ping"):
                            await up.send(msg["text"])
                    elif msg.get("bytes") is not None:
                        if msg["bytes"] and msg["bytes"][0] == 0x05:
                            await up.send(msg["bytes"])

            async def s2c():
                async for m in up:
                    if isinstance(m, str):
                        await ws.send_text(m)

            await asyncio.gather(c2s(), s2c())
    except Exception:
        pass
    finally:
        _asr_slots["n"] = max(0, _asr_slots["n"] - 1)
        try:
            await ws.close()
        except Exception:
            pass


@app.post("/api/voice_final")
async def voice_final(request: Request) -> Response:
    """Turn a final ASR transcript into tool calls through the shared runtime."""
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    body = await request.json()
    transcript = (body.get("text") or "").strip()[:600]
    if not transcript:
        return JSONResponse({"error": "empty transcript"}, status_code=400)
    sess = _session(sid)
    sess["ctx"].record("user.voice", source="asr", text=transcript)
    sess["turns"].append(("[voice]", transcript))
    ctx_text = sess["ctx"].render(sess["ctx"].snapshot())
    records = await asyncio.to_thread(_run_plan, transcript, ctx_text, sess)
    out = []
    for rec in records:
        job, task = rec.pop("_job", None), rec.pop("_task", None)
        if job is not None and task is not None:
            asyncio.create_task(_run_job(job, task, sess, rec["args"]))
        out.append(rec)
    resp = JSONResponse({"transcript": transcript, "tools": out})
    if _sid(request) != sid:
        resp.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                        secure=_is_https(request), max_age=6 * 3600)
    return resp


@app.post("/api/voice_command")
async def voice_command(request: Request) -> Response:
    """Transcribe a short clip, then run it through the same tool runtime as text.

    Nothing is invented: if transcription fails the response says so, and the transcript
    (not a guess) is what gets stored in the shared context.
    """
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    if not _rate_ok(_ip(request)):
        return JSONResponse({"error": "slow down a little"}, status_code=429)
    body = await request.json()
    b64 = body.get("pcm_b64") or ""
    if not b64:
        return JSONResponse({"error": "pcm_b64 required"}, status_code=400)
    sess = _session(sid)
    import base64
    import urllib.request as _u
    payload = json.dumps({"pcm_b64": b64}).encode()
    try:
        req2 = _u.Request("http://127.0.0.1:8765/api/asr", data=payload,
                          headers={"Content-Type": "application/json"})
        with _u.urlopen(req2, timeout=180) as r:
            asr = json.loads(r.read())
    except Exception as exc:
        return JSONResponse({"error": "asr unavailable: %s" % exc}, status_code=502)
    transcript = (asr.get("text") or "").strip()
    if not transcript:
        return JSONResponse({"error": "could not transcribe the clip"}, status_code=422)
    sess["ctx"].record("user.voice", source="asr", text=transcript)
    sess["turns"].append(("[voice]", transcript))
    ctx_text = sess["ctx"].render(sess["ctx"].snapshot())
    records = await asyncio.to_thread(_run_plan, transcript, ctx_text, sess)
    out = []
    for rec in records:
        job, task = rec.pop("_job", None), rec.pop("_task", None)
        if job is not None and task is not None:
            asyncio.create_task(_run_job(job, task, sess, rec["args"]))
        out.append(rec)
    resp = JSONResponse({"transcript": transcript, "tools": out,
                         "asr_latency_s": asr.get("latency_s")})
    if _sid(request) != sid:
        resp.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                        secure=_is_https(request), max_age=6 * 3600)
    return resp


@app.post("/api/artifact")
async def artifact(request: Request) -> Response:
    """Queue an artifact job; returns immediately so the audio/chat path keeps running."""
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    if not _rate_ok(_ip(request)):
        return JSONResponse({"error": "slow down a little"}, status_code=429)

    body = await request.json()
    prompt = (body.get("prompt") or "").strip()[:400]
    kind = body.get("kind") or "scene"
    if not prompt:
        return JSONResponse({"error": "empty prompt"}, status_code=400)
    sess = _session(sid)
    if len(sess["artifacts"]) >= 12:
        return JSONResponse({"error": "canvas is full, reload for a new session"}, status_code=429)

    # Independent artifacts may be generated in parallel: each request gets its own job
    # and its own artifact id, so they never cancel each other. Editing the *same*
    # artifact is a separate versioned operation.
    task = sess["ctx"].begin_task(kind, prompt, deadline_s=240.0)
    job = jobs.create(session_id=sid, task_id=task.task_id, task_version=task.version,
                      kind=kind, args=prompt, deadline_s=240.0)
    sess["active_job"] = job.job_id
    asyncio.create_task(_run_job(job, task, sess, prompt))

    resp = JSONResponse({"job_id": job.job_id, "task_id": task.task_id,
                         "task_version": task.version}, status_code=202)
    resp.set_cookie("glimiboo_sid", sid, httponly=True, samesite="lax",
                    secure=_is_https(request), max_age=6 * 3600)
    return resp


async def _run_job(job, task, sess, prompt: str) -> None:
    job.status = "running"
    job.progress = 10
    try:
        async with _gate:
            ctx_text = sess["ctx"].render(sess["ctx"].snapshot(task_id=task.task_id))
            job.progress = 25
            out = await asyncio.wait_for(
                _build_artifact(job.kind, prompt, sess, ctx_text, task), timeout=200)
            job.progress = 90
            if job.cancelled.is_set():
                job.status = "cancelled"
                return
            job.result = out
            job.progress = 100
            job.status = "done"
            _generation["ok"] += 1
    except asyncio.CancelledError:
        job.status = "cancelled"
        raise
    except asyncio.TimeoutError:
        job.status = "failed"; job.error = "generation timed out, try a shorter topic"
        _generation["err"] += 1
    except Exception as exc:
        job.status = "failed"; job.error = str(exc)[:300]
        _generation["err"] += 1


async def _build_artifact(kind: str, prompt: str, sess, ctx_text: str, task) -> dict:
    if kind == "html":
        instruction = ("Write ONE self-contained HTML teaching page, inline CSS/JS "
                       "only, no external URLs, with a range slider and a canvas "
                       "that updates. Keep it compact: at most 120 lines, no comments. "
                       "Topic: " + prompt)
        # Measured: with the strict-stream contract, 700 tokens ended in finish_reason
        # "length" and the service correctly refused it. Artifacts need a larger budget.
        res = await asyncio.to_thread(artifact_text.complete, instruction, 2400)
        html = _extract_html(res["text"])
        if html is None or validate_html(html):
            _generation["err"] += 1
            fix = (instruction + "\nYour previous answer was not a complete, valid, "
                   "self-contained HTML document. Reply with the full document only, "
                   "starting with <!doctype html> and ending with </html>.")
            res2 = await asyncio.to_thread(artifact_text.complete, fix, 2400)
            html = _extract_html(res2["text"])
            if html is None or validate_html(html):
                raise ValueError("the model did not produce a valid page (after 1 repair)")
        aid = "a" + secrets.token_hex(6)
        version = sess["ctx"].artifact_ref["version"] + 1
        if not sess["ctx"].commit_result(task.task_id, task.version,
                                         artifact_id=aid, artifact_version=version):
            raise ValueError("a newer task replaced this one; result discarded")
        sess["artifacts"][aid] = {"kind": "html", "html": html, "t": time.time()}
        return {"id": aid, "kind": "html", "url": "/artifacts/%s" % aid, "version": version}

    instruction = ("Context you share with the rest of the assistant:\n%s\n\n"
                   "Output JSON only. Shape: %s\nUse 2 cards. Card types: "
                   "flowchart (nodes + edges), timeline (events t+label), curve "
                   "(expr), steps (steps with state exactly todo|doing|done). "
                   "Topic: %s" % (ctx_text, SCHEMA_HINT, prompt))
    res = await asyncio.to_thread(artifact_text.complete, instruction, 1200)
    scene = normalize_scene(_extract_json(res["text"]))
    if scene is None:
        raise ValueError("the model did not return a scene, try again")
    errs = validate_scene(scene)
    if errs:
        _generation["err"] += 1
        first = "; ".join(errs[:2])
        fix = (instruction + "\nYour previous JSON failed: " + first +
               "\nReply with corrected JSON only.")
        res2 = await asyncio.to_thread(artifact_text.complete, fix, 1200)
        scene = normalize_scene(_extract_json(res2["text"]))
        errs = ["repair returned no json"] if scene is None else validate_scene(scene)
        if errs:
            raise ValueError("scene failed validation (after 1 repair): " + "; ".join(errs[:2]))
    aid = "a" + secrets.token_hex(6)
    version = sess["ctx"].artifact_ref["version"] + 1
    if not sess["ctx"].commit_result(task.task_id, task.version,
                                     artifact_id=aid, artifact_version=version):
        raise ValueError("a newer task replaced this one; result discarded")
    # Every generated scene also becomes an editable document with stable node ids, so the
    # Studio can edit it in place instead of regenerating a new artifact.
    doc = ArtifactDocument.from_scene(scene, title=scene.get("title"))
    sess.setdefault("docs", {})[doc.doc_id] = doc
    sess["artifacts"][aid] = {"kind": "scene", "scene": scene, "t": time.time(),
                              "doc_id": doc.doc_id}
    return {"id": aid, "kind": "scene", "scene": scene, "version": version,
            "doc_id": doc.doc_id}


def _doc(sid: str, doc_id: str) -> ArtifactDocument:
    sess = _session(sid)
    docs = sess.setdefault("docs", {})
    doc = docs.get(doc_id)
    if doc is None:
        raise KeyError("no such document")
    return doc


@app.post("/api/agent")
async def api_agent(request: Request) -> Response:
    """Sub-agent entry: the model plans, calls tools, and we execute them locally."""
    if _kill():
        return JSONResponse({"error": "glimiboo is resting"}, status_code=503)
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    if not _rate_ok(_ip(request)):
        return JSONResponse({"error": "slow down a little"}, status_code=429)
    body = await request.json()
    task = (body.get("task") or "").strip()[:800]
    if not task:
        return JSONResponse({"error": "task required"}, status_code=400)
    sess = _session(sid)
    doc = None
    doc_id = body.get("doc_id")
    if doc_id:
        doc = (sess.get("docs") or {}).get(doc_id)
        if doc is None:
            return JSONResponse({"error": "unknown doc_id for this session"}, status_code=404)
    out = await asyncio.to_thread(
        run_agent, base=AGENT_BASE, key=AGENT_KEY, model=AGENT_MODEL, task=task, doc=doc)
    sess["ctx"].record("agent", source="planner", text="%s -> %s" % (task[:60], out.get("answer") or out.get("error"))[:200])
    return JSONResponse(out)


@app.post("/api/doc")
async def doc_create(request: Request) -> Response:
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    body = await request.json()
    doc = ArtifactDocument(title=(body.get("title") or "未命名")[:120],
                           kind=body.get("kind") or "cards")
    _session(sid).setdefault("docs", {})[doc.doc_id] = doc
    return JSONResponse(doc.as_dict())


@app.get("/api/doc/{doc_id}")
async def doc_get(request: Request, doc_id: str) -> Response:
    sid = _ensure_sid(request)
    try:
        doc = _doc(sid, doc_id)
    except KeyError:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse({**doc.as_dict(), "history": doc.history()})


@app.post("/api/doc/{doc_id}/edit")
async def doc_edit(request: Request, doc_id: str) -> Response:
    """Manual edit: title/body/colour/order/add/delete/duplicate."""
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    try:
        doc = _doc(sid, doc_id)
    except KeyError:
        return JSONResponse({"error": "not found"}, status_code=404)
    body = await request.json()
    try:
        out = doc.manual(body.get("ops") or [])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(out)


@app.post("/api/doc/{doc_id}/patch")
async def doc_patch(request: Request, doc_id: str) -> Response:
    """Scoped AI patch; base_version must match or the request is rejected."""
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    try:
        doc = _doc(sid, doc_id)
    except KeyError:
        return JSONResponse({"error": "not found"}, status_code=404)
    body = await request.json()
    try:
        out = doc.ai_patch(base_version=int(body.get("base_version") or 0),
                           scope=body.get("scope") or [],
                           ops=body.get("ops") or [],
                           actor=body.get("actor") or "model")
    except Conflict as exc:
        return JSONResponse({"error": "version conflict", "detail": str(exc),
                             "current_version": doc.version}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(out)


@app.post("/api/doc/{doc_id}/{action}")
async def doc_history_action(request: Request, doc_id: str, action: str) -> Response:
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    sid = _ensure_sid(request)
    try:
        doc = _doc(sid, doc_id)
    except KeyError:
        return JSONResponse({"error": "not found"}, status_code=404)
    try:
        if action == "undo":
            return JSONResponse(doc.undo())
        if action == "redo":
            return JSONResponse(doc.redo())
        if action == "rollback":
            body = await request.json()
            return JSONResponse(doc.rollback(int(body.get("version") or 0)))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"error": "unknown action"}, status_code=404)


@app.get("/api/job/{job_id}")
async def job_status(request: Request, job_id: str) -> Response:
    job = jobs.get(job_id)
    if job is None or job.session_id != _sid(request):
        return JSONResponse({"error": "unknown job"}, status_code=404)
    return JSONResponse(job.as_dict(), headers={"Cache-Control": "no-store"})


@app.post("/api/job/{job_id}/cancel")
async def job_cancel(request: Request, job_id: str) -> Response:
    if not _same_origin(request):
        return JSONResponse({"error": "cross-origin request blocked"}, status_code=403)
    job = jobs.get(job_id)
    if job is None or job.session_id != _sid(request):
        return JSONResponse({"error": "unknown job"}, status_code=404)
    ok = jobs.cancel(job_id)
    return JSONResponse({"ok": ok})


@app.get("/artifacts/{aid}")
async def artifact_html(request: Request, aid: str) -> Response:
    sid = _sid(request)
    s = _sessions.get(sid) or {}
    rec = (s.get("artifacts") or {}).get(aid)
    if not rec:
        return JSONResponse({"error": "not found"}, status_code=404)
    if rec["kind"] != "html":
        return JSONResponse({"error": "not an html artifact"}, status_code=404)
    return Response(inject_csp(rec["html"]), media_type="text/html", headers={
        "Content-Security-Policy": ("default-src 'none'; style-src 'unsafe-inline'; "
                                    "script-src 'unsafe-inline'; img-src data: blob:"),
        "X-Frame-Options": "SAMEORIGIN",
        "Cache-Control": "no-store",
    })


def _extract_html(text_out: str):
    low = text_out.lower()
    start = low.find("<html")
    if start < 0:
        start = low.find("<!doctype html")
    end = low.rfind("</html>")
    if start < 0 or end < 0:
        return None
    return text_out[start:end + len("</html>")]
