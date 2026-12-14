"""S4 gateway: native duplex + text turns + vision QA + tools + tutor + sessions.

One MiniCPM-o on one DCU. All model work is serialised by `engine.plock` (realtime
before background); CPU tools run in the thread pool; model-backed background work goes
through `ResourceManager` so it cannot starve the audio path.

Client -> server
    binary 0x01 + pcm16le 16 kHz   microphone chunk (~1 s)
    binary 0x02 + jpeg             visual frame (camera or screen)
    {"type":"mode","mode":"camera"|"screen"|"voice"}
    {"type":"barge_in","t":ms}
    {"type":"text","text":"...","voice_reply":false,"use_frame":false}
    {"type":"tool","name":"find","args":"MiniCPM-o docs"}
    {"type":"tool_cancel","id":"tool-xxxx"}
    {"type":"tutor","instruction":"..."}
    {"type":"tutor_edit","instruction":"..."}
    {"type":"scene_set","scene":{...}}          browser edits pushed back
    {"type":"session_new","name":"..."} | {"type":"session_load","id":"..."}
    {"type":"session_delete","id":"..."} | {"type":"session_list"}
    {"type":"config","fps":1,"jpeg_quality":0.65,"change_threshold":0.02}

Server -> client
    binary 0x03 + pcm16le 24 kHz   speech
    {"type":"ready"|"turn"|"text_reply"|"tool_task"|"tool_result"|"tutor_scene"
     |"tutor_error"|"session_state"|"config_state"|"event"|"error", ...}
"""
from __future__ import annotations

import asyncio
import io
import threading
import json
import os
import time

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .artifacts import ArtifactStore
from .duplex_engine import DuplexEngine
from .events import EventBus
from .addressing import Addressing
from .evidence import EvidenceLog
from .vad import EnergyVAD, RingBuffer
from .harness import Harness
from .memory import EventMemory
from .planner import (_extract_json as plan_json, looks_like_action, plan_prompt,
                      sanitize_plan, tool_help, validate_plan)
from .resources import PriorityLock, ResourceManager
from .sessions import SessionStore
from .timeline import Timeline
from .toolrouter import ToolRouter
from .tools import ToolRegistry, parse_command
from .text_backend import TextBackend
from .text_client import RemoteTextClient
from .tutor_service import TutorService, inject_csp, validate_scene
from .vision import FrameGate, VisualHistory

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(ROOT, "web")

RUN_DIR = os.environ.get("S2_RUN_DIR") or os.path.join(
    ROOT, "runs", "s4-server-%s" % time.strftime("%Y%m%dT%H%M%S"))
os.makedirs(RUN_DIR, exist_ok=True)

# Evidence log: append-only, metadata-only by default (EVIDENCE_MODE=research keeps
# payload references). Writer is a bounded async queue; overflow is recorded as a gap.
_asr = None

EVIDENCE_MODE = os.environ.get("EVIDENCE_MODE", "public")
EVIDENCE_PATH = os.path.join(RUN_DIR, "evidence-%s.jsonl" % time.strftime("%Y%m%dT%H%M%S"))
evidence = EvidenceLog(EVIDENCE_PATH, mode=EVIDENCE_MODE, session_id="srv")
SESSION_DIR = os.environ.get("S4_SESSION_DIR", os.path.join(ROOT, "sessions"))

engine = DuplexEngine(device=int(os.environ.get("S2_DEVICE", "0")),
                      attn=os.environ.get("S2_ATTN", "sdpa"))
# Text/tutor work can live on a second card: the duplex session must not queue behind a
# multi-second text generation. TEXT_DEVICE defaults to the duplex device; the launch
# script sets it to 1 when a second DCU is free.
text_backend = TextBackend(device=int(os.environ.get("TEXT_DEVICE", os.environ.get("S2_DEVICE", "0"))),
                           attn=os.environ.get("S2_ATTN", "sdpa"))
# Dedicated small model in its own process/GPU. Falls back to the in-process omni text
# backend when unset, which is also the regression baseline.
_remote_url = os.environ.get("TEXT_BACKEND_URL", "")
remote_text = RemoteTextClient(_remote_url) if _remote_url else None
text_impl = remote_text or text_backend
bus = EventBus(os.path.join(RUN_DIR, "events.jsonl"))
tools = ToolRegistry(allowed_roots=[ROOT], enabled=("calc", "find", "ls", "read", "search"))

# Same runtime contract as the public path: the internal tools differ in scope, not in
# lifecycle. File tools stay CPU-bound and synchronous, so the handler is a direct call.
from .tool_runtime import ToolRuntime, ToolSpec  # noqa: E402

def _internal_handler(name: str):
    def run(args: str = "", **kwargs):
        return tools.execute(name, args)
    return run


runtime = ToolRuntime(scope="internal")
for _name in sorted(tools.enabled):
    runtime.register(ToolSpec(name=_name, description=tools.describe_tool(_name) if hasattr(tools, "describe_tool") else _name,
                              input_schema={"required": []}, permission_scope="internal",
                              execution_mode="sync", side_effects="none", timeout_s=20.0,
                              handler=_internal_handler(_name)))
resources = ResourceManager()
sessions = SessionStore(SESSION_DIR, persist=os.environ.get("S4_PERSIST", "1") != "0")
router = ToolRouter(tools, resources, engine,
                    audit_path=os.path.join(RUN_DIR, "tools_audit.jsonl"),
                    text_backend=text_impl)
tutor = TutorService(engine, resources, bus, text_backend=text_impl)
artifacts = ArtifactStore(os.path.join(ROOT, "artifact_store"))
memory = EventMemory()
harness = Harness(memory, artifacts, sessions)

app = FastAPI(title="local-omni S4")
_ready = asyncio.Event()
_active: dict = {"ws": None}
CONFIG = {"fps": 1.0, "jpeg_quality": 0.65, "change_threshold": 0.02,
          "max_frame_side": 960, "voice_reply_default": False}
_current_scene: dict = {"scene": None, "source": None, "updated": None}
_current_artifact: dict = {"id": None, "kind": None}


@app.on_event("startup")
async def _startup() -> None:
    bus.bind_loop(asyncio.get_running_loop())
    engine.start()
    with open(os.path.join(RUN_DIR, "engine.json"), "w", encoding="utf-8") as fh:
        json.dump(engine.info, fh, ensure_ascii=False)
    bus.publish("session", {"event": "engine_ready", **engine.info})
    # Vision questions use the in-process omni text backend (the remote 3B is text-only).
    # Loading it takes ~45 s, so do it in the background instead of on the first question.
    def _warm_vision() -> None:
        # A cold first vision question cost 9–12 s; one tiny warm-up call at boot removes it.
        try:
            from PIL import Image as _Image
            text_backend.ensure_loaded()
            img = _Image.new("RGB", (64, 64), (20, 20, 20))
            t0 = time.time()
            text_backend.complete("What is in this image?", 8, img)
            bus.publish("session", {"event": "vision_warm", "s": round(time.time() - t0, 2)})
        except Exception:
            pass
    threading.Thread(target=_warm_vision, daemon=True).start()

    def _warm_asr() -> None:
        # First command used to pay ~40 s of instance loading; warm it at boot instead.
        try:
            import numpy as _np

            from .asr_backend import ASRBackend
            global _asr
            _asr = ASRBackend()
            t0 = time.time()
            try:
                _asr.transcribe(_np.zeros(16000, dtype=_np.float32))
            except Exception:
                pass
            bus.publish("session", {"event": "asr_warm", "s": round(time.time() - t0, 2)})
        except Exception:
            pass
    threading.Thread(target=_warm_asr, daemon=True).start()
    _ready.set()


# ---------------------------------------------------------------- static/admin
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(os.path.join(WEB, "index.html"))


@app.get("/tutor")
async def tutor_page() -> FileResponse:
    return FileResponse(os.path.join(WEB, "tutor.html"))


@app.get("/api/config")
async def api_config() -> dict:
    return CONFIG


@app.get("/api/state")
async def api_state() -> dict:
    return {"engine": engine.info, "text_backend": text_backend.info,
            "remote_text": remote_text.info if remote_text else None,
            "text_route": "remote" if remote_text else "in-process",
            "resources": resources.snapshot(),
            "tools": router.stats(), "sessions": sessions.memory(),
            "vision": {"freshness_s": None}, "config": CONFIG,
            "busy": _active["ws"] is not None, "run_dir": RUN_DIR}


@app.post("/api/text/stream")
async def api_text_stream(req: dict):
    """SSE proxy for typed chat: text appears while the model is still generating.

    Generation still runs on the dedicated text service; this endpoint only relays
    deltas so the UI does not wait for a complete answer.
    """
    from fastapi.responses import StreamingResponse

    prompt = (req.get("text") or "").strip()
    if not prompt:
        return JSONResponse({"error": "empty text"}, status_code=400)
    if remote_text is None:
        return JSONResponse({"error": "text service not configured"}, status_code=503)

    # typed streaming chat shares the same harness context as the websocket path
    harness.record("user", "text", prompt, refs={"kind": "stream_in"})
    prompt = harness.context(prompt) + "\n\nUser: " + prompt

    async def gen():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=256)

        def worker():
            try:
                for delta in remote_text.stream(prompt, int(req.get("max_tokens", 400))):
                    loop.call_soon_threadsafe(q.put_nowait, ("delta", delta))
            except Exception as exc:  # surfaced to the client, not swallowed
                loop.call_soon_threadsafe(q.put_nowait, ("error", "%s: %s" % (type(exc).__name__, exc)))
            finally:
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))

        asyncio.get_running_loop().run_in_executor(None, worker)
        t0 = time.time()
        first = None
        while True:
            kind, payload = await q.get()
            if kind == "delta":
                if first is None:
                    first = round(time.time() - t0, 3)
                    yield "data: " + json.dumps({"first_token_s": first}) + "\n\n"
                yield "data: " + json.dumps({"delta": payload}, ensure_ascii=False) + "\n\n"
            elif kind == "error":
                yield "data: " + json.dumps({"error": payload}, ensure_ascii=False) + "\n\n"
                return
            else:
                yield "data: " + json.dumps({"done": True,
                                             "gen_s": round(time.time() - t0, 3)}) + "\n\n"
                return

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/tools")
async def api_tools() -> dict:
    return {"tools": tools.describe(), "roots": [os.path.relpath(r, ROOT) for r in tools.allowed_roots]}


@app.get("/api/harness")
async def api_harness() -> dict:
    return harness.state()


@app.get("/api/memory")
async def api_memory(session: str, n: int = 20) -> dict:
    return {"session": session, "events": memory.recent(session, n), "stats": memory.stats(session)}


@app.get("/api/memory/search")
async def api_memory_search(session: str, q: str, k: int = 5) -> dict:
    hits = memory.search(session, q, k)
    return {"session": session, "query": q, "hits": hits,
            "note": "" if hits else "no record for this query"}


@app.get("/api/artifacts")
async def api_artifacts() -> dict:
    return {"artifacts": artifacts.list()}


@app.get("/api/artifacts/{aid}")
async def api_artifact(aid: str) -> JSONResponse:
    rec = artifacts.get(aid)
    if rec is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(rec)


@app.delete("/api/artifacts/{aid}")
async def api_artifact_delete(aid: str) -> dict:
    return {"deleted": artifacts.delete(aid)}


@app.get("/artifacts/{aid}/html")
async def artifact_html(aid: str):
    from fastapi.responses import HTMLResponse
    rec = artifacts.get(aid)
    if rec is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    block = next((b for b in rec["blocks"] if b.get("type") == "html"), None)
    if block is None:
        return JSONResponse({"error": "no html block"}, status_code=404)
    return HTMLResponse(inject_csp(block["html"]), headers={
        "Content-Security-Policy": ("default-src 'none'; style-src 'unsafe-inline'; "
                                    "script-src 'unsafe-inline'; img-src data: blob:; font-src data:"),
        "X-Frame-Options": "SAMEORIGIN",
    })


@app.websocket("/ws/asr")
async def ws_asr(ws: WebSocket) -> None:
    """Streaming transcription over the same 160 ms PCM frames the audio path uses."""
    await ws.accept()
    from .asr_stream import ASRStream

    stream = ASRStream(session_id="asr-" + str(id(ws)))
    await ws.send_text(json.dumps(stream.start()))
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "commit":
                    final = await asyncio.to_thread(stream.commit)
                    await ws.send_text(json.dumps(final, ensure_ascii=False))
                    stream.clear()
                elif data.get("type") == "clear":
                    stream.clear()
                    await ws.send_text(json.dumps({"type": "asr.cleared",
                                                   "segment_id": stream.segment_id}))
                continue
            payload = msg.get("bytes") or b""
            if not payload or payload[0] != 0x05:
                continue
            body = payload[1:]
            frame = np.frombuffer(body[12:], dtype="<i2").astype(np.float32) / 32768.0
            if frame.size == 0:
                continue
            for ev in await asyncio.to_thread(stream.append_pcm, frame):
                await ws.send_text(json.dumps(ev, ensure_ascii=False))
    except WebSocketDisconnect:
        pass
    finally:
        stream.close()


@app.post("/api/asr")
async def api_asr(req: dict) -> JSONResponse:
    """Transcribe one 16 kHz PCM16 clip (voice command path)."""
    import base64

    from .asr_backend import ASRBackend  # local import: heavy module

    b64 = req.get("pcm_b64") or ""
    if not b64:
        return JSONResponse({"error": "pcm_b64 required"}, status_code=400)
    try:
        pcm = np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(np.float32) / 32768.0
    except Exception as exc:
        return JSONResponse({"error": "bad audio: %s" % exc}, status_code=400)
    if pcm.size < 8000:
        return JSONResponse({"error": "clip too short"}, status_code=400)
    global _asr
    try:
        _asr = _asr or ASRBackend()
        rec = await resources.run("asr", lambda _job: asyncio.to_thread(_asr.transcribe, pcm),
                                  timeout=120.0)
    except Exception as exc:
        return JSONResponse({"error": "%s: %s" % (type(exc).__name__, exc)}, status_code=500)
    return JSONResponse({"text": rec.get("text", ""), "latency_s": rec.get("latency_s")})


@app.post("/api/vision_qa")
async def api_vision_qa(req: dict) -> JSONResponse:
    """Answer a question about one JPEG frame (used by the public relay).

    The public visitor's frame arrives here explicitly; the text-only model never pretends
    to see anything on its own.
    """
    import base64

    from PIL import Image

    prompt = (req.get("prompt") or "").strip()[:600]
    b64 = req.get("image_b64") or ""
    if not prompt or not b64:
        return JSONResponse({"error": "prompt and image_b64 required"}, status_code=400)
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as exc:
        return JSONResponse({"error": "bad image: %s" % exc}, status_code=400)
    try:
        rec = await resources.run(
            "vision_qa",
            lambda _job: asyncio.to_thread(text_backend.complete, prompt, 300, img),
            timeout=180.0)
    except Exception as exc:
        return JSONResponse({"error": "%s: %s" % (type(exc).__name__, exc)}, status_code=500)
    return JSONResponse({"text": rec["text"], "latency_s": rec.get("latency_s")})


@app.get("/api/tasks")
async def api_tasks() -> dict:
    return {"tasks": router.recent(20), "stats": router.stats()}


@app.get("/api/tasks/{tid}")
async def api_task(tid: str) -> JSONResponse:
    task = router.get(tid)
    if task is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(task)


@app.get("/api/sessions")
async def api_sessions() -> dict:
    return {"sessions": sessions.list()}


@app.get("/api/sessions/{sid}")
async def api_session(sid: str) -> JSONResponse:
    rec = sessions.get(sid)
    if rec is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return JSONResponse(rec)


@app.delete("/api/sessions/{sid}")
async def api_session_delete(sid: str) -> dict:
    return {"deleted": sessions.delete(sid)}


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": _ready.is_set(), "engine": engine.info, "run_dir": RUN_DIR}


app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/tutor-assets", StaticFiles(directory=os.path.join(ROOT, "tutor")), name="tutor")
os.makedirs(os.path.join(ROOT, "artifact_store", "images"), exist_ok=True)
app.mount("/artifacts/images", StaticFiles(directory=os.path.join(ROOT, "artifact_store", "images")),
          name="artifact-images")


# ---------------------------------------------------------------- turn helpers
def _turn_record(rec: dict, *, role: str, mode: str, kind: str) -> dict:
    return {"role": role, "text": rec.get("text") or "", "listen": rec.get("listen"),
            "audio_s": rec.get("audio_s"), "prefill_s": rec.get("prefill_s"),
            "generate_s": rec.get("generate_s"), "cost_llm": rec.get("cost_llm"),
            "cost_tts": rec.get("cost_tts"), "cost_token2wav": rec.get("cost_token2wav"),
            "mode": mode, "kind": kind}


@app.websocket("/ws")
async def ws_session(ws: WebSocket) -> None:
    await ws.accept()
    if not _ready.is_set():
        await ws.send_text(json.dumps({"type": "error", "msg": "model still loading"}))
        await ws.close()
        return
    if _active["ws"] is not None:
        await ws.send_text(json.dumps({"type": "error", "msg": "another session is active"}))
        await ws.close()
        return

    _active["ws"] = ws
    sid = time.strftime("%H%M%S")
    tl = Timeline(os.path.join(RUN_DIR, "session_%s.jsonl" % sid))
    audio_out: list[np.ndarray] = []
    pending_frames: list = []
    gate = FrameGate(CONFIG["change_threshold"])
    history = VisualHistory()
    mode = "camera"
    speaking = False
    sess = sessions.get(harness.session_id) or sessions.create(harness.session_id,
                                                                 sid=harness.session_id)
    engine.clear_stop()
    q = bus.subscribe()

    async def pump() -> None:
        while True:
            ev = await q.get()
            try:
                await ws.send_text(json.dumps({"type": "event", "event": ev}, ensure_ascii=False))
            except Exception:
                return

    pump_task = asyncio.create_task(pump())
    bus.publish("session", {"event": "session_start", "sid": sid, "session_id": sess["id"]})
    await ws.send_text(json.dumps({"type": "ready", "mode": mode, "tools": tools.describe(),
                                   "session": {"id": sess["id"]}, "config": CONFIG,
                                   **engine.info}))

    async def send_turn(rec: dict, kind: str, voice: bool = True) -> None:
        rec["mode"] = mode
        rec["session_id"] = sess["id"]
        await ws.send_text(json.dumps({"type": "turn", "kind": kind,
                                       **{k: v for k, v in rec.items() if k != "pcm"}},
                                      ensure_ascii=False))
        if voice and rec.get("pcm"):
            await ws.send_bytes(b"\x03" + rec["pcm"])
            audio_out.append(np.frombuffer(rec["pcm"], dtype="<i2"))
        sessions.append(sess["id"], _turn_record(rec, role="assistant" if kind != "text_in" else "user",
                                                mode=mode, kind=kind))
        if rec.get("text"):
            if kind == "audio":
                harness.record_voice_turn(rec["text"], audio_s=rec.get("audio_s") or 0.0,
                                          rtf=rec.get("rtf"))
            else:
                harness.record("assistant", "text", rec["text"], refs={"kind": kind, "mode": mode})
        evidence.emit("output.turn", modality="audio" if kind == "audio" else "text",
                      source="model", producer="duplex_engine", decision_timestamp=time.time(),
                      consume_timestamp=time.time(), model_id="MiniCPM-o-4.5",
                      model_version="hf", status="ok",
                      payload_ref=None)
        bus.publish("model", {"event": "turn", "kind": kind, "listen": rec.get("listen"),
                              "text": rec.get("text"), "prefill_s": rec.get("prefill_s"),
                              "generate_s": rec.get("generate_s"),
                              "cost_llm": rec.get("cost_llm"), "cost_tts": rec.get("cost_tts"),
                              "cost_token2wav": rec.get("cost_token2wav"), "mode": mode})

    # Latest-chunk-wins: audio arrives every ~1 s while a speaking chunk takes 2–3 s to
    # process. Without this the socket buffer grows and the model answers questions from
    # 10–20 s ago ("it keeps answering the previous question"). Keep only the newest
    # pending chunk and count what was dropped.
    # Speech-preserving queue: up to two speech windows are kept so a user's sentence is
    # not chopped, while non-speech windows are still dropped under load.
    inbox: dict = {"queue": [], "frames": [], "t": 0.0, "audio": None}
    # 160 ms control plane: frames land in a bounded ring, VAD runs per frame, and six
    # frames are aggregated into the ~1 s window the model actually consumes.
    ring = RingBuffer(60)
    vad = EnergyVAD(threshold=float(os.environ.get("VAD_THRESHOLD", "0.008")), hangover_frames=8)
    addr = Addressing()
    acc: list[np.ndarray] = []
    speech_prev = False
    silence_start = None
    audio_evt = asyncio.Event()
    stats = {"fed": 0, "dropped": 0}

    async def audio_worker() -> None:
        while True:
            await audio_evt.wait()
            audio_evt.clear()
            if not inbox["queue"]:
                inbox["audio"] = None
                continue
            chunk = inbox["queue"].pop(0)
            frames, inbox["frames"] = inbox["frames"], []
            t_recv = inbox["t"]
            inbox["audio"] = None
            if mode == "voice":
                frames = []
            bus.publish("input", {"event": "chunk", "n": len(chunk), "frames": len(frames),
                                  "mode": mode, "dropped": stats["dropped"]})
            evidence.emit("model.input", modality="audio", source="gateway",
                          producer="duplex_engine", decision_timestamp=time.time(),
                          consume_timestamp=time.time(), model_id="MiniCPM-o-4.5",
                          model_version="hf", policy_id="latest-chunk-wins",
                          policy_version="1", parent_event_ids=[inbox.get("ev")] if inbox.get("ev") else [],
                          status="ok")
            try:
                rec = await asyncio.to_thread(engine.feed, chunk, frames)
            except Exception as exc:  # surface it instead of stalling the stream
                await ws.send_text(json.dumps({"type": "error", "msg": "audio failed: %s" % exc}))
                continue
            stats["fed"] += 1
            rec["queue_wait_s"] = round(time.time() - t_recv, 3)   # arrival -> worker start
            rec["first_audio_s"] = round(time.time() - t_recv, 3)
            rec["dropped_chunks"] = stats["dropped"]
            await send_turn(rec, kind="audio")
            tl.event("turn", **{k: v for k, v in rec.items() if k != "pcm"},
                     e2e_from_recv=round(time.time() - t_recv, 4), dropped=stats["dropped"])

    worker_task = asyncio.create_task(audio_worker())

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                kind = data.get("type")

                if kind == "mode":
                    if data.get("mode") not in ("camera", "screen", "voice"):
                        await ws.send_text(json.dumps({"type": "error", "msg": "bad mode"}))
                        continue
                    mode = data["mode"]
                    pending_frames.clear()
                    sessions.note_mode(sess["id"], mode)
                    bus.publish("input", {"event": "mode_switch", "mode": mode})
                    await ws.send_text(json.dumps({"type": "mode_state", "mode": mode}))
                    tl.event("mode_switch", mode=mode)

                elif kind == "barge_in":
                    engine.request_stop_speaking()
                    speaking = False
                    # drop audio queued before the interruption: the model should hear what
                    # the user is saying now, not the tail of the previous request
                    stale = len(inbox["queue"])
                    inbox["queue"] = []
                    evidence.emit("control.barge_in", modality="audio", source="client",
                                  producer="ws", decision_timestamp=time.time(),
                                  status="interrupted", error_code=None,
                                  parent_event_ids=[inbox.get("ev")] if inbox.get("ev") else [])
                    if stale:
                        tl.event("barge_in_drop", queued=stale)
                    bus.publish("interrupt", {"event": "barge_in", "client_t": data.get("t")})
                    await ws.send_text(json.dumps({"type": "state", "speaking": False,
                                                   "reason": "barge_in"}))
                    tl.event("barge_in", client_t=data.get("t"))

                elif kind == "config":
                    for key in ("fps", "jpeg_quality", "change_threshold", "max_frame_side"):
                        if key in data:
                            CONFIG[key] = data[key]
                    gate = FrameGate(CONFIG["change_threshold"])
                    await ws.send_text(json.dumps({"type": "config_state", **CONFIG}))
                    bus.publish("input", {"event": "config", **CONFIG})

                elif kind == "text":
                    text = (data.get("text") or "").strip()
                    if not text:
                        continue
                    cmd = parse_command(text)
                    if cmd and cmd[0] in ("calc", "find", "ls", "read", "search"):
                        task = router.submit(cmd[0], cmd[1])
                        await ws.send_text(json.dumps({"type": "tool_task", **task.as_dict()},
                                                      ensure_ascii=False))
                        bus.publish("tool", {"event": "tool_submit", "tool": cmd[0], "id": task.id})
                        continue

                    # Run as a background task: a 10-20 s text generation must not stop
                    # the audio loop (measured failure before: WS keepalive timeout under
                    # duplex+text because the handler awaited the text job inline).
                    asyncio.create_task(_run_text(ws, data, history, sess, send_turn, tl,
                                                  lambda: mode))
                    continue

                elif kind == "tool":
                    name = data.get("name")
                    if name not in ("calc", "find", "ls", "read", "search", "summarize"):
                        await ws.send_text(json.dumps({"type": "error", "msg": "unknown tool"}))
                        continue
                    task = router.submit(name, data.get("args") or "")
                    memory.add(sess["id"], "tool", "%s %s" % (name, data.get("args") or ""),
                               refs={"task": task.id, "tool": name})
                    await ws.send_text(json.dumps({"type": "tool_task", **task.as_dict()},
                                                  ensure_ascii=False))
                    bus.publish("tool", {"event": "tool_submit", "tool": name, "id": task.id})

                elif kind == "tool_cancel":
                    ok = router.cancel(data.get("id") or "")
                    await ws.send_text(json.dumps({"type": "tool_result", "id": data.get("id"),
                                                   "status": "cancelled" if ok else "unknown"}))

                elif kind == "artifact":
                    prompt = (data.get("prompt") or "").strip()
                    if not prompt:
                        continue
                    want = data.get("kind") or "auto"
                    if want == "auto":
                        want = "html" if any(k in prompt.lower() for k in
                                             ("模拟器", "交互", "slider", "动画", "html", "计算器")) else "scene"
                    asyncio.create_task(_run_artifact(ws, prompt, want))
                    bus.publish("visual", {"event": "artifact_request", "kind": want,
                                           "prompt": prompt[:200]})

                elif kind == "artifact_edit":
                    instruction = (data.get("instruction") or "").strip()
                    if not instruction or _current_artifact.get("id") is None:
                        await ws.send_text(json.dumps({"type": "artifact_error",
                                                       "msg": "no artifact to edit"}))
                        continue
                    asyncio.create_task(_edit_artifact(ws, instruction))

                elif kind == "artifact_rollback":
                    aid = _current_artifact.get("id")
                    try:
                        rec = artifacts.rollback(aid, int(data.get("version")))
                        _current_artifact.update({"id": rec["id"], "kind": rec["kind"]})
                        await ws.send_text(json.dumps({"type": "artifact", "artifact": rec},
                                                      ensure_ascii=False))
                    except Exception as exc:
                        await ws.send_text(json.dumps({"type": "artifact_error", "msg": str(exc)}))

                elif kind == "artifact_list":
                    await ws.send_text(json.dumps({"type": "artifact_list",
                                                   "artifacts": artifacts.list()}))

                elif kind == "artifact_load":
                    rec = artifacts.get(data.get("id") or "")
                    if rec is None:
                        await ws.send_text(json.dumps({"type": "artifact_error", "msg": "not found"}))
                    else:
                        _current_artifact.update({"id": rec["id"], "kind": rec["kind"],
                                                  "blocks": rec["blocks"]})
                        await ws.send_text(json.dumps({"type": "artifact", "artifact": rec},
                                                      ensure_ascii=False))

                elif kind == "tutor":
                    instruction = (data.get("instruction") or "").strip()
                    if not instruction:
                        continue

                    asyncio.create_task(_run_tutor(ws, instruction, edit=False))
                    bus.publish("visual", {"event": "tutor_request", "instruction": instruction[:200]})

                elif kind == "tutor_edit":
                    instruction = (data.get("instruction") or "").strip()
                    if not instruction or not _current_scene["scene"]:
                        await ws.send_text(json.dumps({"type": "tutor_error",
                                                       "msg": "no scene to edit"}))
                        continue
                    asyncio.create_task(_run_tutor(ws, instruction, edit=True))

                elif kind == "scene_set":
                    scene = data.get("scene")
                    errs = validate_scene(scene) if scene else ["empty scene"]
                    if errs:
                        await ws.send_text(json.dumps({"type": "tutor_error",
                                                       "msg": "; ".join(errs[:3])}))
                    else:
                        _current_scene.update({"scene": scene, "source": "client_edit",
                                               "updated": time.time()})
                        await ws.send_text(json.dumps({"type": "tutor_scene", "scene": scene,
                                                       "source": "client_edit"}))

                elif kind == "session_new":
                    await ws.send_text(json.dumps({"type": "session_state", "status": "resetting"}))
                    reset = await asyncio.to_thread(engine.reset_session)
                    sid_new = harness.new_session()
                    sess = sessions.create(data.get("name") or sid_new, sid=sid_new)
                    history = VisualHistory()
                    gate = FrameGate(CONFIG["change_threshold"])
                    pending_frames.clear()
                    engine.clear_stop()
                    _current_scene.update({"scene": None, "source": None, "updated": None})
                    await ws.send_text(json.dumps({"type": "session_state", "session": {"id": sess["id"]},
                                                   **reset, "cleared": ["context", "break_flag",
                                                                        "visual_history"]}))

                elif kind == "session_load":
                    rec = sessions.get(data.get("id") or "")
                    if rec is None:
                        await ws.send_text(json.dumps({"type": "error", "msg": "no such session"}))
                    else:
                        sess = rec
                        await ws.send_text(json.dumps({"type": "session_state", "session": rec,
                                                       "turns": len(rec["turns"])}))

                elif kind == "session_delete":
                    ok = sessions.delete(data.get("id") or "")
                    await ws.send_text(json.dumps({"type": "session_state", "deleted": ok}))

                elif kind == "session_list":
                    await ws.send_text(json.dumps({"type": "session_state", "sessions": sessions.list()}))

                elif kind == "ping":
                    tl.event("ping", client_t=data.get("t"))
                continue

            payload = msg.get("bytes") or b""
            if not payload:
                continue
            tag, body = payload[0], payload[1:]

            if tag == 0x05:
                import struct as _struct
                seq = _struct.unpack("<I", body[0:4])[0]
                cap_ts = _struct.unpack("<d", body[4:12])[0]
                frame = np.frombuffer(body[12:], dtype="<i2").astype(np.float32) / 32768.0
                if frame.size == 0:
                    continue
                ring.push(seq, frame)
                voiced, rms = vad.is_speech(frame)
                if voiced and not speech_prev:
                    st = addr.on_speech_start()
                    await ws.send_text(json.dumps({"type": "vad_state", "state": st,
                                                   "speech": True, "rms": rms, "seq": seq}))
                    evidence.emit("control.vad", modality="audio", source="client",
                                  producer="energy_vad", capture_timestamp=cap_ts / 1000.0,
                                  arrival_timestamp=time.time(), clock_domain="browser_perf_ms",
                                  status=st)
                    speech_prev = True
                    silence_start = None
                elif not voiced and speech_prev:
                    st = addr.on_speech_end()
                    await ws.send_text(json.dumps({"type": "vad_state", "state": st,
                                                   "speech": False, "rms": rms, "seq": seq}))
                    evidence.emit("control.vad", modality="audio", source="client",
                                  producer="energy_vad", capture_timestamp=cap_ts / 1000.0,
                                  arrival_timestamp=time.time(), clock_domain="browser_perf_ms",
                                  status=st)
                    speech_prev = False
                    silence_start = time.time()
                if addr.state == "candidate":
                    addr.on_speech_frame()
                acc.append(frame)
                if len(acc) >= 6:                      # ~960 ms window for the model
                    audio = np.concatenate(acc)
                    acc = []
                    if len(inbox["queue"]) >= 2:
                        stats["dropped"] += 1
                        evidence.emit("decision.drop", modality="audio", source="policy",
                                      producer="latest_chunk_wins",
                                      decision_timestamp=time.time(),
                                      policy_id="speech-preserving", policy_version="2",
                                      status="dropped", error_code="backlog_full")
                        inbox["queue"].pop(0)
                    inbox["queue"].append(audio)
                    inbox["frames"], pending_frames = pending_frames, []
                    inbox["t"] = time.time()
                    ev = evidence.emit("input.audio.chunk", modality="audio", source="browser",
                                       producer="ws160", arrival_timestamp=inbox["t"],
                                       clock_domain="server_wall", status="ok",
                                       payload_ref=None)
                    inbox["ev"] = ev["event_id"]
                    audio_evt.set()
                continue

            if tag == 0x02:
                if mode == "voice":
                    bus.publish("input", {"event": "frame_dropped", "reason": "voice_mode"})
                    continue
                from PIL import Image
                try:
                    img = Image.open(io.BytesIO(body)).convert("RGB")
                except Exception as exc:
                    tl.event("frame_bad", err=type(exc).__name__)
                    continue
                keep, score = gate.gate(img)
                if not keep:
                    evidence.emit("decision.drop", modality="video", source="policy",
                                  producer="frame_gate", decision_timestamp=time.time(),
                                  policy_id="frame-change-gate", policy_version="1",
                                  status="dropped", error_code="below_change_threshold")
                    bus.publish("input", {"event": "frame_skipped", "diff": round(score or 0, 4)})
                    tl.event("frame_skipped", diff=round(score or 0, 4))
                    continue
                pending_frames.append(img)
                evidence.emit("input.video.frame", modality="video", source="browser",
                              producer="ws", arrival_timestamp=time.time(),
                              decision_timestamp=time.time(), status="kept",
                              payload_hash=None)
                history.add(img, mode=mode, diff=score, nbytes=len(body))
                harness.update_frame(img, mode, score)
                tl.event("frame_recv", bytes=len(body), w=img.width, h=img.height,
                         mode=mode, diff=None if score is None else round(score, 4))
                continue

            if tag != 0x01:
                tl.event("unknown_tag", tag=tag)
                continue

            if len(inbox["queue"]) >= 2:
                stats["dropped"] += 1
                evidence.emit("decision.drop", modality="audio", source="policy",
                              producer="latest_chunk_wins", decision_timestamp=time.time(),
                              policy_id="speech-preserving", policy_version="2",
                              parent_event_ids=[inbox.get("ev")] if inbox.get("ev") else [],
                              status="dropped", error_code="backlog_full")
                inbox["queue"].pop(0)
            inbox["queue"].append(np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0)
            inbox["frames"], pending_frames = pending_frames, []
            inbox["t"] = time.time()
            ev = evidence.emit("input.audio.chunk", modality="audio", source="browser",
                               producer="ws", arrival_timestamp=inbox["t"],
                               clock_domain="server_wall", timestamp_uncertainty=None,
                               status="ok")
            inbox["ev"] = ev["event_id"]
            audio_evt.set()
    except WebSocketDisconnect:
        pass
    finally:
        pump_task.cancel()
        if worker_task is not None:
            worker_task.cancel()
        bus.unsubscribe(q)
        if audio_out:
            import soundfile as sf
            sf.write(os.path.join(RUN_DIR, "session_%s.wav" % sid),
                     np.concatenate(audio_out), 24000)
        bus.publish("session", {"event": "session_end", "sid": sid})
        tl.event("session_end")
        tl.close()
        _active["ws"] = None


async def _run_tutor(ws: WebSocket, instruction: str, *, edit: bool) -> None:
    """Tutor generation/edit runs off the audio path and reports its own failure."""
    t0 = time.time()
    try:
        if edit:
            scene = await tutor.edit(_current_scene["scene"], instruction)
            source = "model_edit"
        else:
            scene = await tutor.generate(instruction)
            source = "model_generate"
        _current_scene.update({"scene": scene, "source": source, "updated": time.time()})
        await ws.send_text(json.dumps({"type": "tutor_scene", "scene": scene,
                                       "source": source, "latency_s": round(time.time() - t0, 2)},
                                      ensure_ascii=False))
        bus.publish("visual", {"event": "scene", "scene": scene.get("id"), "source": source,
                               "latency_s": round(time.time() - t0, 2)})
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        await ws.send_text(json.dumps({"type": "tutor_error", "msg": msg,
                                       "detail": tutor.last_error}, ensure_ascii=False))
        bus.publish("visual", {"event": "tutor_error", "msg": msg[:300]})


async def _run_artifact(ws: WebSocket, prompt: str, kind: str) -> None:
    """Generate a teaching artifact (scene or interactive HTML) off the audio path."""
    t0 = time.time()
    try:
        if kind == "html":
            doc = await tutor.generate_html(prompt)
            blocks = [{"id": "b1", "type": "html", "html": doc["html"]}]
            title = doc["title"]
        else:
            scene = await tutor.generate(prompt)
            blocks = [{"id": "b1", "type": "scene", "scene": scene}]
            title = scene.get("title") or prompt[:60]
        rec = artifacts.create(title=title, kind=kind, blocks=blocks)
        _current_artifact.update({"id": rec["id"], "kind": kind})
        harness.set_artifact(rec)
        _current_scene.update({"scene": blocks[0].get("scene"), "source": "artifact",
                               "updated": time.time()})
        await ws.send_text(json.dumps({"type": "artifact", "artifact": rec,
                                       "latency_s": round(time.time() - t0, 2)},
                                      ensure_ascii=False))
        bus.publish("visual", {"event": "artifact_created", "id": rec["id"], "kind": kind,
                               "latency_s": round(time.time() - t0, 2)})
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        await ws.send_text(json.dumps({"type": "artifact_error", "msg": msg,
                                       "detail": tutor.last_error,
                                       "raw_head": (tutor.last_raw or "")[:300]},
                                      ensure_ascii=False))
        bus.publish("visual", {"event": "artifact_error", "kind": kind, "msg": msg[:300]})


async def _edit_artifact(ws: WebSocket, instruction: str) -> None:
    """Natural-language edit of the current artifact; every edit is a new version."""
    aid = _current_artifact.get("id")
    rec = artifacts.get(aid) if aid else None
    if rec is None:
        await ws.send_text(json.dumps({"type": "artifact_error", "msg": "no artifact loaded"}))
        return
    t0 = time.time()
    try:
        blocks = json.loads(json.dumps(rec["blocks"]))
        for b in blocks:
            if b["type"] == "scene":
                b["scene"] = await tutor.edit(b["scene"], instruction)
                _current_scene.update({"scene": b["scene"], "source": "artifact_edit",
                                       "updated": time.time()})
            elif b["type"] == "html":
                doc = await tutor.edit_html(b["html"], instruction)
                b["html"] = doc["html"]
        updated = artifacts.update(aid, blocks=blocks, note=instruction[:120])
        _current_artifact.update({"id": updated["id"], "kind": updated["kind"]})
        harness.set_artifact(updated)
        await ws.send_text(json.dumps({"type": "artifact", "artifact": updated,
                                       "latency_s": round(time.time() - t0, 2)},
                                      ensure_ascii=False))
        bus.publish("visual", {"event": "artifact_edited", "id": aid,
                               "version": updated["version"],
                               "latency_s": round(time.time() - t0, 2)})
    except Exception as exc:
        msg = "%s: %s" % (type(exc).__name__, exc)
        await ws.send_text(json.dumps({"type": "artifact_error", "msg": msg},
                                      ensure_ascii=False))
        bus.publish("visual", {"event": "artifact_error", "kind": "edit", "msg": msg[:300]})

async def _run_text(ws, data, history, sess, send_turn, tl, get_mode) -> None:
    """Typed/vision turn through the unified harness.

    Order: shared context -> (optional) tool plan -> execute tools -> one answer that
    sees the results. Vision questions either carry a fresh frame (routed to the
    vision-capable model) or are told the frame is stale, so the text model never
    pretends to see pixels it does not have.
    """
    text = (data.get("text") or "").strip()
    if not text:
        return
    t0 = time.time()
    voice = bool(data.get("voice_reply", CONFIG["voice_reply_default"]))
    explicit_frame = bool(data.get("use_frame"))
    wants_vision = explicit_frame or bool(__import__("re").search(
        r"屏幕|画面|图上|截图|看到|显示|这张|screen|image|picture", text, __import__("re").I))
    frame = None
    vision_note = ""
    frame_age_at_attach = None
    if wants_vision:
        if harness.frame_is_fresh():
            frame = harness.frame()
            frame_age_at_attach = harness.frame_age_s()
            vision_note = "A fresh frame (%.0f s old) is attached." % (frame_age_at_attach or 0)
        else:
            age = harness.frame_age_s()
            vision_note = ("No fresh frame is available%s." %
                           (" (last frame %.0f s old)" % age if age is not None else ""))

    harness.record("user", "text", text, refs={"kind": "text_in", "mode": get_mode()})

    # -- tool planning (only when the request looks actionable) -------------
    tool_lines = []
    if looks_like_action(text):
        try:
            plan_res = await resources.run(
                "planner",
                lambda _job: asyncio.to_thread(text_impl.complete,
                                               plan_prompt(text, tool_help(tools)), 140),
                timeout=90.0)
            raw_plan = plan_json(plan_res.get("text", ""))
            calls = sanitize_plan(raw_plan)
            err = None if calls is not None else "invalid plan"
            if not calls:
                calls, err = validate_plan(raw_plan)
            if err:
                # one repair round with the validation error, then give up quietly
                fix_prompt = (plan_prompt(text, tool_help(tools)) +
                              "\n\nYour previous answer was rejected: %s. Reply with the "
                              "corrected JSON only." % err)
                try:
                    fix = await resources.run(
                        "planner_repair",
                        lambda _job: asyncio.to_thread(text_impl.complete, fix_prompt, 120),
                        timeout=60.0)
                    calls, err = validate_plan(plan_json(fix.get("text", "")))
                except Exception:
                    pass
            if err:
                tool_lines.append("(planner rejected: %s)" % err)
            elif calls:
                results = await asyncio.gather(*[_execute_planned(c, sess) for c in calls])
                tool_lines.extend(results)
        except Exception as exc:
            tool_lines.append("(planner failed: %s: %s)" % (type(exc).__name__, exc))

    # -- answer ------------------------------------------------------------
    context = harness.context(text, include_frame=wants_vision)
    prompt_parts = [context]
    if vision_note:
        prompt_parts.append("Vision status: " + vision_note)
    if tool_lines:
        prompt_parts.append("Tool results (real, just executed):\n" + "\n".join(tool_lines))
        prompt_parts.append("Answer the user using these results. Quote the numbers/paths "
                            "you were given; do not invent others.")
    prompt_parts.append("User: " + text)
    prompt = "\n\n".join(prompt_parts)
    try:
        impl = text_backend if frame is not None else text_impl
        rec = await resources.run(
            "text_turn",
            lambda _job: asyncio.to_thread(impl.complete, prompt, 320, frame),
            timeout=240.0)
    except Exception as exc:
        await ws.send_text(json.dumps({"type": "error", "msg": "text turn failed: %s" % exc}))
        tl.event("text_error", err=str(exc)[:200])
        return

    rec = {"text": rec["text"], "listen": False, "prefill_s": 0.0,
           "generate_s": rec.get("latency_s", 0.0), "cost_llm": 0.0,
           "cost_tts": 0.0, "cost_token2wav": 0.0,
           "backend": rec.get("backend", "text_backend"),
           "prompt_tokens": rec.get("prompt_tokens"),
           "output_tokens": rec.get("output_tokens"),
           "decode_tps": rec.get("decode_tps"),
           "session_id": harness.session_id,
           "used_frame": frame is not None,
           "tools": len(tool_lines), "tool_trace": tool_lines[:4]}
    rec["latency_s"] = round(time.time() - t0, 3)
    rec["vision_freshness_s"] = frame_age_at_attach
    if not voice:
        rec["pcm"] = b""
    await send_turn(rec, kind="vision_qa" if frame is not None else "text")
    harness.record("assistant", "text", rec["text"], refs={"kind": "text", "tools": len(tool_lines)})
    tl.event("text_turn", vision=frame is not None, voice=voice,
             latency_s=rec["latency_s"], tools=len(tool_lines), text=rec["text"][:120])


async def _execute_planned(call: dict, sess) -> str:
    """Run one planned call; return a compact, quotable result line.

    `scene`/`html` are routed to artifact generation (background) and reported as started.
    """
    name, args = call["tool"], call["args"]
    if name in ("scene", "html"):
        asyncio.create_task(_run_artifact(_active["ws"], args, name))
        harness.record_tool(name, args, "artifact", "started")
        return "artifact(%s) for %r: started in the background" % (name, args[:80])
    # Unified lifecycle: requested -> validated -> authorized -> ... -> committed/failed
    call_rec = await asyncio.to_thread(runtime.invoke, name, {"args": args},
                                       session_id=harness.session_id)
    harness.record_tool(name, args, call_rec.call_id, call_rec.status,
                        json.dumps(call_rec.result, ensure_ascii=False)[:300])
    if call_rec.status != "committed":
        return "%s(%s) failed: %s" % (name, args[:80], call_rec.error)
    return "%s(%s) -> %s" % (name, args[:80],
                             json.dumps(call_rec.result, ensure_ascii=False)[:600])


