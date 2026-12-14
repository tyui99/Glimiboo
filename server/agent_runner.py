"""Minimal sub-agent entry: a bounded tool-calling loop on an OpenAI-compatible model.

This is the "agent entry" the endpoint was missing: it lets a caller hand a task to the
configured chat service, which may call tools; the runner executes them through our own
ToolRuntime and feeds the results back, up to `max_steps`. Every step is recorded, and the
loop stops on a final answer, on budget exhaustion, or on a tool error.

Supported tools (all executed locally, never by the model): calc, doc_list, doc_set_text.
The document tools operate on the caller's own session document and enforce version scope.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .tools import evaluate_expression

TOOLS_SPEC = [
    {"type": "function", "function": {
        "name": "calc", "description": "Evaluate an arithmetic expression (numbers, + - * / **, exp/log/sqrt/sin/cos).",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}},
    {"type": "function", "function": {
        "name": "doc_list", "description": "List the nodes of the current canvas document (id, type, title, text).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "doc_set_text", "description": "Replace the text of one node in the current canvas document.",
        "parameters": {"type": "object", "properties": {
            "node_id": {"type": "string"}, "text": {"type": "string"}},
            "required": ["node_id", "text"]}}},
]


def _chat(base: str, key: str, model: str, messages: list, timeout: float) -> dict:
    payload = {"model": model, "messages": messages, "tools": TOOLS_SPEC,
               "max_tokens": 600, "temperature": 0.0,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + key} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_agent(*, base: str, key: str, model: str, task: str, doc=None,
              max_steps: int = 4, timeout: float = 90.0) -> dict:
    """Run one agent task. `doc` is an ArtifactDocument or None (document tools then fail)."""
    messages = [{"role": "system", "content":
                 "You are Glimiboo's planner. Use tools when they help. Answer in Chinese, "
                 "concisely. Never claim you edited a document unless doc_set_text succeeded."},
                {"role": "user", "content": task}]
    steps: list[dict] = []
    t0 = time.time()
    for i in range(max_steps):
        try:
            data = _chat(base, key, model, messages, timeout)
        except urllib.error.HTTPError as exc:
            return {"ok": False, "error": "upstream %s: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:200]),
                    "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
        except Exception as exc:
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                    "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            text = (msg.get("content") or "").strip()
            steps.append({"step": i + 1, "type": "final", "text": text})
            return {"ok": bool(text), "answer": text, "steps": steps,
                    "elapsed_s": round(time.time() - t0, 2),
                    "error": None if text else "empty final answer"}
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for call in calls:
            name = (call.get("function") or {}).get("name")
            raw_args = (call.get("function") or {}).get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
            record = {"step": i + 1, "type": "tool", "name": name, "args": args}
            try:
                if name == "calc":
                    record["result"] = evaluate_expression(str(args.get("expr", "")))
                elif name == "doc_list":
                    if doc is None:
                        raise ValueError("no document in this session")
                    record["result"] = [{"id": n["id"], "type": n["type"],
                                         "title": n.get("title", ""), "text": (n.get("text") or "")[:80]}
                                        for n in doc.current["nodes"]]
                elif name == "doc_set_text":
                    if doc is None:
                        raise ValueError("no document in this session")
                    out = doc.manual([{"op": "set_field", "node_id": args.get("node_id"),
                                       "field": "text", "value": str(args.get("text", ""))[:2000]}],
                                     actor="agent")
                    record["result"] = {"ok": True, "version": out["version"]}
                else:
                    raise ValueError("unknown tool: %s" % name)
                record["ok"] = True
            except Exception as exc:
                record["ok"] = False
                record["error"] = "%s: %s" % (type(exc).__name__, exc)
            steps.append(record)
            messages.append({"role": "tool", "tool_call_id": call.get("id") or "",
                             "content": json.dumps(record.get("result", record.get("error")),
                                                   ensure_ascii=False)})
    return {"ok": False, "error": "step budget exhausted without a final answer",
            "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
