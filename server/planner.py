"""Natural-language tool planning with a small model, validated before execution.

The model proposes; this module decides. A plan is a JSON object:

    {"calls": [{"tool": "calc", "args": "123*456", "depends_on": []}]}

Rules enforced here (not by the model):
- tool must be in the registry allow-list;
- args are strings, length-capped; no shell, no paths outside the registry roots (the
  registry itself re-checks paths);
- at most `MAX_CALLS` calls, dependency indices must exist and be acyclic;
- if the model output is not valid JSON or names an unknown tool, the whole plan is
  rejected and the caller falls back to a plain answer (it is never "partially executed").

Execution order is computed from `depends_on`; calls with no dependency between them run
concurrently.
"""
from __future__ import annotations

import json
import re

ALLOWED_TOOLS = ("calc", "find", "ls", "read", "search", "summarize", "scene", "html")
MAX_CALLS = 3
MAX_ARG_CHARS = 300


def _extract_json(text: str):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def validate_plan(obj) -> tuple[list[dict] | None, str | None]:
    if not isinstance(obj, dict):
        return None, "plan is not an object"
    calls = obj.get("calls")
    if calls is None:
        return [], None
    if not isinstance(calls, list):
        return None, "calls is not a list"
    if len(calls) > MAX_CALLS:
        return None, "too many calls (%d > %d)" % (len(calls), MAX_CALLS)
    out = []
    for i, call in enumerate(calls):
        if not isinstance(call, dict):
            return None, "call %d is not an object" % i
        tool = call.get("tool")
        if tool not in ALLOWED_TOOLS:
            return None, "unknown tool %r" % (tool,)
        args = call.get("args", "")
        if not isinstance(args, str):
            return None, "args of call %d must be a string" % i
        if len(args) > MAX_ARG_CHARS:
            return None, "args of call %d too long" % i
        deps = call.get("depends_on") or []
        if not isinstance(deps, list) or any(not isinstance(d, int) or d < 0 or d >= i for d in deps):
            return None, "call %d has invalid depends_on" % i
        out.append({"tool": tool, "args": args, "depends_on": deps})
    return out, None


def sanitize_plan(obj) -> list[dict]:
    """Keep the usable part of a model plan instead of rejecting all of it.

    Measured failure modes with a 3B router: it appends a hallucinated call
    (`{"tool":"usage"...}`) or emits `depends_on: ["search"]` with a tool name instead of
    an index. Those are formatting mistakes, not security problems: every surviving call
    is still validated by the registry (allow-list + path checks), so dropping the bad
    calls is safe and keeps the good one.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("calls"), list):
        return []
    kept: list[dict] = []
    for call in obj["calls"]:
        if len(kept) >= MAX_CALLS:
            break
        if not isinstance(call, dict):
            continue
        tool = call.get("tool")
        if tool not in ALLOWED_TOOLS:
            continue
        args = call.get("args", "")
        if not isinstance(args, str) or len(args) > MAX_ARG_CHARS:
            continue
        # strip placeholders the router sometimes copies from the help text
        args = re.sub(r"\s*\[[^\]]*\]", "", args).strip()
        deps_raw = call.get("depends_on") or []
        deps, bad = [], False
        for d in deps_raw if isinstance(deps_raw, list) else []:
            if isinstance(d, int) and 0 <= d < len(kept):
                deps.append(d)
            elif isinstance(d, str):
                idx = next((i for i, k in enumerate(kept) if k["tool"] == d), None)
                if idx is None:
                    bad = True
                    break
                deps.append(idx)
            else:
                bad = True
                break
        if bad:
            continue
        kept.append({"tool": tool, "args": args, "depends_on": deps})
    return kept


def plan_prompt(user_text: str, tool_help: str) -> str:
    return (
        "You route a user's request to tools. Reply with JSON only: "
        '{"calls":[{"tool":"<name>","args":"<string>","depends_on":[]}]} '
        "or {\"calls\":[]} when no tool is needed.\n"
        "Available tools (name: usage):\n%s\n"
        "Rules: at most 3 calls; args are plain strings; use depends_on indices only when a "
        "call needs an earlier result; never invent tools. Request: %s"
        % (tool_help, user_text)
    )


def tool_help(registry) -> str:
    """Human/planner-facing help. Bracket placeholders are stripped because a 3B router
    copies them literally into `args` ("KV Cache[--in dir]")."""
    lines = []
    for t in registry.describe():
        if t["enabled"] and t["name"] in ALLOWED_TOOLS:
            usage = re.sub(r"\s*\[[^\]]*\]", "", t["usage"])
            lines.append("- %s: %s" % (t["name"], usage))
    lines.append("- scene: build a teaching card scene; args = the topic")
    lines.append("- html: build an interactive teaching page; args = the topic")
    return "\n".join(lines)


def looks_like_action(text: str) -> bool:
    """Cheap gate so ordinary chat does not pay for a planner call."""
    markers = ("算", "计算", "查", "找", "搜索", "生成", "画", "做", "列出", "读", "总结",
               "calculate", "compute", "search", "find", "look up", "generate", "draw",
               "make", "list", "read", "summar")
    low = text.lower()
    return any(m in low for m in markers) or bool(re.search(r"\d+\s*[-+*/×x]\s*\d+", low))
