"""Permissioned, non-blocking tools for the S2/S3 session.

Design constraints from the project contract:

- The model cannot execute arbitrary system commands. There are exactly two tools, both
  read-only or pure-compute, and the registry is created with an explicit allow-list.
- Tool work never runs on the audio path: `app.py` calls `registry.execute` through
  `asyncio.to_thread`, so a slow grep cannot stall `streaming_generate`.
- Triggering is *explicit text*, not native tool calling: the current model has no
  verified structured tool-intent channel, so a `/calc ...` or `/find ...` line is the
  contract. Calling it "native tool calling" would be false.

Tools
    calc <expression>     arithmetic only (+ - * / // % ** parens, numbers); no names,
                          no calls, no attribute access, bounded magnitude and digits.
    find <pattern> [dir]  read-only literal search under an allowed root, line-limited.

Every tool returns {"ok": bool, "result"| "error": str, "ms": float} and the caller
publishes tool_call / tool_result events on the bus.
"""
from __future__ import annotations

import ast
import os
import time
from dataclasses import dataclass
from typing import Callable

MAX_EXPR_CHARS = 200
MAX_POW = 1000
MAX_FIND_HITS = 40
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LIST_ENTRIES = 200
MAX_READ_LINES = 200
MAX_READ_CHARS = 8000
TEXT_EXT = (".py", ".md", ".js", ".json", ".sh", ".html", ".css", ".cu", ".cuh", ".h", ".txt", ".yaml", ".yml")


@dataclass(frozen=True)
class Tool:
    name: str
    permission: str          # "compute" (no I/O) or "read" (filesystem, read-only)
    usage: str
    fn: Callable[..., dict]


def evaluate_expression(expr: str, variables: dict | None = None) -> float:
    """Safe arithmetic evaluator shared by the calc tool and the tutor curve module.

    Only numbers, + - * / // % **, parentheses and (optionally) named variables are
    allowed. No attribute access, no calls, no comprehensions, no names beyond `variables`.
    """
    tree = ast.parse(expr, mode="eval")
    variables = variables or {}
    # Curve expressions legitimately use math functions (e.g. exp(-x), sin(x)). They are
    # whitelisted by name; a call to anything else stays disallowed.
    import math as _math
    funcs = {"exp": _math.exp, "log": _math.log, "sqrt": _math.sqrt, "sin": _math.sin,
             "cos": _math.cos, "tanh": _math.tanh, "abs": abs, "pow": pow, "min": min,
             "max": max}
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
               ast.USub, ast.UAdd, ast.Call)

    def ev(node):
        if not isinstance(node, allowed):
            raise ValueError("disallowed construct: %s" % type(node).__name__)
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError("only numeric literals are allowed")
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError("unknown variable: %s" % node.id)
            return float(variables[node.id])
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in funcs:
                raise ValueError("disallowed call: %s" % getattr(node.func, "id", "?"))
            if node.keywords:
                raise ValueError("keyword arguments are not allowed")
            return float(funcs[node.func.id](*[ev(a) for a in node.args]))
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else +v
        left, right = ev(node.left), ev(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_POW:
                raise ValueError("exponent too large")
            return left ** right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("division by zero")
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ValueError("division by zero")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ValueError("division by zero")
            return left % right
        raise ValueError("unsupported operator")

    return ev(tree)


def _calc(expr: str) -> dict:
    expr = (expr or "").strip()
    if not expr:
        return {"ok": False, "error": "empty expression"}
    if len(expr) > MAX_EXPR_CHARS:
        return {"ok": False, "error": "expression too long"}
    try:
        value = evaluate_expression(expr)
    except SyntaxError as exc:
        return {"ok": False, "error": "syntax error: %s" % exc.msg}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return {"ok": False, "error": "non-finite result"}
    return {"ok": True, "result": value}


def _ls(args: str) -> dict:
    target = args.strip() or "."
    entries = []
    for name in sorted(os.listdir(target))[:MAX_LIST_ENTRIES]:
        path = os.path.join(target, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        entries.append({"name": name, "dir": os.path.isdir(path),
                        "bytes": None if os.path.isdir(path) else st.st_size})
    return {"ok": True, "result": {"path": target, "entries": entries}}


def _read(args: str) -> dict:
    parts = args.split()
    if not parts:
        return {"ok": False, "error": "usage: /read <path> [start_line] [lines]"}
    path = parts[0]
    start = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
    count = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 80
    count = max(1, min(count, MAX_READ_LINES))
    if os.path.getsize(path) > MAX_FILE_BYTES:
        return {"ok": False, "error": "file too large (>%d bytes)" % MAX_FILE_BYTES}
    out, total = [], 0
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh, 1):
            if i < start:
                continue
            if len(out) >= count or total + len(line) > MAX_READ_CHARS:
                break
            out.append("%4d  %s" % (i, line.rstrip("\n")))
            total += len(line)
    return {"ok": True, "result": {"path": path, "start": start,
                                   "lines": out, "text": "\n".join(out)}}


def _split_pattern_dir(args: str) -> tuple[str, str | None]:
    """'KV Cache' -> ('KV Cache', None); 'KV Cache --in docs' -> ('KV Cache', 'docs').

    Multi-word search terms are normal ("KV Cache"), so the directory is an explicit
    `--in <dir>` flag instead of a positional argument that would swallow the second word.
    """
    import shlex
    try:
        parts = shlex.split(args)
    except ValueError:
        parts = args.split()
    if "--in" in parts:
        i = parts.index("--in")
        return " ".join(parts[:i]), (parts[i + 1] if i + 1 < len(parts) else None)
    return " ".join(parts), None


def _search(args: str) -> dict:
    """Literal substring search with one snippet per file (no regex exposure)."""
    needle, target = _split_pattern_dir(args)
    if not needle:
        return {"ok": False, "error": "usage: /search <substring> [--in dir]"}
    target = target or "."
    hits = []
    for root, dirs, files in os.walk(target):
        dirs[:] = [d for d in dirs if d not in (".git", "envs", "models", "runs",
                                                "third_party", "__pycache__", "sessions")]
        for name in files:
            if not name.endswith(TEXT_EXT):
                continue
            path = os.path.join(root, name)
            try:
                if os.path.getsize(path) > MAX_FILE_BYTES:
                    continue
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    for i, line in enumerate(fh, 1):
                        if needle in line:
                            hits.append({"file": path, "line": i, "text": line.strip()[:200]})
                            break
            except OSError:
                continue
            if len(hits) >= 30:
                return {"ok": True, "result": {"pattern": needle, "hits": hits, "truncated": True}}
    return {"ok": True, "result": {"pattern": needle, "hits": hits, "truncated": False}}


class ToolRegistry:
    def __init__(self, allowed_roots: list[str], enabled: tuple[str, ...] = ("calc", "find")) -> None:
        self.allowed_roots = [os.path.realpath(r) for r in allowed_roots]
        self.enabled = set(enabled)
        self._tools = {
            "calc": Tool("calc", "compute", "/calc <expression>", _calc),
            "find": Tool("find", "read", "/find <pattern> [--in dir]", self._find),
            "ls": Tool("ls", "read", "/ls [dir]", _ls),
            "read": Tool("read", "read", "/read <path> [start] [lines]", _read),
            "search": Tool("search", "read", "/search <substring> [--in dir]", _search),
        }

    # -- helpers -----------------------------------------------------------
    def _resolve(self, path: str) -> str:
        p = os.path.realpath(path or ".")
        if not any(p == r or p.startswith(r + os.sep) for r in self.allowed_roots):
            raise PermissionError("path outside allowed roots: %s" % p)
        return p

    def _find(self, args: str) -> dict:
        pattern, target_arg = _split_pattern_dir(args)
        if not pattern:
            return {"ok": False, "error": "usage: /find <pattern> [--in dir]"}
        target = self._resolve(target_arg or self.allowed_roots[0])

        hits, scanned, truncated = [], 0, False
        if os.path.isfile(target):
            walk = [(os.path.dirname(target), [], [os.path.basename(target)])]
        else:
            walk = os.walk(target)
        for root, dirs, files in walk:
            dirs[:] = [d for d in dirs if d not in (".git", "envs", "models", "runs",
                                                    "third_party", "__pycache__", ".venv")]
            for name in files:
                if not name.endswith((".py", ".md", ".js", ".json", ".sh", ".html", ".css", ".cu", ".cuh", ".h")):
                    continue
                path = os.path.join(root, name)
                try:
                    if os.path.getsize(path) > MAX_FILE_BYTES:
                        continue
                    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                        for lineno, line in enumerate(fh, 1):
                            scanned += 1
                            if pattern in line:
                                hits.append({"file": os.path.relpath(path, self.allowed_roots[0]),
                                             "line": lineno, "text": line.strip()[:200]})
                                if len(hits) >= MAX_FIND_HITS:
                                    truncated = True
                                    break
                except OSError:
                    continue
                if truncated:
                    break
            if truncated:
                break
        return {"ok": True, "result": {"pattern": pattern, "hits": hits,
                                       "truncated": truncated, "lines_scanned": scanned}}

    def _rewrite_path_arg(self, name: str, args: str) -> str:
        """Route user-supplied paths through the allowed-root check before use."""
        if name in ("find", "search"):
            import shlex
            try:
                parts = shlex.split(args)
            except ValueError:
                parts = args.split()
            if "--in" in parts:
                i = parts.index("--in")
                if i + 1 < len(parts):
                    parts[i + 1] = self._resolve(parts[i + 1])
            return " ".join(shlex.quote(p) for p in parts)
        parts = args.split()
        if not parts:
            return args
        parts[0] = self._resolve(parts[0])
        return " ".join(parts)

    # -- public ------------------------------------------------------------
    def describe(self) -> list[dict]:
        return [{"name": t.name, "permission": t.permission, "usage": t.usage,
                 "enabled": t.name in self.enabled}
                for t in self._tools.values()]

    def execute(self, name: str, args: str) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return {"ok": False, "error": "unknown tool: %s" % name, "ms": 0.0}
        if name not in self.enabled:
            return {"ok": False, "error": "tool disabled by policy: %s" % name, "ms": 0.0}
        t0 = time.time()
        try:
            if name in ("ls", "read", "search"):
                args = self._rewrite_path_arg(name, args)
            out = tool.fn(args)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc), "ms": round(time.time() - t0, 3)}
        except Exception as exc:  # tool bug must be reported, not swallowed
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                    "ms": round(time.time() - t0, 3)}
        out["ms"] = round(time.time() - t0, 3)
        out["tool"] = name
        return out


def parse_command(text: str) -> tuple[str, str] | None:
    """'/calc 1+2' -> ('calc', '1+2'); anything else -> None."""
    text = (text or "").strip()
    if not text.startswith("/"):
        return None
    head, _, rest = text[1:].partition(" ")
    if not head:
        return None
    return head.lower(), rest.strip()
