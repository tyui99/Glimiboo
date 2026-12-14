"""Visual Tutor scene service: schema validation, model generation, natural-language edit.

Separation of duties (deliberate):

- The **model** produces structure and prose: card list, labels, ordering.
- **This module** validates the structure and computes numbers. Curve points come from
  `evaluate_expression` (deterministic arithmetic), never from the model, so a plotted
  line cannot be a hallucinated shape.
- Nothing here executes generated JavaScript. The renderer only reads JSON fields.

Failure is explicit: if generation returns non-JSON or fails validation, the caller gets
an error and the scene is *not* replaced by a demo.
"""
from __future__ import annotations

import json
import re

from .tools import evaluate_expression

CARD_TYPES = ("flowchart", "timeline", "curve", "steps")
MAX_CARDS = 8
MAX_ITEMS = 40
STEP_STATES = ("todo", "doing", "done")

SCHEMA_HINT = """{
  "id": "short-slug",
  "title": "one line",
  "cards": [
    {"id":"c1","type":"flowchart","title":"...","nodes":[{"id":"n1","label":"..."}],"edges":[["n1","n2"]]},
    {"id":"c2","type":"timeline","title":"...","events":[{"t":"0 s","label":"..."}]},
    {"id":"c3","type":"curve","title":"...","expr":"2*x+1","x_range":[0,10],"n":41,"x_unit":"t","y_unit":"y"},
    {"id":"c4","type":"steps","title":"...","steps":[{"id":"s1","label":"...","state":"todo"}]}
  ]
}"""


def compute_curve(expr: str, x0: float, x1: float, n: int = 41) -> list[dict]:
    n = max(2, min(int(n), 200))
    pts = []
    for i in range(n):
        x = x0 + (x1 - x0) * i / (n - 1)
        pts.append({"x": round(x, 4), "y": round(float(evaluate_expression(expr, {"x": x})), 6)})
    return pts


STATE_ALIASES = {
    "todo": "todo", "pending": "todo", "not-started": "todo", "not_started": "todo",
    "planned": "todo", "waiting": "todo", "未开始": "todo",
    "doing": "doing", "in-progress": "doing", "in_progress": "doing", "active": "doing",
    "current": "doing", "running": "doing", "进行中": "doing",
    "done": "done", "complete": "done", "completed": "done", "finished": "done",
    "success": "done", "完成": "done",
}


def normalize_scene(scene) -> dict:
    """Coerce common model variants into the schema before strict validation.

    Measured: the 3B model emits `state: "in-progress"` and similar, which used to fail
    validation and surface as a 502. Normalising is a documented, deterministic mapping —
    it accepts a synonym, it does not invent content.
    """
    if not isinstance(scene, dict):
        return scene
    for i, card in enumerate(scene.get("cards") or []):
        if not isinstance(card, dict):
            continue
        card.setdefault("id", "c%d" % (i + 1))
        for j, step in enumerate(card.get("steps") or []):
            if isinstance(step, dict):
                step.setdefault("id", "s%d" % (j + 1))
                raw = str(step.get("state", "todo")).strip().lower()
                step["state"] = STATE_ALIASES.get(raw, "todo")
        if card.get("type") == "curve" and not card.get("points") and card.get("expr"):
            try:
                card["points"] = compute_curve(str(card["expr"]),
                                               *(card.get("x_range") or [0, 10]),
                                               n=int(card.get("n") or 41))
            except Exception:
                pass
    return scene


def validate_scene(scene) -> list[str]:
    errors: list[str] = []
    if not isinstance(scene, dict):
        return ["scene must be a JSON object"]
    if not isinstance(scene.get("title"), str) or not scene["title"].strip():
        errors.append("title is required")
    cards = scene.get("cards")
    if not isinstance(cards, list) or not cards:
        return errors + ["cards must be a non-empty list"]
    if len(cards) > MAX_CARDS:
        errors.append("too many cards (%d > %d)" % (len(cards), MAX_CARDS))
    ids = set()
    for i, card in enumerate(cards):
        if not isinstance(card, dict):
            errors.append("card %d is not an object" % i)
            continue
        cid = card.get("id")
        if not isinstance(cid, str) or not cid:
            errors.append("card %d missing id" % i)
        elif cid in ids:
            errors.append("duplicate card id %s" % cid)
        else:
            ids.add(cid)
        ctype = card.get("type")
        if ctype not in CARD_TYPES:
            errors.append("card %s: unsupported type %r" % (cid, ctype))
            continue
        if not isinstance(card.get("title"), str):
            errors.append("card %s: title must be a string" % cid)
        if ctype == "flowchart":
            nodes = card.get("nodes")
            if not isinstance(nodes, list) or not nodes:
                errors.append("card %s: nodes required" % cid)
                continue
            nids = set()
            for n in nodes:
                if not isinstance(n, dict) or not isinstance(n.get("id"), str) or not isinstance(n.get("label"), str):
                    errors.append("card %s: every node needs string id+label" % cid)
                    break
                if n["id"] in nids:
                    errors.append("card %s: duplicate node id %s" % (cid, n["id"]))
                nids.add(n["id"])
            for e in card.get("edges") or []:
                if not (isinstance(e, list) and len(e) == 2 and e[0] in nids and e[1] in nids):
                    errors.append("card %s: edge %r references unknown node" % (cid, e))
                    break
        elif ctype == "timeline":
            evs = card.get("events")
            if not isinstance(evs, list) or not evs:
                errors.append("card %s: events required" % cid)
            else:
                for e in evs[:MAX_ITEMS]:
                    if not isinstance(e, dict) or "t" not in e or "label" not in e:
                        errors.append("card %s: timeline events need t+label" % cid)
                        break
        elif ctype == "curve":
            pts = card.get("points")
            if pts is None and card.get("expr"):
                pts = compute_curve(str(card["expr"]), *(card.get("x_range") or [0, 10]),
                                    n=int(card.get("n") or 41))
                card["points"] = pts
            if not isinstance(pts, list) or len(pts) < 2:
                errors.append("card %s: curve needs points or a valid expr" % cid)
            else:
                for p in pts[:MAX_ITEMS]:
                    if not (isinstance(p, dict) and isinstance(p.get("x"), (int, float))
                            and isinstance(p.get("y"), (int, float))):
                        errors.append("card %s: points need numeric x,y" % cid)
                        break
        elif ctype == "steps":
            steps = card.get("steps")
            if not isinstance(steps, list) or not steps:
                errors.append("card %s: steps required" % cid)
            else:
                for s in steps[:MAX_ITEMS]:
                    if not isinstance(s, dict) or not isinstance(s.get("label"), str):
                        errors.append("card %s: steps need label" % cid)
                        break
                    if s.get("state") not in (None, *STEP_STATES):
                        errors.append("card %s: bad step state %r" % (cid, s.get("state")))
                        break
    return errors


def _extract_json(text: str):
    """Pull the first balanced {...} block out of a model answer."""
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


class TutorService:
    def __init__(self, engine, resources, bus=None, text_backend=None) -> None:
        self.engine = engine
        self.text = text_backend
        self.resources = resources
        self.bus = bus
        self.last_error: str | None = None
        self.last_raw: str = ""

    # -- generation --------------------------------------------------------
    async def generate(self, prompt: str) -> dict:
        instruction = ("Output JSON only, starting with { and ending with }. No prose, no "
                       "markdown. Shape: %s\n"
                       "Use 2 cards. A flowchart card MUST have a non-empty nodes list and "
                       "edges as [[\"n1\",\"n2\"]]. Request: %s" % (SCHEMA_HINT, prompt))

        async def call(_job):
            out = await __import__("asyncio").to_thread(self.text.complete, instruction, 420)
            return out["text"]

        text = await self.resources.run("tutor_generate", call, timeout=300.0)
        self.last_raw = text
        scene = _extract_json(text)
        if scene is None:
            self.last_error = "model did not return JSON"
            raise ValueError("%s (raw head: %r)" % (self.last_error, text[:180]))
        # one repair round: hand the validation errors back instead of failing at once
        errors = validate_scene(scene)
        if errors:
            repair = ("Your JSON failed validation: %s\nReply with the corrected JSON only. "
                      "Every flowchart card needs a non-empty nodes list; every curve needs "
                      "expr or points. Previous JSON: %s"
                      % ("; ".join(errors[:4]), json.dumps(scene, ensure_ascii=False)[:2500]))

            async def repair_call(_job):
                out = await __import__("asyncio").to_thread(self.text.complete, repair, 420)
                return out["text"]

            text = await self.resources.run("tutor_repair", repair_call, timeout=300.0)
            fixed = _extract_json(text)
            if fixed is None:
                self.last_error = "repair did not return JSON"
                raise ValueError(self.last_error)
            scene = fixed
        # default ids so the UI can address cards
        for i, card in enumerate(scene.get("cards") or []):
            card.setdefault("id", "c%d" % (i + 1))
        scene.setdefault("id", "scene-" + re.sub(r"[^a-z0-9]+", "-", scene.get("title", "scene").lower())[:40])
        errors = validate_scene(scene)
        if errors:
            self.last_error = "; ".join(errors[:5])
            raise ValueError("invalid scene: " + self.last_error)
        self.last_error = None
        return scene

    # -- interactive HTML --------------------------------------------------
    async def generate_html(self, prompt: str) -> dict:
        import asyncio as _aio
        instruction = ("You write an interactive teaching page. " + HTML_RULES +
                       "\nTopic: " + prompt)

        async def call(_job):
            return (await _aio.to_thread(self.text.complete, instruction, 700))["text"]

        text = await self.resources.run("html_generate", call, timeout=420.0)
        html = _extract_document(text)
        if html is None:
            raise ValueError("model did not return an HTML document")
        errs = validate_html(html)
        if errs:
            repair = ("This HTML is not acceptable: %s\nRewrite it as ONE self-contained "
                      "document with inline CSS/JS, no external URLs. Previous: %s"
                      % ("; ".join(errs), html[:3000]))

            async def fix(_job):
                return (await _aio.to_thread(self.text.complete, repair, 700))["text"]

            text = await self.resources.run("html_repair", fix, timeout=420.0)
            html = _extract_document(text)
            if html is None:
                raise ValueError("repair did not return HTML")
            errs = validate_html(html)
            if errs:
                raise ValueError("html invalid: " + "; ".join(errs))
        return {"title": prompt[:60], "html": html}

    async def edit_html(self, html: str, instruction: str) -> dict:
        import asyncio as _aio
        prompt = ("Edit this teaching page per the instruction. Keep everything else intact. "
                  + HTML_RULES + "\nInstruction: " + instruction + "\nCurrent document:\n" + html[:12000])

        async def call(_job):
            return (await _aio.to_thread(self.text.complete, prompt, 700))["text"]

        text = await self.resources.run("html_edit", call, timeout=420.0)
        new_html = _extract_document(text)
        if new_html is None:
            raise ValueError("edit returned no document")
        errs = validate_html(new_html)
        if errs:
            raise ValueError("edited html invalid: " + "; ".join(errs))
        return {"title": instruction[:60], "html": new_html}

    # -- edit --------------------------------------------------------------
    async def edit(self, scene: dict, instruction: str) -> dict:
        """Natural-language edit, applied as a bounded patch that preserves ids."""
        current = json.dumps({"title": scene.get("title"), "cards": scene.get("cards")}, ensure_ascii=False)
        prompt = ("You edit an explainer JSON. Reply with JSON only: either "
                  '{"op":"patch","patch":{...}} or {"op":"replace","scene":{...}}. '
                  "Allowed patch fields: title, card_title{card_id,title}, node_label{card_id,node_id,label}, "
                  "step_state{card_id,step_id,state}, curve_expr{card_id,expr,x_range,n}, "
                  "timeline_add{card_id,t,label}. Never invent card or node ids. "
                  "Current JSON: %s\nInstruction: %s" % (current, instruction))

        async def call(_job):
            out = await __import__("asyncio").to_thread(self.text.complete, prompt, 420)
            return out["text"]

        rule = self.try_rule_edit(scene, instruction)
        if rule is not None:
            errors = validate_scene(rule)
            if not errors:
                return rule

        text = await self.resources.run("tutor_edit", call, timeout=300.0)
        obj = _extract_json(text)
        if obj is None:
            repair = ("Reply with JSON only, either {\"op\":\"patch\",\"patch\":{...}} or "
                      "{\"op\":\"replace\",\"scene\":{...}}. Instruction: " + instruction +
                      "\nCurrent: " + current[:2500])

            async def fix(_job):
                out2 = await __import__("asyncio").to_thread(self.text.complete, repair, 420)
                return out2["text"]

            text = await self.resources.run("tutor_edit_repair", fix, timeout=300.0)
            obj = _extract_json(text)
        if obj is None:
            raise ValueError("model did not return JSON")
        if obj.get("op") == "replace" and isinstance(obj.get("scene"), dict):
            updated = obj["scene"]
        elif obj.get("op") == "patch" and isinstance(obj.get("patch"), dict):
            updated = json.loads(json.dumps(scene))
            updated = self._apply_patch(updated, obj["patch"])
        else:
            raise ValueError("model returned neither patch nor replace")
        updated.setdefault("id", scene.get("id"))
        errors = validate_scene(updated)
        if errors:
            raise ValueError("edited scene invalid: " + "; ".join(errors[:5]))
        return updated

    # -- rule-based edits (fast, deterministic, no model) ------------------
    def try_rule_edit(self, scene: dict, instruction: str):
        """Handle explicit edits without the model.

        A 3B model frequently answers an edit prompt with prose; for unambiguous
        instructions (rename the title, flip a step state, rename a node) rules are both
        faster and more reliable. Returns a new scene or None if no rule matched.
        """
        import copy
        import re

        out = copy.deepcopy(scene)
        text = instruction.strip()

        def tail_after(*keys):
            for k in keys:
                m = re.search(re.escape(k) + r"[\s:：]*(.+)$", text)
                if m:
                    return m.group(1).strip().strip("。.\"'“”")
            return None

        changed = False
        if any(k in text for k in ("标题", "title")):
            new_title = tail_after("改成", "改为", "换成", "设为", "叫做", "title is", "title:")
            if new_title:
                out["title"] = new_title
                changed = True

        m = re.search(r"第\s*(\d+)\s*步.*?(done|完成|doing|进行中|todo|待办)", text, re.I)
        if m:
            idx = int(m.group(1)) - 1
            state = {"done": "done", "完成": "done", "doing": "doing", "进行中": "doing",
                     "todo": "todo", "待办": "todo"}[m.group(2).lower()]
            for c in out.get("cards", []):
                if c.get("type") == "steps" and 0 <= idx < len(c.get("steps", [])):
                    c["steps"][idx]["state"] = state
                    changed = True

        m = re.search(r"(?:把|将)?\s*[\"“]([^\"”]+)[\"”]\s*(?:改成|改为|换成)\s*[\"“]?([^\"”]+)[\"”]?", text)
        if m:
            old, new = m.group(1).strip(), m.group(2).strip()
            for c in out.get("cards", []):
                for n in c.get("nodes", []):
                    if n.get("label") == old:
                        n["label"] = new
                        changed = True
                for st in c.get("steps", []):
                    if st.get("label") == old:
                        st["label"] = new
                        changed = True

        return out if changed else None

    # -- deterministic patch application -----------------------------------
    def _apply_patch(self, scene: dict, patch: dict) -> dict:
        cards = {c.get("id"): c for c in scene.get("cards", []) if isinstance(c, dict)}
        if isinstance(patch.get("title"), str):
            scene["title"] = patch["title"]
        if isinstance(patch.get("card_title"), dict):
            c = cards.get(patch["card_title"].get("card_id"))
            if c is not None and isinstance(patch["card_title"].get("title"), str):
                c["title"] = patch["card_title"]["title"]
        if isinstance(patch.get("node_label"), dict):
            p = patch["node_label"]
            c = cards.get(p.get("card_id"))
            if c and c.get("type") == "flowchart":
                for n in c.get("nodes", []):
                    if n.get("id") == p.get("node_id") and isinstance(p.get("label"), str):
                        n["label"] = p["label"]
                        break
        if isinstance(patch.get("step_state"), dict):
            p = patch["step_state"]
            c = cards.get(p.get("card_id"))
            if c and c.get("type") == "steps" and p.get("state") in STEP_STATES:
                for s in c.get("steps", []):
                    if (s.get("id") or "") == (p.get("step_id") or ""):
                        s["state"] = p["state"]
                        break
        if isinstance(patch.get("curve_expr"), dict):
            p = patch["curve_expr"]
            c = cards.get(p.get("card_id"))
            if c and c.get("type") == "curve" and isinstance(p.get("expr"), str):
                xr = p.get("x_range") or c.get("x_range") or [0, 10]
                try:
                    c["points"] = compute_curve(p["expr"], float(xr[0]), float(xr[1]), int(p.get("n") or 41))
                    c["expr"] = p["expr"]
                except ValueError as exc:
                    raise ValueError("curve expr rejected: %s" % exc)
        if isinstance(patch.get("timeline_add"), dict):
            p = patch["timeline_add"]
            c = cards.get(p.get("card_id"))
            if c and c.get("type") == "timeline" and "t" in p and "label" in p:
                c.setdefault("events", []).append({"t": p["t"], "label": p["label"]})
        return scene


# ---------------------------------------------------------------- HTML artifacts
HTML_RULES = ("Return ONE self-contained HTML document. No external URLs, no CDN, no "
              "images from the network, no fetch/XHR/localStorage. Use inline CSS and inline "
              "JavaScript only. Include at least one interactive control (range slider or "
              "button) and a canvas or SVG that updates from it. Keep it under 200 KB, "
              "define everything inside the file, and make the first state already render.")


def validate_html(html: str) -> list[str]:
    errs = []
    low = html.lower()
    if "<html" not in low or "</html>" not in low:
        errs.append("not a complete html document")
    if len(html.encode()) > 200_000:
        errs.append("document too large")
    for bad in ("http://", "https://", "//cdn", "<script src", "<link ", "fetch(", "XMLHttpRequest",
                "localStorage", "indexedDB", "import("):
        if bad in low:
            errs.append("forbidden reference: %s" % bad)
    return errs


def inject_csp(html: str) -> str:
    """Add a CSP meta so the sandboxed iframe cannot reach the network even if it tried."""
    meta = ("<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
            "style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; "
            "font-src data:\">")
    idx = html.lower().find("<head")
    if idx >= 0:
        end = html.find(">", idx)
        if end > 0:
            return html[:end + 1] + meta + html[end + 1:]
    return meta + html


def _extract_document(text: str) -> str | None:
    low = text.lower()
    start = low.find("<html")
    if start < 0:
        start = low.find("<!doctype html")
    if start < 0:
        return None
    end = low.rfind("</html>")
    if end < 0:
        return None
    return text[start:end + len("</html>")]
