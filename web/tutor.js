/* Visual Tutor renderer — pure functions, no DOM.
 *
 * A *scene* is data, not code: the model/agent emits JSON, this module turns it into
 * SVG cards. Four card types only (flowchart, timeline, curve, steps) — enough for an
 * explainer, small enough to keep honest. Rendering is deterministic so it can be unit
 * tested in node (tests/test_tutor_render.mjs).
 *
 * Editing is local: labels and step states can be changed in the page and exported as
 * JSON. There is no video generation, no agent loop, no plan execution here.
 */

const W = 760;
const PAD = 22;
const HEAD = 34;

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

function cardFrame(card, body, h) {
  return `<g class="card" data-card="${esc(card.id)}">
  <rect x="0" y="0" width="${W}" height="${h}" rx="10" class="cardbg"/>
  <text x="${PAD}" y="24" class="cardtitle">${esc(card.title || card.type)}</text>
  ${body}
</g>`;
}

/* ---------------- card renderers ---------------- */
function renderFlowchart(card) {
  const nodes = card.nodes || [];
  const edges = card.edges || [];
  const perRow = Math.max(1, Math.min(4, nodes.length));
  const boxW = (W - PAD * 2 - (perRow - 1) * 18) / perRow;
  const boxH = 52;
  const pos = new Map();
  nodes.forEach((n, i) => {
    const r = Math.floor(i / perRow), c = i % perRow;
    pos.set(n.id, { x: PAD + c * (boxW + 18), y: HEAD + 10 + r * (boxH + 34), w: boxW, h: boxH });
  });
  const rows = Math.ceil(nodes.length / perRow);
  const h = HEAD + 10 + rows * (boxH + 34) + 6;

  let body = '';
  for (const [a, b] of edges) {
    const p = pos.get(a), q = pos.get(b);
    if (!p || !q) continue;
    const x1 = p.x + p.w / 2, y1 = p.y + p.h, x2 = q.x + q.w / 2, y2 = q.y;
    const mid = (y1 + y2) / 2;
    body += `<path class="edge" d="M${x1},${y1} L${x1},${mid} L${x2},${mid} L${x2},${y2}"/>`;
    body += `<path class="arrow" d="M${x2 - 4},${y2 - 6} L${x2},${y2} L${x2 + 4},${y2 - 6}"/>`;
  }
  for (const n of nodes) {
    const p = pos.get(n.id);
    body += `<g class="node" data-node="${esc(n.id)}">
      <rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="8" class="nodebg"/>
      <text x="${p.x + p.w / 2}" y="${p.y + p.h / 2 + 5}" class="nodelabel">${esc(n.label)}</text>
    </g>`;
  }
  return { svg: cardFrame(card, body, h), h };
}

function renderTimeline(card) {
  const events = card.events || [];
  const h = HEAD + 20 + events.length * 30 + 10;
  let body = `<line x1="${PAD + 6}" y1="${HEAD + 10}" x2="${PAD + 6}" y2="${HEAD + 18 + events.length * 30}" class="axis"/>`;
  events.forEach((e, i) => {
    const y = HEAD + 26 + i * 30;
    body += `<circle cx="${PAD + 6}" cy="${y - 4}" r="4" class="dot"/>`;
    body += `<text x="${PAD + 20}" y="${y}" class="evt-time">${esc(e.t)}</text>`;
    body += `<text x="${PAD + 90}" y="${y}" class="evt-label">${esc(e.label)}</text>`;
  });
  return { svg: cardFrame(card, body, h), h };
}

function renderCurve(card) {
  const pts = card.points || [];
  const plotW = W - PAD * 2 - 46;
  const plotH = 150;
  const h = HEAD + plotH + 46;
  if (!pts.length) return { svg: cardFrame(card, '<text x="22" y="60" class="muted">no points</text>', 90), h: 90 };
  const xs = pts.map((p) => Number(p.x)), ys = pts.map((p) => Number(p.y));
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1;
  const y0 = Math.min(0, ...ys), y1 = Math.max(...ys) || 1;
  const sx = (x) => PAD + 36 + ((x - x0) / (x1 - x0 || 1)) * plotW;
  const sy = (y) => HEAD + 10 + plotH - ((y - y0) / (y1 - y0 || 1)) * plotH;
  const poly = pts.map((p) => `${sx(Number(p.x)).toFixed(1)},${sy(Number(p.y)).toFixed(1)}`).join(' ');
  let body = `<rect x="${PAD + 36}" y="${HEAD + 10}" width="${plotW}" height="${plotH}" class="plotbg"/>`;
  body += `<line x1="${PAD + 36}" y1="${HEAD + 10 + plotH}" x2="${PAD + 36 + plotW}" y2="${HEAD + 10 + plotH}" class="axis"/>`;
  body += `<polyline points="${poly}" class="curve"/>`;
  pts.forEach((p) => { body += `<circle cx="${sx(Number(p.x))}" cy="${sy(Number(p.y))}" r="3" class="pt"><title>${esc(p.x)}, ${esc(p.y)}</title></circle>`; });
  body += `<text x="${PAD + 30}" y="${HEAD + 16}" class="muted">${esc(card.y_unit || '')}</text>`;
  body += `<text x="${PAD + 36}" y="${HEAD + plotH + 28}" class="muted">x: ${esc(card.x_unit || '')}</text>`;
  return { svg: cardFrame(card, body, h), h };
}

function renderSteps(card) {
  const steps = card.steps || [];
  const h = HEAD + 12 + steps.length * 30;
  let body = '';
  steps.forEach((s, i) => {
    const y = HEAD + 26 + i * 30;
    const state = s.state || 'todo';
    body += `<g class="step" data-step="${esc(s.id || i)}" data-state="${esc(state)}">
      <circle cx="${PAD + 8}" cy="${y - 4}" r="7" class="stepdot ${esc(state)}"/>
      <text x="${PAD + 26}" y="${y}" class="steplabel">${esc(s.label)}</text>
    </g>`;
  });
  return { svg: cardFrame(card, body, h), h };
}

const RENDERERS = { flowchart: renderFlowchart, timeline: renderTimeline, curve: renderCurve, steps: renderSteps };

/* ---------------- public API ---------------- */
export function renderScene(scene) {
  const cards = scene.cards || [];
  const parts = [];
  let y = 0;
  for (const card of cards) {
    const fn = RENDERERS[card.type];
    if (!fn) {
      parts.push(`<g transform="translate(0,${y})"><rect width="${W}" height="60" rx="10" class="cardbg"/>
        <text x="22" y="36" class="muted">unsupported card type: ${esc(card.type)}</text></g>`);
      y += 74;
      continue;
    }
    const { svg, h } = fn(card);
    parts.push(`<g transform="translate(0,${y})">${svg}</g>`);
    y += h + 16;
  }
  return {
    svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${Math.max(y, 120)}" width="${W}" height="${Math.max(y, 120)}" class="tutor-svg">${parts.join('')}</svg>`,
    height: y,
    counts: cards.reduce((acc, c) => { acc[c.type] = (acc[c.type] || 0) + 1; return acc; }, {}),
  };
}

export const STYLES = `
.tutor-svg { font-family: -apple-system, "Noto Sans CJK SC", sans-serif; }
.cardbg { fill: #161b22; stroke: #21262d; }
.cardtitle { fill: #e6edf3; font-size: 14px; font-weight: 600; }
.nodebg { fill: #1f2937; stroke: #3b4a5a; }
.nodelabel { fill: #e6edf3; font-size: 12px; text-anchor: middle; }
.edge { stroke: #3b4a5a; fill: none; stroke-width: 1.5; }
.arrow { stroke: #3b4a5a; fill: none; stroke-width: 1.5; }
.axis { stroke: #30363d; }
.dot { fill: #58a6ff; }
.evt-time { fill: #8b949e; font-size: 11px; }
.evt-label { fill: #e6edf3; font-size: 12px; }
.plotbg { fill: #0d1117; stroke: #21262d; }
.curve { fill: none; stroke: #f0883e; stroke-width: 2; }
.pt { fill: #f0883e; }
.muted { fill: #8b949e; font-size: 11px; }
.stepdot.done { fill: #3fb950; } .stepdot.doing { fill: #f0883e; } .stepdot.todo { fill: #30363d; }
.steplabel { fill: #e6edf3; font-size: 12px; }
`;
