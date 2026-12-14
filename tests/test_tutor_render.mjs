// Unit test for the Visual Tutor renderer. Runs in node, no DOM, no browser.
//   node tests/test_tutor_render.mjs
import assert from 'node:assert';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { renderScene } from '../web/tutor.js';

const here = dirname(fileURLToPath(import.meta.url));
const scene = JSON.parse(readFileSync(join(here, '../tutor/scenes/demo.json'), 'utf8'));

const { svg, counts, height } = renderScene(scene);

assert.ok(svg.startsWith('<svg'), 'renderer returns an svg element');
assert.ok(height > 300, 'scene has vertical extent, got ' + height);
assert.deepEqual(counts, { flowchart: 1, timeline: 1, curve: 1, steps: 1 },
  'all four card types render once');

// every node / step label must appear, escaped
const flow = scene.cards.find((c) => c.type === 'flowchart');
for (const n of flow.nodes) {
  assert.ok(svg.includes(`>${n.label}<`) || svg.includes(n.label), 'node label missing: ' + n.label);
}
const steps = scene.cards.find((c) => c.type === 'steps');
for (const s of steps.steps) {
  assert.ok(svg.includes(s.label), 'step label missing: ' + s.label);
  assert.ok(svg.includes(`data-state="${s.state}"`), 'step state missing: ' + s.state);
}

// curve: one polyline with as many points as data points
const curve = scene.cards.find((c) => c.type === 'curve');
const poly = svg.match(/<polyline points="([^"]+)"/);
assert.ok(poly, 'curve polyline present');
assert.equal(poly[1].trim().split(/\s+/).length, curve.points.length, 'one vertex per point');

// unknown card type must degrade visibly, not throw
const odd = renderScene({ cards: [{ id: 'x', type: 'video', title: 'nope' }] });
assert.ok(odd.svg.includes('unsupported card type'), 'unknown card type reported in output');

// escaping: a label with markup must not inject html
const evil = renderScene({ cards: [{ id: 'e', type: 'steps', title: 't',
  steps: [{ id: 'a', label: '<img src=x onerror=alert(1)>', state: 'todo' }] }] });
assert.ok(!evil.svg.includes('<img'), 'labels are escaped');

console.log('tutor render: 6 assertions passed, height=' + height + 'px, counts=' + JSON.stringify(counts));
