/* Minimal Artifact Studio: edit document nodes by id, undo/redo/rollback, scoped AI patch. */
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
let docId = params.get('doc');
let doc = null;
let selected = null;
let dirty = new Map();      // node_id -> {field: value}

function status(t) { $('status').textContent = t; }

async function load() {
  if (!docId) { status('缺少 doc 参数：先用画布生成一张卡片，再点“编辑”。'); return; }
  const r = await fetch('/api/doc/' + docId);
  if (!r.ok) { status('文档不存在或不属于这个会话'); return; }
  doc = await r.json();
  render();
}

function render() {
  $('title').textContent = doc.current.title || '未命名';
  $('ver').textContent = `v${doc.version} · ${doc.history.length} 个快照`;
  $('undo').disabled = !doc.can_undo;
  $('redo').disabled = !doc.can_redo;
  const box = $('nodes');
  box.innerHTML = '';
  doc.current.nodes.forEach((n) => {
    const el = document.createElement('div');
    el.className = 'node' + (selected === n.id ? ' sel' : '');
    el.onclick = (e) => { if (e.target.tagName !== 'INPUT' && e.target.tagName !== 'TEXTAREA') { selected = n.id; render(); } };
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${n.id} · ${n.type}`;
    const title = document.createElement('input');
    title.value = n.title || '';
    title.placeholder = '标题';
    title.oninput = () => dirty.set(n.id + ':title', { node_id: n.id, op: 'set_field', field: 'title', value: title.value });
    const text = document.createElement('textarea');
    text.value = n.text || (n.items || []).join(' / ') || '';
    text.rows = 2;
    text.oninput = () => dirty.set(n.id + ':text', { node_id: n.id, op: 'set_field', field: 'text', value: text.value });
    el.append(meta, title, text);
    box.appendChild(el);
  });
}

$('save').onclick = async () => {
  if (!dirty.size) { status('没有改动'); return; }
  const r = await fetch(`/api/doc/${docId}/edit`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ops: [...dirty.values()] }),
  });
  const out = await r.json();
  if (!r.ok) { status('保存失败：' + (out.error || r.status)); return; }
  dirty.clear(); doc = { ...doc, ...out }; await load(); status('已保存为 v' + doc.version);
};

$('undo').onclick = async () => { const r = await fetch(`/api/doc/${docId}/undo`, { method: 'POST' }); if (r.ok) { doc = { ...doc, ...(await r.json()) }; await load(); status('已撤销'); } };
$('redo').onclick = async () => { const r = await fetch(`/api/doc/${docId}/redo`, { method: 'POST' }); if (r.ok) { doc = { ...doc, ...(await r.json()) }; await load(); status('已重做'); } };
$('rollback').onclick = async () => {
  const v = Number(prompt('回滚到哪个版本？（1..' + doc.version + '）'));
  if (!v) return;
  const r = await fetch(`/api/doc/${docId}/rollback`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ version: v }) });
  if (r.ok) { doc = { ...doc, ...(await r.json()) }; await load(); status('已回滚，新版本 v' + doc.version); }
};

$('ai').onclick = async () => {
  if (!selected) { status('先选中一张卡片'); return; }
  const instruction = prompt('让 AI 怎么改这张卡片？例如“内容精简成三个要点”');
  if (!instruction) return;
  const node = doc.current.nodes.find((n) => n.id === selected);
  const r = await fetch(`/api/doc/${docId}/patch`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_version: doc.version, scope: [selected], actor: 'model',
      ops: [{ op: 'set_field', node_id: selected, field: 'text', value: instruction }] }),
  });
  const out = await r.json();
  if (!r.ok) { status('AI 修改失败：' + (out.error || r.status)); return; }
  doc = { ...doc, ...out }; await load();
  status('AI 已改选中节点（v' + doc.version + '），其他节点未动');
};

load();
