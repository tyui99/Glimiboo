/* S4 workbench client.
 *
 * One connection carries: microphone chunks, visual frames, typed text, tool command
 * results, tutor scenes. The server owns the model; this file owns device capture,
 * playback, the jitter buffer and the panels.
 *
 * Deliberate limits: no generated JS is executed (tutor scenes are data → SVG), and the
 * tool panel only shows what the server actually returned.
 */
import { renderScene, STYLES } from '/static/tutor.js';
import { PlaybackPlanner } from '/static/audio_planner.js';

const $ = (id) => document.getElementById(id);
const els = {
  start: $('start'), stop: $('stop'), cam: $('cam'), screen: $('screen'),
  mic: $('mic'), barge: $('barge'), status: $('status'), log: $('log'),
  queue: $('queue'), fresh: $('fresh'), perm: $('perm'),
  chatForm: $('chatForm'), chatInput: $('chatInput'), useFrame: $('useFrame'),
  voiceReply: $('voiceReply'), latency: $('latency'),
  toolForm: $('toolForm'), toolName: $('toolName'), toolArgs: $('toolArgs'),
  toolTasks: $('toolTasks'), toolOut: $('toolOut'),
  tutorForm: $('tutorForm'), tutorPrompt: $('tutorPrompt'),
  tutorEditForm: $('tutorEditForm'), tutorEdit: $('tutorEdit'),
  tutor: $('tutor'), tutorMsg: $('tutorMsg'),
  tutorExport: $('tutorExport'), tutorJson: $('tutorJson'), tutorPush: $('tutorPush'),
  sessName: $('sessName'), sessNew: $('sessNew'), sessList: $('sessList'), sessOut: $('sessOut'),
  artForm: $('artForm'), artKind: $('artKind'), artPrompt: $('artPrompt'),
  artEdit: $('artEdit'), artEditBtn: $('artEditBtn'), artVersions: $('artVersions'),
  artRollback: $('artRollback'), artMsg: $('artMsg'), artFrameWrap: $('artFrameWrap'),
  artFrame: $('artFrame'), artScene: $('artScene'),
  artExportHtml: $('artExportHtml'), artExportJson: $('artExportJson'),
  cfgFps: $('cfgFps'), cfgQ: $('cfgQ'), cfgTh: $('cfgTh'), cfgSide: $('cfgSide'), cfgApply: $('cfgApply'),
};

const style = document.createElement('style');
style.textContent = STYLES;
document.head.appendChild(style);

let ws = null, micCtx = null, playCtx = null, worklet = null;
let micStream = null, camStream = null, screenStream = null;
let frameTimer = null, canvas = null, ctx2d = null;
let playQueue = [], nextPlayTime = 0;
const planner = new PlaybackPlanner({ continuity: true });
let speaking = false, started = false, mode = 'camera';
let reconnectAttempt = 0, reconnectTimer = null;
let scene = null, sceneSource = null;
let artifact = null;
let cfg = { fps: 1, jpeg_quality: 0.65, change_threshold: 0.02, max_frame_side: 960 };
let lastFrameTs = 0, framesSent = 0, pollTimer = null;
const activeTasks = new Map();

/* ---------------- ui helpers ---------------- */
function setStatus(text, cls) { els.status.textContent = text; els.status.className = 'status ' + cls; }
function line(who, text, cls) {
  const d = document.createElement('div');
  d.className = 'line ' + (cls || '');
  d.innerHTML = '<span class="who"></span><span class="txt"></span>';
  d.querySelector('.who').textContent = who;
  d.querySelector('.txt').textContent = text;
  els.log.appendChild(d);
  els.log.scrollTop = els.log.scrollHeight;
}
function hint(msg) { els.tutorMsg.textContent = msg || ''; }
function threshold() { return 0.02 + (Number(els.mic.value) / 100) * 0.5; }

/* ---------------- playback ---------------- */
function playPcm(buf) {
  if (!playCtx) return;
  const pcm = new Int16Array(buf);
  if (!pcm.length) return;
  const ab = playCtx.createBuffer(1, pcm.length, 24000);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = playCtx.createBufferSource();
  src.buffer = ab; src.connect(playCtx.destination);
  const now = playCtx.currentTime;
  const plan = planner.push(ab.duration, now);
  src.start(plan.startAt);
  nextPlayTime = plan.startAt + ab.duration;
  playQueue.push(src);
  const st = planner.summary;
  els.queue.textContent = `播放 ${playQueue.length} · 缺口 ${st.underruns} · 累计 ${st.totalGap.toFixed(1)}s`;
  if (plan.gapS > 0.2) {
    els.queue.classList.add('warn');
    setTimeout(() => els.queue.classList.remove('warn'), 900);
  }
  src.onended = () => { playQueue = playQueue.filter((x) => x !== src); els.queue.textContent = '播放 ' + playQueue.length; };
}
function flushPlayback() {
  playQueue.forEach((s) => { try { s.stop(); } catch (e) {} });
  playQueue = []; nextPlayTime = 0;
  if (playCtx) planner.flush(playCtx.currentTime);
  els.queue.textContent = '播放 0';
}

/* ---------------- websocket ---------------- */
function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    reconnectAttempt = 0;
    document.querySelectorAll('.mode').forEach((b) => { b.disabled = false; });
    ws.send(JSON.stringify({ type: 'mode', mode }));
    ws.send(JSON.stringify({ type: 'config', ...cfg }));
    line('sys', '已连接', 'sys');
  };
  ws.onclose = () => {
    document.querySelectorAll('.mode').forEach((b) => { b.disabled = true; });
    if (!started) return;
    reconnectAttempt += 1;
    const delay = Math.min(8000, 500 * 2 ** (reconnectAttempt - 1));
    line('sys', `连接断开，${delay} ms 后重连（第 ${reconnectAttempt} 次）`, 'sys');
    reconnectTimer = setTimeout(connect, delay);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') return onJson(JSON.parse(ev.data));
    const bytes = new Uint8Array(ev.data);
    if (bytes[0] === 0x03) playPcm(ev.data.slice(1));
  };
}

function onJson(msg) {
  switch (msg.type) {
    case 'ready':
      setStatus('listening', 'listening');
      line('sys', `模型就绪 · ${msg.loaded_s}s · ${msg.vram_gib} GiB · 会话 ${msg.session?.id || ''}`, 'sys');
      if (msg.config) Object.assign(cfg, msg.config);
      break;
    case 'turn':
      els.latency.textContent =
        `${msg.kind || 'audio'} · prefill ${Math.round((msg.prefill_s || 0) * 1000)} ms · gen ${Math.round((msg.generate_s || 0) * 1000)} ms`
        + ` · llm ${Math.round((msg.cost_llm || 0) * 1000)} · tts ${Math.round(((msg.cost_tts || 0) + (msg.cost_token2wav || 0)) * 1000)}`
        + (msg.latency_s ? ` · 端到端 ${Math.round(msg.latency_s * 1000)} ms` : '')
        + (msg.vision_freshness_s != null ? ` · 画面 ${msg.vision_freshness_s}s 前` : '');
      speaking = !msg.listen;
      setStatus(speaking ? 'speaking' : 'listening', speaking ? 'speaking' : 'listening');
      if (msg.text) line(msg.kind === 'text' || msg.kind === 'vision_qa' ? 'AI' : 'AI', msg.text, 'ai');
      break;
    case 'mode_state': line('sys', '输入模式：' + msg.mode, 'sys'); break;
    case 'state': if (msg.reason === 'barge_in') line('sys', '打断：已停止播报', 'sys'); break;
    case 'config_state': Object.assign(cfg, msg); break;
    case 'tool_task': trackTask(msg); break;
    case 'tool_result': if (msg.id) renderTaskResult(msg); break;
    case 'tutor_scene': showScene(msg.scene, msg.source, msg.latency_s); break;
    case 'artifact': showArtifact(msg.artifact, msg.latency_s); break;
    case 'artifact_list': break;
    case 'artifact_error':
      els.artMsg.textContent = '生成失败：' + msg.msg + (msg.raw_head ? ' · 原始输出：' + msg.raw_head.slice(0, 120) : '');
      line('sys', '画布失败：' + msg.msg, 'sys');
      break;
    case 'tutor_error': hint('生成失败：' + msg.msg); line('sys', 'Tutor 失败：' + msg.msg, 'sys'); break;
    case 'session_state': onSessionState(msg); break;
    case 'event': onEvent(msg.event); break;
    case 'error': line('sys', msg.msg, 'sys'); break;
    default: break;
  }
}

function onEvent(ev) {
  if (ev.kind === 'input' && ev.event === 'frame_skipped') {
    framesSent += 0;
  } else if (ev.kind === 'input' && ev.event === 'chunk') {
    if (ev.frames) { lastFrameTs = performance.now(); }
  } else if (ev.kind === 'tool' && ev.event === 'tool_submit') {
    pollTasksSoon();
  }
}

/* ---------------- tools ---------------- */
function trackTask(task) {
  activeTasks.set(task.id, task);
  renderTasks();
  pollTasksSoon();
}

function pollTasksSoon() {
  if (pollTimer) return;
  pollTimer = setTimeout(async () => {
    pollTimer = null;
    try {
      const res = await fetch('/api/tasks');
      const data = await res.json();
      for (const t of data.tasks) activeTasks.set(t.id, t);
      renderTasks();
      if ([...activeTasks.values()].some((t) => t.status === 'pending' || t.status === 'running')) pollTasksSoon();
    } catch (e) { /* transient: next task will retry */ }
  }, 500);
}

function renderTasks() {
  els.toolTasks.innerHTML = '';
  for (const t of [...activeTasks.values()].reverse()) {
    const row = document.createElement('div');
    row.className = 'task';
    const head = document.createElement('div');
    head.className = 'taskhead';
    head.textContent = `${t.name} · ${t.status} · ${t.exec_s != null ? t.exec_s + 's' : '…'}`;
    const act = document.createElement('button');
    act.textContent = '取消';
    act.disabled = !['pending', 'running'].includes(t.status);
    act.onclick = async () => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'tool_cancel', id: t.id }));
      const r = await fetch('/api/tasks'); const d = await r.json();
      for (const x of d.tasks) activeTasks.set(x.id, x);
      renderTasks();
    };
    head.appendChild(act);
    row.appendChild(head);
    if (t.result || t.error) {
      const pre = document.createElement('pre');
      pre.textContent = (t.error || JSON.stringify(t.result, null, 1)).slice(0, 1200);
      row.appendChild(pre);
    }
    els.toolTasks.appendChild(row);
  }
}

function renderTaskResult(msg) {
  els.toolOut.textContent = JSON.stringify(msg, null, 1).slice(0, 1500);
}

/* ---------------- tutor ---------------- */
function showScene(s, source, latency) {
  scene = s; sceneSource = source;
  drawScene();
  hint(`来源：${source}${latency ? ` · ${latency}s` : ''} · 生成失败不会替换为演示场景`);
}

function drawScene() {
  if (!scene) { els.tutor.innerHTML = '<p class="hint">还没有场景，先在上面用自然语言生成一个。</p>'; return; }
  els.tutor.innerHTML = renderScene(scene).svg;
  els.tutor.querySelectorAll('[data-node]').forEach((g) => {
    g.style.cursor = 'pointer';
    g.addEventListener('click', () => {
      const id = g.getAttribute('data-node');
      for (const c of scene.cards) {
        const n = (c.nodes || []).find((x) => x.id === id);
        if (!n) continue;
        const next = prompt('节点文字', n.label);
        if (next && next !== n.label) { n.label = next; drawScene(); }
        return;
      }
    });
  });
  els.tutor.querySelectorAll('[data-step]').forEach((g) => {
    g.style.cursor = 'pointer';
    g.addEventListener('click', () => {
      const sid = g.getAttribute('data-step');
      const order = ['todo', 'doing', 'done'];
      for (const c of scene.cards) {
        const st = (c.steps || []).find((x, i) => (x.id || String(i)) === sid);
        if (!st) continue;
        st.state = order[(order.indexOf(st.state || 'todo') + 1) % order.length];
        drawScene(); return;
      }
    });
  });
}

/* ---------------- artifact canvas ---------------- */
function showArtifact(art, latency) {
  artifact = art;
  els.artMsg.textContent = `${art.title} · v${art.version}${latency ? ` · ${latency}s` : ''}`;
  const htmlBlock = (art.blocks || []).find((b) => b.type === 'html');
  const sceneBlock = (art.blocks || []).find((b) => b.type === 'scene');

  els.artVersions.innerHTML = '';
  const opts = [art.version, ...(art.versions || []).map((v) => v.version)];
  [...new Set(opts)].sort((a, b) => b - a).forEach((v) => {
    const o = document.createElement('option');
    o.value = v; o.textContent = 'v' + v;
    els.artVersions.appendChild(o);
  });

  if (htmlBlock) {
    // sandboxed iframe: no same-origin, so generated JS cannot touch the host page
    els.artFrame.src = '/artifacts/' + art.id + '/html';
    els.artFrameWrap.classList.remove('hidden');
    els.artScene.innerHTML = '';
  } else if (sceneBlock) {
    els.artFrameWrap.classList.add('hidden');
    scene = sceneBlock.scene;
    els.artScene.innerHTML = renderScene(scene).svg;
  }
}

els.artForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const prompt = els.artPrompt.value.trim();
  if (!prompt) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) { els.artMsg.textContent = '先建立连接'; return; }
  els.artMsg.textContent = '生成中…（后台任务，实时音频不受影响）';
  ws.send(JSON.stringify({ type: 'artifact', prompt, kind: els.artKind.value }));
});

els.artEditBtn.onclick = () => {
  const instruction = els.artEdit.value.trim();
  if (!instruction || !ws) return;
  els.artMsg.textContent = '修改中…（产生新版本）';
  ws.send(JSON.stringify({ type: 'artifact_edit', instruction }));
};
els.artRollback.onclick = () => {
  if (!ws || !artifact) return;
  ws.send(JSON.stringify({ type: 'artifact_rollback', version: Number(els.artVersions.value) }));
};
els.artExportHtml.onclick = () => {
  if (!artifact) return;
  const b = (artifact.blocks || []).find((x) => x.type === 'html');
  if (!b) return;
  const blob = new Blob([b.html], { type: 'text/html' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = artifact.id + '.html'; a.click();
};
els.artExportJson.onclick = () => {
  if (!artifact) return;
  const blob = new Blob([JSON.stringify(artifact, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = artifact.id + '.json'; a.click();
};

/* ---------------- sessions ---------------- */
function onSessionState(msg) {
  if (msg.sessions) {
    els.sessOut.textContent = '';
    for (const s of msg.sessions) {
      const row = document.createElement('div');
      row.className = 'sess';
      row.innerHTML = `<span></span><span class="hint">${s.turns} turns</span>`;
      row.firstChild.textContent = s.name || s.id;
      row.onclick = () => ws && ws.send(JSON.stringify({ type: 'session_load', id: s.id }));
      const del = document.createElement('button');
      del.textContent = '删除';
      del.onclick = (e) => { e.stopPropagation(); ws && ws.send(JSON.stringify({ type: 'session_delete', id: s.id })); };
      row.appendChild(del);
      els.sessOut.appendChild(row);
    }
  } else if (msg.session) {
    line('sys', `会话 ${msg.session.id}${msg.reset_s ? ` · 重置 ${msg.reset_s}s` : ''}`, 'sys');
    if (msg.cleared) line('sys', '已清理：' + msg.cleared.join(' / '), 'sys');
  } else if (msg.status === 'resetting') {
    line('sys', '正在重置模型上下文…', 'sys');
  }
}

/* ---------------- capture ---------------- */
async function acquireVisual(next) {
  els.perm.textContent = '';
  try {
    if (next === 'camera') {
      if (!camStream) camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 15 } });
      els.cam.srcObject = camStream;
      els.cam.classList.remove('hidden'); els.screen.classList.add('hidden');
    } else if (next === 'screen') {
      if (!screenStream) {
        screenStream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 }, audio: false });
        screenStream.getVideoTracks()[0].addEventListener('ended', () => switchMode('camera'));
      }
      els.screen.srcObject = screenStream;
      els.screen.classList.remove('hidden'); els.cam.classList.add('hidden');
    } else {
      els.cam.classList.add('hidden'); els.screen.classList.add('hidden');
    }
    return true;
  } catch (err) {
    const map = { NotAllowedError: '权限被拒绝', NotFoundError: '没有采集设备', NotReadableError: '设备被占用', TypeError: '浏览器不支持该模式' };
    els.perm.textContent = map[err.name] || err.name;
    line('sys', els.perm.textContent, 'sys');
    return false;
  }
}

async function switchMode(next) {
  if (!['camera', 'screen', 'voice'].includes(next)) return;
  if (!(await acquireVisual(next))) return;
  mode = next;
  document.querySelectorAll('.mode').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'mode', mode }));
}

function startFrames() {
  const tick = () => {
    const delay = 1000 / Math.max(0.2, Number(cfg.fps) || 1);
    frameTimer = setTimeout(tick, delay);
    const v = mode === 'screen' ? els.screen : els.cam;
    if (!ws || ws.readyState !== WebSocket.OPEN || mode === 'voice' || !v.videoWidth) return;
    const side = Number(cfg.max_frame_side) || 960;
    const scale = Math.min(1, side / Math.max(v.videoWidth, v.videoHeight));
    const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    ctx2d.drawImage(v, 0, 0, w, h);
    canvas.toBlob(async (blob) => {
      if (!blob || !ws || ws.readyState !== WebSocket.OPEN) return;
      const body = new Uint8Array(await blob.arrayBuffer());
      const out = new Uint8Array(1 + body.length);
      out[0] = 0x02; out.set(body, 1);
      ws.send(out); framesSent += 1;
      els.fresh.textContent = '画面 ' + framesSent;
    }, 'image/jpeg', Number(cfg.jpeg_quality) || 0.65);
  };
  tick();
}

async function start() {
  if (started) return;
  started = true; els.start.disabled = true; els.stop.disabled = false;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (err) {
    els.perm.textContent = '麦克风权限被拒绝：' + err.name;
    line('sys', '麦克风不可用；文字交互仍可使用', 'sys');
  }
  await acquireVisual(mode);

  if (micStream) {
    micCtx = new AudioContext({ sampleRate: 16000 });
    await micCtx.audioWorklet.addModule('/static/mic-worklet.js');
    const src = micCtx.createMediaStreamSource(micStream);
    worklet = new AudioWorkletNode(micCtx, 'mic-chunk');
    worklet.port.onmessage = (e) => {
      const { pcm, rms } = e.data;
      if (els.barge.checked && speaking && rms > threshold()) {
        flushPlayback(); speaking = false; setStatus('listening', 'listening');
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'barge_in', t: performance.now() }));
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        const out = new Uint8Array(1 + pcm.buffer.byteLength);
        out[0] = 0x01; out.set(new Uint8Array(pcm.buffer), 1);
        ws.send(out);
      }
    };
    src.connect(worklet); worklet.connect(micCtx.destination);
  }

  playCtx = new AudioContext({ sampleRate: 24000 });
  canvas = document.createElement('canvas');
  ctx2d = canvas.getContext('2d');
  document.querySelectorAll('.mode').forEach((b) => { b.disabled = false; b.classList.toggle('active', b.dataset.mode === mode); });
  startFrames();
  connect();
}

function stop() {
  started = false; els.start.disabled = false; els.stop.disabled = true;
  if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  if (frameTimer) { clearTimeout(frameTimer); frameTimer = null; }
  flushPlayback();
  if (worklet) { try { worklet.disconnect(); } catch (e) {} worklet = null; }
  if (micCtx) { micCtx.close(); micCtx = null; }
  if (playCtx) { playCtx.close(); playCtx = null; }
  [micStream, camStream, screenStream].forEach((s) => s && s.getTracks().forEach((t) => t.stop()));
  micStream = camStream = screenStream = null;
  if (ws) { try { ws.close(); } catch (e) {} ws = null; }
  speaking = false; setStatus('idle', 'idle');
}

/* ---------------- wiring ---------------- */
els.start.onclick = () => start().catch((e) => { line('sys', 'start failed: ' + e.message, 'sys'); stop(); });
els.stop.onclick = stop;
document.querySelectorAll('.mode').forEach((b) => b.addEventListener('click', () => switchMode(b.dataset.mode)));

els.chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = els.chatInput.value.trim();
  if (!text) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) { line('sys', '先点「开始」建立连接', 'sys'); return; }
  els.chatInput.value = '';
  line('我', text, 'me');

  // Vision questions and voice replies need the omni path (images / speech).
  // Plain text uses the streaming endpoint so words appear as they are generated.
  if (els.useFrame.checked || els.voiceReply.checked) {
    ws.send(JSON.stringify({ type: 'text', text, voice_reply: els.voiceReply.checked,
                             use_frame: els.useFrame.checked }));
    return;
  }
  const div = document.createElement('div');
  div.className = 'line ai';
  div.innerHTML = '<span class="who">AI</span><span class="txt"></span>';
  const span = div.querySelector('.txt');
  els.log.appendChild(div);
  els.log.scrollTop = els.log.scrollHeight;
  try {
    const res = await fetch('/api/text/stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok || !res.body) { span.textContent = '（流式不可用）'; return; }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const part of parts) {
        const m = part.match(/^data: (.*)$/m);
        if (!m) continue;
        const ev = JSON.parse(m[1]);
        if (ev.first_token_s != null) els.latency.textContent = `首字 ${Math.round(ev.first_token_s * 1000)} ms`;
        if (ev.delta) span.textContent += ev.delta;
        if (ev.done) els.latency.textContent += ` · 完成 ${Math.round(ev.gen_s * 1000)} ms`;
        if (ev.error) span.textContent += `\n[错误] ${ev.error}`;
      }
    }
  } catch (err) {
    span.textContent += '\n[错误] ' + err.message;
  }
});

els.toolForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const name = els.toolName.value, args = els.toolArgs.value.trim();
  if (!ws || ws.readyState !== WebSocket.OPEN) { line('sys', '先建立连接', 'sys'); return; }
  ws.send(JSON.stringify({ type: 'tool', name, args }));
});

els.tutorForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const instruction = els.tutorPrompt.value.trim();
  if (!instruction) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) { hint('先建立连接'); return; }
  hint('生成中…（后台任务，不阻塞实时音频）');
  ws.send(JSON.stringify({ type: 'tutor', instruction }));
});

els.tutorEditForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const instruction = els.tutorEdit.value.trim();
  if (!instruction) return;
  ws.send(JSON.stringify({ type: 'tutor_edit', instruction }));
  hint('修改中…');
});

els.tutorPush.onclick = () => {
  if (!scene) return;
  ws.send(JSON.stringify({ type: 'scene_set', scene }));
  hint('已把本地修改同步到服务端');
};

els.tutorExport.onclick = () => {
  if (!scene) return;
  const { svg } = renderScene(scene);
  const blob = new Blob([svg], { type: 'image/svg+xml' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = (scene.id || 'scene') + '.svg'; a.click();
};
els.tutorJson.onclick = () => {
  if (!scene) return;
  const blob = new Blob([JSON.stringify(scene, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = (scene.id || 'scene') + '.json'; a.click();
};

els.cfgApply.onclick = () => {
  cfg.fps = Number(els.cfgFps.value);
  cfg.jpeg_quality = Number(els.cfgQ.value);
  cfg.change_threshold = Number(els.cfgTh.value);
  cfg.max_frame_side = Number(els.cfgSide.value);
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'config', ...cfg }));
  line('sys', `设置：fps=${cfg.fps} q=${cfg.jpeg_quality} 阈值=${cfg.change_threshold} 边长=${cfg.max_frame_side}`, 'sys');
};

els.sessNew.onclick = () => {
  ws.send(JSON.stringify({ type: 'session_new', name: els.sessName.value.trim() }));
};
els.sessList.onclick = () => ws.send(JSON.stringify({ type: 'session_list' }));

document.querySelectorAll('.tab').forEach((t) => {
  t.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x === t));
    document.querySelectorAll('.tabpane').forEach((p) => p.classList.add('hidden'));
    $('tab-' + t.dataset.tab).classList.remove('hidden');
  });
});

setInterval(() => {
  if (!lastFrameTs) { els.fresh.textContent = '画面 —'; return; }
  els.fresh.textContent = '画面 ' + Math.max(0, Math.round((performance.now() - lastFrameTs) / 1000)) + 's 前';
}, 1000);
