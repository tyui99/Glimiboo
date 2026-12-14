/* Glimiboo unified workbench: typed chat, live voice/video, and the canvas in one page.
 *
 * Text goes through /api/chat (SSE, ~0.1 s first token). Voice goes through /live-ws,
 * which the public gateway proxies to the realtime duplex model — one visitor at a time.
 * Both land in the same conversation log and the same server-side session, so a typed
 * follow-up can continue a spoken exchange.
 */
import { renderScene, STYLES } from '/static/tutor.js';
import { PlaybackPlanner } from '/static/audio_planner.js';

const $ = (id) => document.getElementById(id);
const els = {
  log: $('log'), input: $('input'), send: $('send'), stop: $('stop'),
  status: $('status'), welcome: $('welcome'), toast: $('toast'),
  canvas: $('canvas'), canvasBody: $('canvasBody'), canvasTitle: $('canvasTitle'),
  closeCanvas: $('closeCanvas'), theme: $('theme'),
  makeScene: $('makeScene'), makeHtml: $('makeHtml'),
  mic: $('mic'), levelBar: $('levelBar'), privacy: $('privacy'), voiceCmd: $('voiceCmd'),
};

const style = document.createElement('style');
style.textContent = STYLES + `
.msg .meta { display:block; margin-top:6px; font-size:11px; opacity:.65 }
.livebar { display:flex; align-items:center; gap:10px; padding:8px 4px; }
.mic-btn { display:flex; align-items:center; gap:8px; border:1px solid var(--line);
  background:var(--bg-soft); color:var(--text); border-radius:999px; padding:8px 14px; cursor:pointer; }
.mic-btn[aria-pressed="true"] { border-color:var(--accent-2); color:var(--accent-2); }
.mic-btn:disabled { opacity:.45; cursor:not-allowed; }
.mic-ico { font-size:16px; }
.level { flex:1; height:6px; border-radius:99px; background:var(--line); overflow:hidden; min-width:60px; }
.level i { display:block; height:100%; width:0%; background:linear-gradient(90deg,var(--accent),var(--accent-2)); transition:width .08s linear; }
.srcs { display:flex; gap:6px; align-items:center; }
.src { border:1px solid var(--line); background:transparent; border-radius:10px; padding:5px 9px; cursor:pointer; }
.src[aria-pressed="true"] { border-color:var(--accent); background:color-mix(in srgb, var(--accent) 18%, transparent); }
.src:disabled { opacity:.4; cursor:not-allowed; }
.privacy { font-size:11px; color:var(--warn); }
.chips-persistent { padding:2px 2px 0; justify-content:flex-start; }
`;
document.head.appendChild(style);

let streaming = null;
let busy = false;
let theme = localStorage.getItem('glimiboo-theme') || '';

/* ---------------- theme ---------------- */
function applyTheme(next) {
  theme = next;
  if (next) document.documentElement.dataset.theme = next; else delete document.documentElement.dataset.theme;
  localStorage.setItem('glimiboo-theme', next || '');
}
if (theme) applyTheme(theme);
els.theme.onclick = () => {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches;
  const current = document.documentElement.dataset.theme || (dark ? 'dark' : 'light');
  applyTheme(current === 'dark' ? 'light' : 'dark');
};

/* ---------------- helpers ---------------- */
function setStatus(text, cls) { els.status.textContent = text; els.status.className = 'pill ' + (cls || 'idle'); }
function toast(msg, ms = 2800) {
  els.toast.textContent = msg; els.toast.classList.add('show');
  clearTimeout(toast._t); toast._t = setTimeout(() => els.toast.classList.remove('show'), ms);
}
function addMsg(who, text, tag) {
  els.welcome.classList.add('hidden');
  const d = document.createElement('div');
  d.className = 'msg ' + (who === 'me' ? 'me' : 'ai');
  d.textContent = text;
  if (tag) {
    const m = document.createElement('span');
    m.className = 'meta'; m.textContent = tag; d.appendChild(m);
  }
  els.log.appendChild(d); els.log.scrollTop = els.log.scrollHeight;
  return d;
}
function addToolCard(tool) {
  els.welcome.classList.add('hidden');
  const card = document.createElement('div');
  card.className = 'toolcard ' + (tool.status === 'ok' ? 'ok' : tool.status === 'error' ? 'err' : 'queued');
  const head = document.createElement('div');
  head.className = 'toolcard-head';
  head.textContent = `${tool.name}(${tool.args || ''}) · ${tool.status}`;
  const body = document.createElement('div');
  body.className = 'toolcard-body';
  body.textContent = typeof tool.result === 'object' ? JSON.stringify(tool.result) : String(tool.result ?? '');
  card.appendChild(head); card.appendChild(body);
  els.log.appendChild(card);
  els.log.scrollTop = els.log.scrollHeight;
}

function freshFrameB64() {
  const f = live.lastFrame;
  if (!f || Date.now() - f.at > 10000) return null;
  let bin = '';
  const bytes = f.bytes;
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  }
  return btoa(bin);
}

function setBusy(on) {
  busy = on;
  document.querySelectorAll('.chip').forEach((c) => { c.disabled = on; });
  els.send.disabled = on; els.makeScene.disabled = on; els.makeHtml.disabled = on;
  els.stop.classList.toggle('hidden', !on); els.send.classList.toggle('hidden', on);
}

/* ---------------- typed chat (SSE) ---------------- */
async function sendMessage(text) {
  const message = (text || els.input.value).trim();
  if (!message || busy) return;
  els.input.value = ''; els.input.style.height = 'auto';
  addMsg('me', message);
  const bubble = addMsg('ai', '…');
  setBusy(true); setStatus('thinking', 'thinking');
  streaming = new AbortController();
  const hardTimeout = setTimeout(() => streaming && streaming.abort(), 180000);
  let acc = '';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, image_b64: freshFrameB64() }), signal: streaming.signal,
    });
    if (!res.ok || !res.body) {
      const err = await res.json().catch(() => ({ error: 'HTTP ' + res.status }));
      throw new Error(err.error || ('HTTP ' + res.status));
    }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = '';
    setStatus('streaming', 'streaming');
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n'); buf = parts.pop();
      for (const part of parts) {
        const m = part.match(/^data: (.*)$/m); if (!m) continue;
        const ev = JSON.parse(m[1]);
        if (ev.tool) {
          addToolCard(ev.tool);
          if (ev.tool.job_id) watchJob(ev.tool.job_id, ev.tool.name, ev.tool.args);
        }
        if (ev.delta) { acc += ev.delta; bubble.textContent = acc; }
        if (ev.error) throw new Error(ev.error);
        if (ev.done) { bubble.textContent = acc; const t = document.createElement('span'); t.className = 'meta'; t.textContent = ev.gen_s + 's'; bubble.appendChild(t); }
      }
    }
    setStatus('ready', 'idle');
  } catch (err) {
    if (err.name === 'AbortError') { bubble.textContent = acc || '（已停止）'; setStatus('ready', 'idle'); }
    else { bubble.textContent = '出错了：' + err.message; bubble.classList.add('err'); setStatus('error', 'error'); toast(err.message); }
  } finally { clearTimeout(hardTimeout); setBusy(false); streaming = null; }
}
els.send.onclick = (e) => { e.preventDefault(); sendMessage(); };
els.stop.onclick = () => {
  if (streaming) streaming.abort();
  if (live.ws) { live.ws.close(); stopLive(); }
};
els.input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } });
els.input.addEventListener('input', () => {
  els.input.style.height = 'auto';
  els.input.style.height = Math.min(160, els.input.scrollHeight) + 'px';
});
document.querySelectorAll('.chip').forEach((c) => { c.onclick = () => { els.input.value = c.dataset.prompt; sendMessage(); }; });

/* ---------------- live voice / video ---------------- */
const live = {
  ws: null, micCtx: null, playCtx: null, worklet: null,
  micStream: null, camStream: null, screenStream: null, bubble: null,
  canvas: null, ctx2d: null, timer: null, planner: new PlaybackPlanner({ continuity: true }),
  mode: 'voice', speaking: false,
};

window.__liveRef = () => live;   // debug hook (no secrets, local pages only)

function liveUrl() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/live-ws`;
}

function updateSources() {
  const cam = !!live.camStream, scr = !!live.screenStream;
  document.querySelector('[data-src="camera"]').setAttribute('aria-pressed', String(cam));
  document.querySelector('[data-src="screen"]').setAttribute('aria-pressed', String(scr));
  els.privacy.hidden = !(cam || scr);
  els.privacy.textContent = scr ? '● 正在共享屏幕' : (cam ? '● 摄像头开启中' : '');
  live.mode = scr ? 'screen' : (cam ? 'camera' : 'voice');
  if (live.ws && live.ws.readyState === 1) live.ws.send(JSON.stringify({ type: 'mode', mode: live.mode }));
}

function stopPlayback() {
  (live.sources || []).forEach((s) => { try { s.stop(); } catch (e) {} });
  live.sources = [];
  live.planner = new PlaybackPlanner({ continuity: true });
}

function playPcm(buf) {
  if (!live.playCtx) return;
  const pcm = new Int16Array(buf);
  if (!pcm.length) return;
  const ab = live.playCtx.createBuffer(1, pcm.length, 24000);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = live.playCtx.createBufferSource();
  src.buffer = ab; src.connect(live.playCtx.destination);
  const plan = live.planner.push(ab.duration, live.playCtx.currentTime);
  src.start(plan.startAt);
  live.sources = live.sources || [];
  live.sources.push(src);
  src.onended = () => { live.sources = (live.sources || []).filter((x) => x !== src); };
  if (plan.gapS > 0.25) toast('音频短暂排队中…', 1200);
}

function startFrames() {
  live.canvas = live.canvas || Object.assign(document.createElement('canvas'), { width: 640, height: 480 });
  live.ctx2d = live.ctx2d || live.canvas.getContext('2d');
  const tick = () => {
    live.timer = setTimeout(tick, 1000);
    window.__liveStats = window.__liveStats || { frames: 0 };
    const st = window.__liveStats;
    st.ticks = (st.ticks || 0) + 1;
    if (live.mode === 'voice') { st.skip_ws = (st.skip_ws || 0) + 1; return; }
    const v = live.mode === 'screen' ? screenVideo() : camVideo();
    if (!v || !v.videoWidth) { st.skip_video = (st.skip_video || 0) + 1; st.vw = v ? v.videoWidth : -1; st.rs = v ? v.readyState : -1; return; }
    live.ctx2d.drawImage(v, 0, 0, 640, 480);
    live.canvas.toBlob(async (b) => {
      if (!b) return;
      const body = new Uint8Array(await b.arrayBuffer());
      window.__liveStats = window.__liveStats || { frames: 0 };
      window.__liveStats.frames++;
      window.__liveStats.lastFrameAt = Date.now();
      // keep the newest frame for the next chat turn (vision question), and also stream it
      // to the realtime model when that session happens to be open
      const buf = await b.arrayBuffer();
      live.lastFrame = { bytes: new Uint8Array(buf), at: Date.now() };
      if (live.ws && live.ws.readyState === 1) {
        const out = new Uint8Array(1 + buf.byteLength);
        out[0] = 0x02; out.set(new Uint8Array(buf), 1); live.ws.send(out);
      }
    }, 'image/jpeg', 0.6);
  };
  tick();
}

function camVideo() {
  let v = document.getElementById('camVid');
  if (!v) {
    v = document.createElement('video');
    v.id = 'camVid'; v.autoplay = true; v.muted = true; v.playsInline = true;
    v.style.cssText = 'position:fixed;left:0;bottom:0;width:2px;height:2px;opacity:0.01';
    document.body.appendChild(v);
  }
  if (v.srcObject !== live.camStream) v.srcObject = live.camStream;
  if (v.paused) v.play().catch(() => {});
  return v;
}
function screenVideo() {
  let v = document.getElementById('screenVid');
  if (!v) {
    v = document.createElement('video');
    v.id = 'screenVid'; v.autoplay = true; v.muted = true; v.playsInline = true;
    v.style.cssText = 'position:fixed;left:-9999px;width:2px;height:2px';
    document.body.appendChild(v);
  }
  if (v.srcObject !== live.screenStream) v.srcObject = live.screenStream;
  if (v.paused) v.play().catch(() => {});
  return v;
}

async function startLive({ withMic = true } = {}) {
  if (live.ws) return true;
  if (withMic) {
    try {
      live.micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
    } catch (err) {
      toast('麦克风权限被拒绝，先用画面模式（' + err.name + '）');
      withMic = false;
    }
  }
  if (withMic) {
  live.micCtx = new AudioContext({ sampleRate: 16000 });
  await live.micCtx.audioWorklet.addModule('/static/mic-worklet.js');
  const src = live.micCtx.createMediaStreamSource(live.micStream);
  live.worklet = new AudioWorkletNode(live.micCtx, 'mic-chunk');
  live.worklet.port.onmessage = (e) => {
    const { pcm, rms, seq, ts } = e.data;
    els.levelBar.style.width = Math.min(100, rms * 400) + '%';
    // Measured speech RMS on real clips: median 0.011, p90 0.026, max 0.059 — the old
    // 0.08 threshold could never fire. Two consecutive frames above 0.02 avoids clicks.
    if (rms > 0.02) live.loudFrames = (live.loudFrames || 0) + 1; else live.loudFrames = 0;
    if (live.speaking && live.loudFrames >= 2 && live.ws && live.ws.readyState === 1) {
      live.ws.send(JSON.stringify({ type: 'barge_in', t: performance.now() }));
      stopPlayback();
      live.speaking = false; setStatus('listening', 'listening');
    }
    if (live.ws && live.ws.readyState === 1) {
      // 0x05 frame: [tag][u32 seq][f64 capture-ts][pcm16]
      const pcmBytes = new Uint8Array(pcm.buffer);
      const out = new Uint8Array(1 + 4 + 8 + pcmBytes.length);
      out[0] = 0x05;
      new DataView(out.buffer).setUint32(1, seq >>> 0, true);
      new DataView(out.buffer).setFloat64(5, ts, true);
      out.set(pcmBytes, 13);
      live.ws.send(out);
    }
  };
  src.connect(live.worklet); live.worklet.connect(live.micCtx.destination);
  }
  live.playCtx = new AudioContext({ sampleRate: 24000 });

  window.__liveStats = { frames: 0, mode: live.mode, opened: false };
  live.ws = new WebSocket(liveUrl());
  live.ws.binaryType = 'arraybuffer';
  live.ws.onopen = () => {
    els.mic.setAttribute('aria-pressed', String(withMic));
    setStatus('listening', 'listening');
    live.ws.send(JSON.stringify({ type: 'mode', mode: live.mode }));
    startFrames();
  };
  live.ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'turn') {
        live.speaking = !m.listen;
        setStatus(live.speaking ? 'speaking' : 'listening', live.speaking ? 'speaking' : 'listening');
        if (m.text) {
          // one bubble per utterance: the duplex model emits the sentence in slices
          if (!live.bubble) live.bubble = addMsg('ai', '');
          live.bubble.textContent += m.text;
          els.log.scrollTop = els.log.scrollHeight;
        }
        if (!m.listen) live.bubble = null;
      } else if (m.type === 'error') {
        toast(m.msg); setStatus('error', 'error');
        if (/busy/i.test(m.msg)) { live.ws.close(); stopLive(); }
      }
      return;
    }
    const bytes = new Uint8Array(ev.data);
    if (bytes[0] === 0x03) playPcm(ev.data.slice(1));
  };
  live.ws.onclose = () => { setStatus('ready', 'idle'); stopLive(); };
}

function stopLive() {
  if (live.timer) { clearTimeout(live.timer); live.timer = null; }
  if (live.worklet) { try { live.worklet.disconnect(); } catch (e) {} live.worklet = null; }
  if (live.micCtx) { live.micCtx.close(); live.micCtx = null; }
  if (live.playCtx) { live.playCtx.close(); live.playCtx = null; }
  [live.micStream, live.camStream, live.screenStream].forEach((s) => s && s.getTracks().forEach((t) => t.stop()));
  live.micStream = live.camStream = live.screenStream = null;
  if (live.ws) { const w = live.ws; live.ws = null; try { w.close(); } catch (e) {} }
  els.mic.setAttribute('aria-pressed', 'false');
  els.levelBar.style.width = '0%';
  updateSources();
  live.speaking = false;
  setStatus('ready', 'idle');
}

els.mic.onclick = () => { live.ws ? stopLive() : startLive(); };

/* Streaming voice command: partial captions while you speak, final on stop. */
const asr = { ws: null, ctx: null, node: null, stream: null, seq: 0, caption: null, parts: [] };

function ensureCaption() {
  if (asr.caption) return asr.caption;
  const el = document.createElement('div');
  el.id = 'asrCaption';
  el.className = 'asr-caption';
  el.hidden = true;
  els.composer.parentNode.insertBefore(el, els.composer);
  asr.caption = el;
  return el;
}

async function startVoiceStream() {
  const cap = ensureCaption();
  cap.hidden = false;
  cap.textContent = '● 正在听…';
  asr.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
  asr.ctx = new AudioContext({ sampleRate: 16000 });
  await asr.ctx.audioWorklet.addModule('/static/mic-worklet.js');
  const src = asr.ctx.createMediaStreamSource(asr.stream);
  asr.node = new AudioWorkletNode(asr.ctx, 'mic-chunk');
  asr.seq = 0;
  asr.node.port.onmessage = (e) => {
    const { pcm, seq } = e.data;
    if (!asr.ws || asr.ws.readyState !== 1) return;
    const bytes = new Uint8Array(pcm.buffer);
    const out = new Uint8Array(1 + 4 + 8 + bytes.length);
    out[0] = 0x05;
    new DataView(out.buffer).setUint32(1, (asr.seq++) >>> 0, true);
    new DataView(out.buffer).setFloat64(5, performance.now(), true);
    out.set(bytes, 13);
    asr.ws.send(out);
  };
  src.connect(asr.node); asr.node.connect(asr.ctx.destination);

  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  asr.ws = new WebSocket(`${proto}://${location.host}/asr-ws`);
  asr.ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === 'asr.partial') { cap.textContent = '… ' + m.text; }
    if (m.type === 'asr.final') { finishVoiceStream(m.text); }
    if (m.type === 'error') { toast(m.msg); stopVoiceStream(); }
  };
  els.voiceCmd.textContent = '■ 结束';
  els.voiceCmd.setAttribute('aria-pressed', 'true');
}

async function stopVoiceStream() {
  if (asr.ws && asr.ws.readyState === 1) asr.ws.send(JSON.stringify({ type: 'commit' }));
  els.voiceCmd.textContent = '转写中…';
}

async function finishVoiceStream(text) {
  const cap = ensureCaption();
  cap.textContent = text ? '✓ ' + text : '（没有识别到语音）';
  stopMic();
  try {
    if (!text) return;
    const res = await fetch('/api/voice_final', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    addMsg('me', text, '语音 · 转写');
    (data.tools || []).forEach((t) => {
      addToolCard(t);
      if (t.job_id) watchJob(t.job_id, t.name, t.args);
    });
    if (!(data.tools || []).length) toast('已转写，没有触发工具', 2000);
  } catch (err) {
    toast('命令执行失败：' + err.message, 3000);
  } finally {
    els.voiceCmd.textContent = '🗣 命令';
    els.voiceCmd.setAttribute('aria-pressed', 'false');
    setTimeout(() => { if (asr.caption) asr.caption.hidden = true; }, 4000);
  }
}

function stopMic() {
  if (asr.node) { try { asr.node.disconnect(); } catch (e) {} asr.node = null; }
  if (asr.ctx) { asr.ctx.close(); asr.ctx = null; }
  if (asr.stream) { asr.stream.getTracks().forEach((t) => t.stop()); asr.stream = null; }
  if (asr.ws) { try { asr.ws.close(); } catch (e) {} asr.ws = null; }
}

els.voiceCmd.onclick = () => {
  if (asr.ws && asr.ws.readyState === 1) stopVoiceStream();
  else startVoiceStream().catch((e) => { toast('麦克风不可用：' + e.message); stopMic(); });
};

document.querySelectorAll('.src').forEach((btn) => {
  btn.onclick = async () => {
    const kind = btn.dataset.src;
    try {
      if (kind === 'camera') {
        if (live.camStream) { live.camStream.getTracks().forEach((t) => t.stop()); live.camStream = null; }
        else live.camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 15 } });
      } else {
        if (live.screenStream) { live.screenStream.getTracks().forEach((t) => t.stop()); live.screenStream = null; }
        else live.screenStream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 2 }, audio: false });
      }
      updateSources();
      if (live.camStream || live.screenStream) startFrames();
    } catch (err) {
      toast(kind === 'camera' ? '摄像头不可用：' + err.name : '屏幕共享被取消');
    }
  };
});

/* ---------------- canvas ---------------- */
function openCanvas() {
  els.canvas.classList.add('open');
  renderTabs();
}

function renderTabs() {
  let bar = document.getElementById('artifactTabs');
  if (!bar) {
    bar = document.createElement('div');
    bar.id = 'artifactTabs';
    bar.className = 'tabs';
    els.canvas.querySelector('.canvas-head').prepend(bar);
  }
  bar.innerHTML = '';
  artifacts.forEach((a, i) => {
    const b = document.createElement('button');
    b.className = 'tab' + (activeArtifact === a ? ' active' : '');
    b.textContent = (a.topic || a.kind).slice(0, 12) + (a.status === 'running' ? ' …' : '');
    b.onclick = () => showArtifact(a);
    bar.appendChild(b);
  });
}

function showArtifact(a) {
  activeArtifact = a;
  renderTabs();
  els.canvasTitle.textContent = a.topic.slice(0, 22);
  if (a.status === 'running' || a.status === 'queued') {
    els.canvasBody.innerHTML = '<div class="jobbox"><div class="bar"><i style="width:' + (a.progress || 8) + '%"></i></div>'
      + '<p class="hint">后台生成中，你可以继续聊天或说话</p>'
      + '<button class="ghost-btn" id="cancelJob">取消这个任务</button></div>';
    els.canvasBody.querySelector('#cancelJob').onclick = async () => {
      await fetch('/api/job/' + a.jobId + '/cancel', { method: 'POST' });
      a.status = 'cancelled'; showArtifact(a);
    };
  } else if (a.status === 'done') {
    if (a.data.kind === 'html') {
      els.canvasBody.innerHTML = '<iframe sandbox="allow-scripts" referrerpolicy="no-referrer"></iframe>';
      els.canvasBody.querySelector('iframe').src = a.data.url;
    } else {
      els.canvasBody.innerHTML = renderScene(a.data.scene).svg;
      els.canvasBody.querySelectorAll('g.card').forEach((g) => {
        g.style.cursor = 'pointer';
        g.addEventListener('click', () => {
          const id = g.getAttribute('data-card');
          fetch('/api/ui', { method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'select_card', target: id, params: { artifact: a.data.id } }) }).catch(() => {});
          toast('已选中：' + id, 1200);
        });
      });
    }
  } else {
    const msg = document.createElement('p');
    msg.className = 'hint';
    msg.textContent = a.status === 'cancelled' ? '已取消' : '失败：' + (a.error || '');
    els.canvasBody.innerHTML = '';
    els.canvasBody.appendChild(msg);
  }
}
els.closeCanvas.onclick = () => els.canvas.classList.remove('open');
els.canvas.addEventListener('click', (e) => {
  if (matchMedia('(max-width: 900px)').matches && e.target.closest('.canvas-head') && !e.target.closest('button')) {
    els.canvas.classList.toggle('open');
  }
});

let activeJob = null;
const artifacts = [];          // {id, kind, topic, jobId, status, progress, data}
let activeArtifact = null;

/* A canvas job started from chat (tool call): create a tab and follow its job. */
async function watchJob(jobId, kind, topic) {
  openCanvas();
  const art = { id: null, kind, topic: String(topic || kind), jobId, status: 'running', progress: 8, data: null };
  artifacts.push(art);
  showArtifact(art);
  for (let i = 0; i < 240; i++) {
    await new Promise((r) => setTimeout(r, 1000));
    let st;
    try { st = await (await fetch('/api/job/' + jobId)).json(); } catch (e) { return; }
    art.progress = st.progress || 0;
    if (activeArtifact === art) renderTabs();
    if (st.status === 'done') { art.status = 'done'; art.data = st.result; showArtifact(art); return; }
    if (st.status === 'cancelled') { art.status = 'cancelled'; showArtifact(art); return; }
    if (st.status === 'failed') { art.status = 'failed'; art.error = st.error; showArtifact(art); return; }
  }
}

async function makeArtifact(kind) {
  const topic = (els.input.value || '').trim()
    || (els.log.querySelector('.msg.me')?.textContent || '').trim() || '解释 KV Cache';
  openCanvas();
  const art = { id: null, kind, topic, jobId: null, status: 'queued', progress: 5, data: null };
  artifacts.push(art);
  showArtifact(art);
  try {
    const res = await fetch('/api/artifact', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: topic, kind }),
    });
    const queued = await res.json();
    if (!res.ok) throw new Error(queued.error || ('HTTP ' + res.status));
    art.jobId = queued.job_id;
    art.status = 'running';
    for (let i = 0; i < 240; i++) {
      await new Promise((r) => setTimeout(r, 1000));
      const st = await (await fetch('/api/job/' + art.jobId)).json();
      art.progress = st.progress || 0;
      if (activeArtifact === art) renderTabs();
      if (st.status === 'done') { art.status = 'done'; art.data = st.result; showArtifact(art); return; }
      if (st.status === 'cancelled') { art.status = 'cancelled'; showArtifact(art); return; }
      if (st.status === 'failed') { art.status = 'failed'; art.error = st.error; showArtifact(art); return; }
    }
    art.status = 'failed'; art.error = '生成超时'; showArtifact(art);
  } catch (err) {
    art.status = 'failed'; art.error = err.message; showArtifact(art);
  }
}
els.makeScene.onclick = () => makeArtifact('scene');
els.makeHtml.onclick = () => makeArtifact('html');

addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); els.input.focus(); }
  if (e.key === 'Escape') els.canvas.classList.remove('open');
});
