/* Glimiboo live demo client: camera / screen / voice through the gateway proxy.
 *
 * Speaks exactly the workbench protocol (0x01 mic pcm16@16k, 0x02 jpeg, 0x03 audio
 * pcm16@24k, JSON mode/barge_in) so the public page reuses the real realtime path
 * instead of a second implementation.
 */
import { PlaybackPlanner } from '/static/audio_planner.js';

const $ = (id) => document.getElementById(id);
const els = { cam: $('cam'), start: $('start'), stop: $('stop'), mic: $('mic'),
  status: $('status'), log: $('log'), queue: $('queue') };

let ws = null, micCtx = null, playCtx = null, worklet = null;
let micStream = null, camStream = null, screenStream = null;
let canvas = null, ctx2d = null, frameTimer = null;
let planner = new PlaybackPlanner({ continuity: true });
let speaking = false, started = false, mode = 'camera';

function setStatus(t, cls) { els.status.textContent = t; els.status.className = 'pill ' + (cls || 'idle'); }
function log(who, text) {
  const d = document.createElement('div');
  d.className = 'line';
  d.textContent = (who ? who + ' · ' : '') + text;
  els.log.appendChild(d); els.log.scrollTop = els.log.scrollHeight;
}

function wsUrl() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  return `${proto}://${location.host}/live-ws`;
}

function playPcm(buf) {
  if (!playCtx) return;
  const pcm = new Int16Array(buf);
  if (!pcm.length) return;
  const ab = playCtx.createBuffer(1, pcm.length, 24000);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const src = playCtx.createBufferSource();
  src.buffer = ab; src.connect(playCtx.destination);
  const plan = planner.push(ab.duration, playCtx.currentTime);
  src.start(plan.startAt);
  const st = planner.summary;
  els.queue.textContent = `播放 ${st.chunks} · 缺口 ${st.underruns}`;
  src.onended = () => {};
}

async function start() {
  if (started) return;
  started = true;
  els.start.disabled = true; els.stop.disabled = false;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
    camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    els.cam.srcObject = camStream;
  } catch (err) {
    log('权限', err.name + ' — 需要麦克风和摄像头');
    stop(); return;
  }
  micCtx = new AudioContext({ sampleRate: 16000 });
  await micCtx.audioWorklet.addModule('/static/mic-worklet.js');
  const src = micCtx.createMediaStreamSource(micStream);
  worklet = new AudioWorkletNode(micCtx, 'mic-chunk');
  worklet.port.onmessage = (e) => {
    const { pcm, rms } = e.data;
    if (speaking && rms > 0.08 && ws && ws.readyState === 1) {
      ws.send(JSON.stringify({ type: 'barge_in', t: performance.now() }));
      speaking = false;
    }
    if (ws && ws.readyState === 1) {
      const out = new Uint8Array(1 + pcm.buffer.byteLength);
      out[0] = 0x01; out.set(new Uint8Array(pcm.buffer), 1);
      ws.send(out);
    }
  };
  src.connect(worklet); worklet.connect(micCtx.destination);
  playCtx = new AudioContext({ sampleRate: 24000 });

  canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 480;
  ctx2d = canvas.getContext('2d');
  frameTimer = setInterval(() => {
    if (!ws || ws.readyState !== 1 || mode === 'voice') return;
    const v = mode === 'screen' ? screenVideo() : els.cam;
    if (!v || !v.videoWidth) return;
    ctx2d.drawImage(v, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(async (b) => {
      if (!b || !ws || ws.readyState !== 1) return;
      const body = new Uint8Array(await b.arrayBuffer());
      const out = new Uint8Array(1 + body.length);
      out[0] = 0x02; out.set(body, 1);
      ws.send(out);
    }, 'image/jpeg', 0.6);
  }, 1000);

  connect();
}

function screenVideo() {
  if (!screenStream) return null;
  if (!document.getElementById('screenVid')) {
    const v = document.createElement('video');
    v.id = 'screenVid'; v.autoplay = true; v.muted = true; v.playsInline = true;
    v.style.display = 'none'; document.body.appendChild(v);
    v.srcObject = screenStream;
  }
  return document.getElementById('screenVid');
}

function connect() {
  ws = new WebSocket(wsUrl());
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    setStatus('listening', 'listening');
    document.querySelectorAll('.mode').forEach((b) => { b.disabled = false; });
    ws.send(JSON.stringify({ type: 'mode', mode }));
    els.mic.disabled = false;
    log('sys', '已连上实时模型');
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'turn') {
        speaking = !m.listen;
        setStatus(speaking ? 'speaking' : 'listening', speaking ? 'speaking' : 'listening');
        if (m.text) log('Glimiboo', m.text);
      } else if (m.type === 'error') {
        log('err', m.msg); setStatus('error', 'error');
        if (/active|busy/.test(m.msg)) { els.start.disabled = true; }
      } else if (m.type === 'mode_state') {
        log('sys', '模式：' + m.mode);
      }
      return;
    }
    const bytes = new Uint8Array(ev.data);
    if (bytes[0] === 0x03) playPcm(ev.data.slice(1));
  };
  ws.onclose = () => { setStatus('idle', 'idle'); document.querySelectorAll('.mode').forEach((b) => { b.disabled = true; }); };
}

function stop() {
  started = false;
  els.start.disabled = false; els.stop.disabled = true; els.mic.disabled = true;
  document.querySelectorAll('.mode').forEach((b) => { b.disabled = true; });
  if (frameTimer) { clearInterval(frameTimer); frameTimer = null; }
  if (worklet) { try { worklet.disconnect(); } catch (e) {} worklet = null; }
  if (micCtx) { micCtx.close(); micCtx = null; }
  if (playCtx) { playCtx.close(); playCtx = null; }
  [micStream, camStream, screenStream].forEach((s) => s && s.getTracks().forEach((t) => t.stop()));
  micStream = camStream = screenStream = null;
  if (ws) { try { ws.close(); } catch (e) {} ws = null; }
  setStatus('idle', 'idle');
}

els.start.onclick = () => start().catch((e) => { log('err', e.message); stop(); });
els.stop.onclick = stop;
document.querySelectorAll('.mode').forEach((b) => {
  b.onclick = async () => {
    const next = b.dataset.mode;
    if (next === 'screen') {
      try {
        screenStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
      } catch (e) { log('权限', '屏幕共享被拒绝'); return; }
    }
    mode = next;
    document.querySelectorAll('.mode').forEach((x) => x.classList.toggle('active', x.dataset.mode === mode));
    if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'mode', mode }));
  };
});
