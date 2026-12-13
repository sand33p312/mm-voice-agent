// Saccade browser client: capture mic + camera, stream over one WebSocket,
// render the HUD. Media framing is described in saccade/protocol.py.

const KIND_AUDIO = 1, KIND_VIDEO = 2;
const VIDEO_FPS = 5, VIDEO_W = 640, VIDEO_H = 480, JPEG_Q = 0.7;
const MAX_BUFFERED = 512 * 1024;   // skip video frames if the socket is backed up (audio is never skipped)
const $ = (id) => document.getElementById(id);

const state = {
  ws: null, session: null, running: false, backoff: 250,
  audioSeq: 0, videoSeq: 0, videoSent: 0, videoSentWindow: [], utterances: 0,
  pingId: 0, pings: new Map(), rtt: null,
  ctx: null, node: null, stream: null, videoTimer: null, pingTimer: null,
  thresholds: { on: 0.5, off: 0.35 },
  descriptions: new Map(), currentKf: null,
  play: null, playCtx: null, agentMsgs: new Map(), ttfabs: [],
};

function storage(k, v) {           // sessionStorage can throw in some contexts
  try { if (v === undefined) return sessionStorage.getItem(k); sessionStorage.setItem(k, v); } catch { return null; }
}

// ---------------------------------------------------------------- framing
function frame(kind, seq, payload) {
  const body = payload instanceof ArrayBuffer ? new Uint8Array(payload) : payload;
  const buf = new ArrayBuffer(16 + body.byteLength);
  const dv = new DataView(buf);
  dv.setUint8(0, kind); dv.setUint8(1, 0); dv.setUint16(2, 0, true);
  dv.setUint32(4, seq >>> 0, true); dv.setFloat64(8, performance.now(), true);
  new Uint8Array(buf, 16).set(body);
  return buf;
}

// ---------------------------------------------------------------- socket
function connect() {
  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  setConn("connecting", "");
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", session: storage("saccade.session"), client: "browser" }));
  };
  ws.onmessage = (e) => { if (typeof e.data === "string") onJson(JSON.parse(e.data)); else onAudio(e.data); };
  ws.onclose = (e) => {
    setConn(`offline (${e.code})`, "bad");
    if (state.running) {
      logLine("x", `socket closed (${e.code} ${e.reason || ""}), reconnecting in ${state.backoff} ms`);
      setTimeout(() => state.running && connect(), state.backoff);
      state.backoff = Math.min(4000, state.backoff * 2);
    }
  };
}

function send(data) {
  const ws = state.ws;
  if (ws && ws.readyState === WebSocket.OPEN) { ws.send(data); return true; }
  return false;
}

function onJson(m) {
  switch (m.type) {
    case "welcome":
      state.session = m.session; storage("saccade.session", m.session); state.backoff = 250;
      setConn(m.resumed ? "connected (resumed)" : "connected", "ok");
      logLine("e", `session ${m.session} ${m.resumed ? "resumed" : "started"}`);
      break;
    case "pong": {
      const sent = state.pings.get(m.id);
      if (sent !== undefined) { state.rtt = performance.now() - sent; state.pings.delete(m.id); $("rtt").textContent = `rtt ${state.rtt.toFixed(1)} ms`; }
      break;
    }
    case "VADLevel": updateLevel(m); break;
    case "SpeechStarted":
      state.utterances++; $("k-utt").textContent = state.utterances;
      setBadge("speech", "user speaking"); logLine("s", `speech started  (utterance ${m.utterance_id})`);
      break;
    case "SpeechPaused":
      setBadge("paused", `pause after ${m.silence_ms.toFixed(0)} ms`);
      logLine("p", `tentative end  ${m.audio_ms.toFixed(0)} ms of audio, true end of speech marked`);
      break;
    case "SpeechResumed":
      setBadge("speech", "resumed"); logLine("s", `resumed after ${m.paused_for_ms.toFixed(0)} ms pause`);
      break;
    case "SpeechEnded":
      setBadge("", "listening"); logLine("e", `utterance ${m.utterance_id} ended  (${(m.duration_ms / 1000).toFixed(2)} s of speech)`);
      break;
    case "stats": updateStats(m); break;
    case "transcript": addUser(m); break;
    case "response_delta": addAgentDelta(m); break;
    case "stop":
      if (state.play) state.play.port.postMessage({ type: "stop", turn: m.turn_id });
      markCancelled(m.turn_id, m.reason); break;
    case "duck":     // barge-in stage 1: dip the volume on the first voiced window, restore if it was not speech
      if (state.play) state.play.port.postMessage({ type: "duck", gain: m.gain });
      if (m.gain < 1) logLine("x", `turn ${m.turn_id}: you may be speaking, volume ducked`);
      else logLine("e", `turn ${m.turn_id}: not speech, volume restored`);
      break;
    case "resumed":
      logLine("p", `false interruption (${m.why}): resuming turn ${m.from_turn}`); break;
    case "TurnTrace": showTrace(m); break;
    case "error": logLine("x", `turn ${m.turn_id} error: ${m.message}`); break;
    case "KeyframeSelected": addKeyframe(m); break;
    case "SceneRestored": setCurrentKeyframe(m.keyframe_id); logLine("p", `scene restored to keyframe #${m.keyframe_id} (no new frame sent)`);
      state.currentKf = m.keyframe_id; renderScene(); break;
    case "SceneDescribed":
      state.descriptions.set(m.keyframe_id, m); renderScene();
      logLine("e", `keyframe #${m.keyframe_id} described by ${m.backend} in ${m.latency_ms.toFixed(0)} ms (background)`);
      break;
  }
}

// ---------------------------------------------------------------- capture
async function start() {
  $("start").hidden = true; $("stop").hidden = false;
  state.running = true;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: VIDEO_W, height: VIDEO_H, frameRate: 15 },
    });
  } catch (err) {
    logLine("x", `camera/mic permission failed: ${err.message}`); stop(); return;
  }
  $("video").srcObject = state.stream;
  $("camtag").textContent = `${VIDEO_W}x${VIDEO_H} → ${VIDEO_FPS} fps JPEG`;

  // Prefer a 16 kHz context (browser resamples natively); fall back to the
  // device rate and let the worklet resample.
  let ctx;
  try {
    ctx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
    ctx.createMediaStreamSource(state.stream);
  } catch {
    if (ctx) ctx.close();
    ctx = new AudioContext({ latencyHint: "interactive" });
  }
  state.ctx = ctx;
  await ctx.audioWorklet.addModule("/web/capture-worklet.js");
  const src = ctx.createMediaStreamSource(state.stream);
  const node = new AudioWorkletNode(ctx, "capture-processor");
  node.port.onmessage = (e) => { send(frame(KIND_AUDIO, state.audioSeq++, e.data)); };
  src.connect(node);
  state.node = node;
  logLine("e", `audio context at ${ctx.sampleRate} Hz → 16 kHz frames of 20 ms`);

  // Agent voice: separate context at the device rate; the worklet resamples from the TTS rate.
  state.playCtx = new AudioContext({ latencyHint: "interactive" });
  await state.playCtx.audioWorklet.addModule("/web/playback-worklet.js");
  state.play = new AudioWorkletNode(state.playCtx, "playback-processor", { outputChannelCount: [1] });
  state.play.connect(state.playCtx.destination);
  state.play.port.onmessage = (e) => {
    const m = e.data;
    send(JSON.stringify({ type: "playback", turn_id: m.turn, event: m.event, t: performance.now(),
                          output_latency_ms: 1000 * ((state.playCtx.outputLatency || 0) + (state.playCtx.baseLatency || 0)) }));
    if (m.event === "start") logLine("e", `turn ${m.turn}: agent audio playing`);
    if (m.event === "flushed" && m.had) logLine("x", `turn ${m.turn}: playback flushed (interrupted)`);
  };
  logLine("e", `playback at ${state.playCtx.sampleRate} Hz, output latency ~${(1000 * ((state.playCtx.outputLatency || 0) + (state.playCtx.baseLatency || 0))).toFixed(0)} ms`);

  connect();
  startVideo();
  state.pingTimer = setInterval(() => {
    const id = ++state.pingId; state.pings.set(id, performance.now());
    send(JSON.stringify({ type: "ping", id, t: performance.now(), rtt: state.rtt }));
    if (state.pings.size > 10) state.pings.clear();
  }, 2000);
}

function startVideo() {
  const video = $("video");
  const canvas = document.createElement("canvas");
  canvas.width = VIDEO_W; canvas.height = VIDEO_H;
  const g = canvas.getContext("2d");
  let busy = false;
  state.videoTimer = setInterval(() => {
    if (busy || video.readyState < 2) return;
    const ws = state.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || ws.bufferedAmount > MAX_BUFFERED) return;
    busy = true;
    g.drawImage(video, 0, 0, VIDEO_W, VIDEO_H);
    canvas.toBlob(async (blob) => {
      busy = false;
      if (!blob) return;
      if (send(frame(KIND_VIDEO, state.videoSeq++, await blob.arrayBuffer()))) {
        state.videoSentWindow.push(performance.now());
      }
    }, "image/jpeg", JPEG_Q);
  }, 1000 / VIDEO_FPS);
}

function stop() {
  state.running = false;
  clearInterval(state.videoTimer); clearInterval(state.pingTimer);
  if (state.ws) state.ws.close(1000, "stopped");
  if (state.ctx) state.ctx.close();
  if (state.playCtx) state.playCtx.close();
  state.play = null;
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  $("video").srcObject = null; $("camtag").textContent = "camera off";
  $("start").hidden = false; $("stop").hidden = true;
  setBadge("", "idle"); setConn("offline", "");
}

// ---------------------------------------------------------------- HUD
function setConn(text, cls) { const el = $("conn"); el.textContent = text; el.className = `pill ${cls}`; }
function setBadge(cls, info) {
  const b = $("badge");
  b.className = `badge ${cls}`;
  b.textContent = { speech: "SPEAKING", paused: "PAUSE", pending: "PENDING", "": "LISTENING" }[cls] ?? "LISTENING";
  $("stateinfo").textContent = info || "";
}
function updateLevel(m) {
  $("probfill").style.width = `${Math.round(m.prob * 100)}%`;
  $("prob").textContent = m.prob.toFixed(2);
  $("db").textContent = m.rms_db.toFixed(0);
  if (m.state === "pending") setBadge("pending", "confirming");
}
function updateStats(m) {
  const now = performance.now();
  state.videoSentWindow = state.videoSentWindow.filter((t) => now - t < 1000);
  $("k-audio").textContent = m.audio_frames;
  $("k-gaps").textContent = m.audio_gap_frames;
  state.videoAccepted = state.videoAccepted ?? { n: m.video_frames, t: now };
  const acc = m.video_frames - state.videoAccepted.n; state.videoAccepted = { n: m.video_frames, t: now };
  $("k-video").textContent = `${state.videoSentWindow.length} / ${acc}`;
  $("k-vad").textContent = `${m.vad_ms_per_window} ms`;
  const drops = Object.values(m.bus.subscriptions).reduce((a, s) => a + s.dropped, 0) + m.out_dropped;
  $("k-drops").textContent = drops;
  if (m.vision) {
    const v = m.vision, n = v.frames_analysed, k = v.keyframes;
    const saved = n ? (100 * (1 - k / n)).toFixed(1) : "0";
    $("vsum").textContent = `${n} frames analysed · ${k} sent · ${saved}% saved · ${v.transients_rejected} transients rejected · ${v.analysis_ms} ms/frame`;
    const vs = $("vstate"); vs.textContent = v.state; vs.className = `vstate ${v.state}`;
  }
}
function onAudio(buf) {
  const dv = new DataView(buf);
  if (dv.getUint8(0) !== 17 || !state.play) return;
  const flags = dv.getUint8(1), turn = dv.getUint32(8, true), sr = dv.getUint32(12, true);
  const pcm = new Int16Array(buf, 16);
  const f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  state.play.port.postMessage({ type: "chunk", turn, sr, data: f, last: (flags & 1) === 1 }, [f.buffer]);
}
function chatMsg(cls, text, tag) {
  const el = document.createElement("div");
  el.className = `msg ${cls}`;
  el.textContent = text;
  if (tag) { const t = document.createElement("span"); t.className = "tag"; t.textContent = tag; el.appendChild(t); }
  $("chat").appendChild(el); $("chat").scrollTop = 1e9;
  return el;
}
function addUser(m) {
  if (!m.text) return;
  chatMsg("user", m.text, `turn ${m.turn_id} · ${m.completeness}`);
}
function addAgentDelta(m) {
  let el = state.agentMsgs.get(m.turn_id);
  if (!el) { el = chatMsg("agent", ""); el.dataset.text = ""; state.agentMsgs.set(m.turn_id, el); }
  el.dataset.text += m.text; el.firstChild ? (el.firstChild.textContent = el.dataset.text) : (el.textContent = el.dataset.text);
}
function markCancelled(tid, reason) {
  const el = state.agentMsgs.get(tid);
  if (el) { el.classList.add("cancelled"); el.title = reason; }
  logLine("x", `turn ${tid} stopped: ${reason}`);
}
const STAGES = [["vad_endpoint", "end of speech → VAD", "#a78bfa"], ["asr", "speech recognition", "#60a5fa"],
  ["llm_ttft", "LLM first token", "#f5b544"], ["first_phrase", "first phrase", "#fb923c"],
  ["tts_first", "TTS first phrase", "#5eead4"], ["wait_commit_or_send", "commit gate + send", "#94a3b8"]];
function showTrace(m) {
  if (m.ttfab_ms == null || m.cancelled) return;
  const el = state.agentMsgs.get(m.turn_id);
  if (el && !el.querySelector(".tag")) {
    const t = document.createElement("span"); t.className = "tag";
    t.textContent = `${m.path} path · ${m.path_reason}`; el.appendChild(t);
  }
  if (state.lastTraced === m.turn_id && m.mouth_to_ear_ms == null) return;
  if (state.lastTraced !== m.turn_id) { state.ttfabs.push(m.ttfab_ms); state.lastTraced = m.turn_id; }
  const v = m.ttfab_ms;
  $("ttfab").textContent = `${v.toFixed(0)} ms`; $("ttfab").className = `ttfab ${v < 500 ? "good" : "bad"}`;
  const model = (m.llm_backend || "").replace("groq:", "").split("/").pop();
  $("ttfab-sub").textContent = `turn ${m.turn_id} · ${m.path} path` + (model ? ` · ${model}` : "") + (m.mouth_to_ear_ms != null ? ` · audible at ${m.mouth_to_ear_ms.toFixed(0)} ms` : "");
  const rel = m.since_end_ms, scale = Math.max(600, v * 1.1);
  const starts = { vad_endpoint: 0, asr: rel.asr_start, llm_ttft: rel.llm_request, first_phrase: rel.llm_first,
                   tts_first: rel.tts1_start, wait_commit_or_send: rel.tts1 };
  $("bars").innerHTML = "";
  for (const [k, label, color] of STAGES) {
    const d = m.stages_ms[k]; if (d == null) continue;
    const row = document.createElement("div"); row.className = "bar";
    row.innerHTML = `<span>${label}</span><div class="track"><div class="seg"></div><div class="limit"></div></div><span>${d.toFixed(0)} ms</span>`;
    const seg = row.querySelector(".seg");
    seg.style.left = `${(100 * (starts[k] || 0)) / scale}%`; seg.style.width = `${Math.max(0.5, (100 * d) / scale)}%`; seg.style.background = color;
    row.querySelector(".limit").style.left = `${(100 * 500) / scale}%`;
    $("bars").appendChild(row);
  }
  const xs = [...state.ttfabs].sort((a, b) => a - b), q = (p) => xs[Math.min(xs.length - 1, Math.floor(p * xs.length))];
  $("dist").textContent = `${xs.length} turns · p50 ${q(0.5).toFixed(0)} ms · p90 ${q(0.9).toFixed(0)} ms · under 500 ms: ${xs.filter((x) => x < 500).length}/${xs.length}`;
}
function addKeyframe(m) {
  const strip = $("strip");
  const el = document.createElement("div");
  el.className = "kf"; el.dataset.id = m.id;
  el.innerHTML = `<img alt=""><span class="r ${m.reason}"></span><div class="meta"></div>`;
  el.querySelector("img").src = `data:image/jpeg;base64,${m.thumb}`;
  el.querySelector(".r").textContent = `#${m.id} ${m.reason}`;
  el.querySelector(".meta").textContent = `change ${m.d_key} · sharp ${Math.round(m.sharp)}`;
  strip.prepend(el);
  while (strip.childElementCount > 12) strip.lastChild.remove();
  state.currentKf = m.id; setCurrentKeyframe(m.id); renderScene();
  logLine("e", `keyframe #${m.id} (${m.reason}) after ${m.frames_seen} frames analysed, ${(m.bytes / 1024).toFixed(0)} KB for the VLM`);
}
function setCurrentKeyframe(id) {
  document.querySelectorAll(".kf").forEach((k) => k.classList.toggle("current", Number(k.dataset.id) === id));
}
function renderScene() {
  const d = state.descriptions.get(state.currentKf);
  const fresh = $("fresh");
  if (d) {
    $("scene").textContent = d.text;
    fresh.className = "fresh ok"; fresh.textContent = `fresh · keyframe #${d.keyframe_id} · ${d.backend} ${d.latency_ms.toFixed(0)} ms`;
  } else if (state.currentKf) {
    fresh.className = "fresh pending"; fresh.textContent = `describing keyframe #${state.currentKf}… (a question now would take the image path)`;
  }
}
function logLine(cls, text) {
  const el = $("log");
  const t = (performance.now() / 1000).toFixed(2).padStart(8, " ");
  const line = document.createElement("div");
  line.innerHTML = `<span class="t">${t}s</span>  <span class="${cls}"></span>`;
  line.lastChild.textContent = text;
  el.appendChild(line);
  while (el.childElementCount > 400) el.firstChild.remove();
  el.scrollTop = el.scrollHeight;
}

$("mark-on").style.left = `${state.thresholds.on * 100}%`;
$("mark-off").style.left = `${state.thresholds.off * 100}%`;
$("start").onclick = start;
$("stop").onclick = stop;
window.saccade = state;   // for debugging and automated tests
