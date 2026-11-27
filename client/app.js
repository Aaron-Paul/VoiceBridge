// VoiceBridge client: mic → PCM16 @ 16 kHz → WebSocket → caption renderer.
// Captions key on server-assigned `id`: interim frames get overwritten by
// the final frame with the same id, so corrections don't flicker.
//
// Protocol:
//   client → server (text): {"type":"config", "src_lang": "en"|null, "tgt_lang":"eng_Latn"}
//     sent on every WS open and on every picker change.
//   client → server (binary): raw Int16 PCM @ 16 kHz mono, 20 ms per frame boundary
//     (we batch into ~100 ms sends; server slices to frame boundaries).
//   server → client (text): CaptionFrame or StatusFrame JSON.

(() => {
  const els = {
    start: document.getElementById("start"),
    stop: document.getElementById("stop"),
    src: document.getElementById("src-lang"),
    tgt: document.getElementById("tgt-lang"),
    premium: document.getElementById("premium"),
    premiumNote: document.getElementById("premium-note"),
    status: document.getElementById("status"),
    captions: document.getElementById("captions"),
    metrics: document.getElementById("metrics"),
  };

  const SAMPLE_RATE = 16000;
  const FLUSH_MS = 100;
  const RECONNECT_BACKOFF_MS = [500, 1000, 2000, 4000, 5000];

  const state = {
    ws: null,
    audioCtx: null,
    sourceNode: null,
    workletNode: null,
    stream: null,
    captionById: new Map(),
    captionOrder: [],
    maxOnScreen: 50,
    sendBuf: [],
    sendTimer: null,
    reconnectAttempt: 0,
    reconnectTimer: null,
    desired: false,          // user clicked Start and hasn't clicked Stop
  };

  function setStatus(msg, cls = "") {
    els.status.textContent = msg;
    els.status.className = "status " + cls;
  }

  function currentConfig() {
    return {
      type: "config",
      src_lang: els.src.value || null,
      tgt_lang: els.tgt.value,
    };
  }

  function renderCaption(frame) {
    let node = state.captionById.get(frame.id);
    if (!node) {
      node = document.createElement("div");
      node.className = "cap interim";
      node.innerHTML =
        '<div class="src"></div><div class="tgt"></div><div class="meta"></div>';
      els.captions.appendChild(node);
      state.captionById.set(frame.id, node);
      state.captionOrder.push(frame.id);
      while (state.captionOrder.length > state.maxOnScreen) {
        const oldId = state.captionOrder.shift();
        const old = state.captionById.get(oldId);
        if (old && old.parentNode) old.parentNode.removeChild(old);
        state.captionById.delete(oldId);
      }
    }
    const isFinal = frame.state === "final";
    node.classList.toggle("final", isFinal);
    node.classList.toggle("interim", !isFinal);
    node.querySelector(".src").textContent = frame.src_text || "";
    node.querySelector(".tgt").textContent = frame.tgt_text || "";
    const meta = [];
    if (frame.src_lang) meta.push(`src: ${frame.src_lang}`);
    if (frame.tgt_lang) meta.push(`→ ${frame.tgt_lang}`);
    if (frame.device) meta.push(frame.device);
    if (isFinal) meta.push("final");
    node.querySelector(".meta").textContent = meta.join(" · ");
    node.scrollIntoView({ behavior: "smooth", block: "end" });
  }

  function floatToPcm16Resample(float32, inRate) {
    if (inRate === SAMPLE_RATE) {
      const out = new Int16Array(float32.length);
      for (let i = 0; i < float32.length; i++) {
        const s = Math.max(-1, Math.min(1, float32[i]));
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return out;
    }
    const ratio = inRate / SAMPLE_RATE;
    const outLen = Math.floor(float32.length / ratio);
    const out = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const src = i * ratio;
      const i0 = Math.floor(src);
      const i1 = Math.min(i0 + 1, float32.length - 1);
      const w = src - i0;
      const v = float32[i0] * (1 - w) + float32[i1] * w;
      const s = Math.max(-1, Math.min(1, v));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  function queueAudio(int16) {
    state.sendBuf.push(int16);
    if (state.sendTimer) return;
    state.sendTimer = setTimeout(flush, FLUSH_MS);
  }

  function flush() {
    state.sendTimer = null;
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
      state.sendBuf.length = 0;
      return;
    }
    const total = state.sendBuf.reduce((n, a) => n + a.length, 0);
    if (!total) return;
    const merged = new Int16Array(total);
    let off = 0;
    for (const a of state.sendBuf) { merged.set(a, off); off += a.length; }
    state.sendBuf.length = 0;
    state.ws.send(merged.buffer);
  }

  function openWebSocket() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      state.reconnectAttempt = 0;
      ws.send(JSON.stringify(currentConfig()));
      setStatus("Listening…");
    };
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.type === "caption") renderCaption(data);
        else if (data.type === "status") {
          setStatus(data.message, data.level === "error" ? "error" : "");
        }
      } catch {}
    };
    ws.onerror = () => setStatus("WebSocket error.", "error");
    ws.onclose = () => {
      state.ws = null;
      if (!state.desired) {
        setStatus("Stopped.");
        return;
      }
      const delay = RECONNECT_BACKOFF_MS[
        Math.min(state.reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)
      ];
      setStatus(`Disconnected. Reconnecting in ${Math.round(delay / 1000)} s…`);
      state.reconnectAttempt++;
      state.reconnectTimer = setTimeout(openWebSocket, delay);
    };
    state.ws = ws;
  }

  async function start() {
    if (state.desired) return;
    state.desired = true;
    els.start.disabled = true;
    setStatus("Requesting microphone…");
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
    } catch {
      setStatus("Microphone permission denied.", "error");
      state.desired = false;
      els.start.disabled = false;
      return;
    }

    state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    state.sourceNode = state.audioCtx.createMediaStreamSource(state.stream);
    const proc = state.audioCtx.createScriptProcessor(2048, 1, 1);
    state.workletNode = proc;
    proc.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      queueAudio(floatToPcm16Resample(input, state.audioCtx.sampleRate));
    };
    state.sourceNode.connect(proc);
    proc.connect(state.audioCtx.destination);

    els.stop.disabled = false;
    openWebSocket();
  }

  function stop() {
    state.desired = false;
    if (state.reconnectTimer) { clearTimeout(state.reconnectTimer); state.reconnectTimer = null; }
    if (state.sendTimer) { clearTimeout(state.sendTimer); state.sendTimer = null; }
    try { state.workletNode?.disconnect(); } catch {}
    try { state.sourceNode?.disconnect(); } catch {}
    try { state.audioCtx?.close(); } catch {}
    state.stream?.getTracks().forEach((t) => t.stop());
    state.workletNode = state.sourceNode = state.audioCtx = state.stream = null;
    try { state.ws?.close(); } catch {}
    state.ws = null;
    setStatus("Stopped.");
    els.start.disabled = false;
    els.stop.disabled = true;
  }

  function onPickerChange() {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(currentConfig()));
    }
  }

  async function pollMetrics() {
    try {
      const r = await fetch("/metrics");
      if (!r.ok) return;
      const m = await r.json();
      els.metrics.textContent =
        `device: ${m.device} · ASR p50 ${m.asr_latency_ms_p50.toFixed(0)}ms · ` +
        `MT p50 ${m.mt_latency_ms_p50.toFixed(0)}ms · ${m.segments_total} segments`;
      els.premium.disabled = !m.premium_enabled;
      els.premiumNote.textContent = m.premium_enabled ? "" : "(no API key set)";
    } catch {}
  }

  els.start.addEventListener("click", start);
  els.stop.addEventListener("click", stop);
  els.src.addEventListener("change", onPickerChange);
  els.tgt.addEventListener("change", onPickerChange);
  setInterval(pollMetrics, 2000);
  pollMetrics();
})();
