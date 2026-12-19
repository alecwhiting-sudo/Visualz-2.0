/*
 * app.js — the browser app: load a track, analyse it, play the visualiser in
 * sync with the music, tweak settings, export a 1080x1920 30 fps video.
 *
 * Export has two paths:
 *   1. Frame-exact (WebCodecs): every frame is rendered at full size and
 *      encoded to H.264 + AAC MP4, faster or slower than real time but never
 *      dropping a frame. Used when the browser can encode both.
 *   2. Real-time recording (MediaRecorder): plays the track and records the
 *      canvas. Fallback for browsers without WebCodecs.
 */
{
  "use strict";
  const FPS = 30;
  const V = window.Visualisers.gravityHarp;
  const $ = id => document.getElementById(id);
  const canvas = $("stage");
  const EXPORT_PRESETS = { high: { label: "High", bitrate: 12e6 }, share: { label: "Share", bitrate: 6e6 } };

  let R;
  try { R = new Core.Renderer(canvas); }
  catch (e) { $("fatal").hidden = false; $("fatal").textContent = "Sorry, this browser can't run the visualiser: " + e.message; throw e; }

  const settings = {};
  for (const [k] of V.CONTROLS) settings[k] = V.CONFIG[k];

  const S = {
    F: Analyse.silentFeatures(), scene: null, frame: 0,
    audio: null, ctx: null, src: null, playing: false, startedAt: 0, offset: 0,
    trackName: "", busy: false, cancel: false,
  };
  S.scene = new V.Scene(S.F, settings);

  // ---------- preview quality ----------
  const small = Math.min(screen.width, screen.height) < 700;
  $("quality").value = small ? "0.5" : "1";
  R.setScale(+$("quality").value);
  $("quality").addEventListener("change", () => { R.setScale(+$("quality").value); R.clear(); });

  // ---------- settings sliders ----------
  $("sliders").innerHTML = V.CONTROLS.map(([k, label, min, max, step]) =>
    `<label class="slider"><span>${label}<output id="o-${k}"></output></span>
      <input type="range" id="s-${k}" min="${min}" max="${max}" step="${step}" value="${V.CONFIG[k]}"></label>`).join("");
  const fmt = v => (Math.abs(v) >= 10 ? Math.round(v) : (+v).toFixed(2));
  for (const [k] of V.CONTROLS) {
    const inp = $("s-" + k), out = $("o-" + k);
    const apply = () => { settings[k] = +inp.value; S.scene.C[k] = +inp.value; out.textContent = fmt(inp.value); S.needDraw = true; };
    inp.addEventListener("input", apply); apply();
  }
  $("reset").addEventListener("click", () => {
    for (const [k] of V.CONTROLS) { const inp = $("s-" + k); inp.value = V.CONFIG[k]; inp.dispatchEvent(new Event("input", { bubbles: true })); }
  });

  // ---------- helpers ----------
  const tfmt = s => { s = Math.max(0, s); return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };
  const yieldUI = () => new Promise(r => setTimeout(r, 0));
  function overlay(title, frac, note) {
    const o = $("overlay");
    if (title === null) { o.hidden = true; return; }
    o.hidden = false; $("ov-title").textContent = title;
    $("ov-bar").style.width = Math.round((frac || 0) * 100) + "%";
    $("ov-note").textContent = note || "";
  }
  function setBusy(b) {
    S.busy = b;
    for (const id of ["load", "play", "export", "scrub"]) $(id).disabled = b || (id !== "load" && !S.audio);
  }
  function audioCtx() {
    if (!S.ctx) S.ctx = new (window.AudioContext || window.webkitAudioContext)();
    return S.ctx;
  }

  // ---------- loading ----------
  async function loadFile(file) {
    if (!file || S.busy) return;
    stop();
    setBusy(true); S.cancel = false;
    try {
      overlay("Reading " + file.name, 0.01);
      const buf = await file.arrayBuffer();
      const ctx = audioCtx();
      const audio = await new Promise((res, rej) => ctx.decodeAudioData(buf, res, rej));
      const F = await Analyse.analyse(audio, { fps: FPS, onProgress: (f, what) => overlay(what + "…", f, file.name) });
      S.audio = audio; S.F = F; S.trackName = file.name.replace(/\.[^.]+$/, "");
      $("track").textContent = S.trackName;
      $("stats").textContent = `${tfmt(F.duration)} · ${F.kick_hits.length} kicks · ${F.snare_hits.length} snares · ${F.section_bounds.length} sections`;
      $("empty").hidden = true;
      S.offset = 0; resetScene(); R.clear();
      overlay(null);
      setBusy(false);
      updateTime();
    } catch (e) {
      console.error(e);
      overlay(null); setBusy(false);
      toast("Couldn't read that file. Try an MP3 or WAV.");
    }
  }
  $("file").addEventListener("change", e => { loadFile(e.target.files[0]); e.target.value = ""; });
  $("load").addEventListener("click", () => $("file").click());
  $("empty-load").addEventListener("click", () => $("file").click());
  for (const ev of ["dragover", "dragenter"]) document.addEventListener(ev, e => { e.preventDefault(); document.body.classList.add("drag"); });
  for (const ev of ["dragleave", "drop"]) document.addEventListener(ev, e => { e.preventDefault(); document.body.classList.remove("drag"); });
  document.addEventListener("drop", e => loadFile(e.dataTransfer.files[0]));

  function resetScene() { S.scene = new V.Scene(S.F, settings); S.frame = 0; }

  // ---------- playback ----------
  function nowSec() { return S.playing ? S.ctx.currentTime - S.startedAt : S.offset; }
  async function play() {
    if (!S.audio || S.busy) return;
    const ctx = audioCtx(); await ctx.resume();
    if (S.offset >= S.F.duration - 0.05) S.offset = 0;
    await catchUp(Math.floor(S.offset * FPS));
    const src = ctx.createBufferSource(); src.buffer = S.audio; src.connect(ctx.destination);
    src.onended = () => { if (S.src === src) { S.offset = nowSec(); S.playing = false; S.src = null; syncButtons(); } };
    S.startedAt = ctx.currentTime - S.offset; src.start(0, S.offset);
    S.src = src; S.playing = true; syncButtons();
  }
  function stop() {
    if (!S.playing) return;
    S.offset = nowSec(); S.playing = false;
    const s = S.src; S.src = null; try { s.stop(); } catch (e) {}
    syncButtons();
  }
  function syncButtons() { $("play").textContent = S.playing ? "Pause" : "Play"; $("play").setAttribute("aria-pressed", S.playing); }
  $("play").addEventListener("click", () => S.playing ? stop() : play());
  document.addEventListener("keydown", e => {
    if (e.code === "Space" && !/INPUT|SELECT|BUTTON/.test(document.activeElement.tagName)) { e.preventDefault(); S.playing ? stop() : play(); }
  });

  // The simulation can only run forwards, so seeking back replays from frame 0
  // without drawing (the physics is cheap; the drawing is what costs).
  async function catchUp(target) {
    if (target < S.frame - 1) resetScene();
    if (target - S.frame < 45) return;
    setBusy(true);
    const t0 = performance.now();
    while (S.frame < target - 12) {
      S.scene.step(S.frame++);
      if (S.frame % 30 === 0) {
        if (performance.now() - t0 > 250) overlay("Catching up", S.frame / target, tfmt(S.frame / FPS) + " of " + tfmt(target / FPS));
        await yieldUI();
      }
    }
    R.clear();
    while (S.frame < target) { S.scene.step(S.frame); S.scene.draw(S.frame, R); S.frame++; }
    overlay(null); setBusy(false);
  }
  $("scrub").addEventListener("input", () => { if (!S.audio) return; S.offset = +$("scrub").value * S.F.duration; updateTime(); });
  $("scrub").addEventListener("pointerdown", () => { S.wasPlaying = S.playing; stop(); });
  $("scrub").addEventListener("change", async () => { if (!S.audio || S.busy) return;
    S.offset = +$("scrub").value * S.F.duration;
    await catchUp(Math.floor(S.offset * FPS));
    if (S.wasPlaying) play(); else S.needDraw = true;
  });

  function updateTime() {
    const t = S.audio ? nowSec() : 0, d = S.audio ? S.F.duration : 0;
    $("time").textContent = tfmt(t) + " / " + tfmt(d);
    if (document.activeElement !== $("scrub")) $("scrub").value = d ? t / d : 0;
  }

  // ---------- main loop ----------
  let idleT0 = performance.now();
  function tick() {
    requestAnimationFrame(tick);
    if (S.exporting) return;
    let target;
    if (!S.audio) target = Math.floor((performance.now() - idleT0) / 1000 * FPS);
    else if (S.playing) target = Math.min(S.F.nframes - 1, Math.floor(nowSec() * FPS));
    else if (S.busy) return;
    else { if (!S.needDraw && S.frame > 0) return; target = Math.max(S.frame, 1); S.needDraw = false; }
    if (target < S.frame) return;
    if (target - S.frame > 20) { while (S.frame < target - 3) S.scene.step(S.frame++); }   // fell behind: skip drawing
    let drew = false;
    while (S.frame <= target && S.frame < S.F.nframes) { S.scene.step(S.frame); S.scene.draw(S.frame, R); S.frame++; drew = true; }
    if (drew) S.scene.compose(S.frame - 1, R);
    updateTime();
  }
  requestAnimationFrame(tick);

  // ---------- export ----------
  const sel = $("preset");
  sel.innerHTML = Object.entries(EXPORT_PRESETS).map(([k, p]) => `<option value="${k}">${p.label} · ${p.bitrate / 1e6} Mbps</option>`).join("");

  async function pickVideoCodec(bitrate) {
    if (!window.VideoEncoder) return null;
    for (const codec of ["avc1.640028", "avc1.4d0028", "avc1.42e028"]) {
      const cfg = { codec, width: Core.W, height: Core.H, bitrate, framerate: FPS, avc: { format: "avc" } };
      try { if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg; } catch (e) {}
    }
    return null;
  }
  // AAC is what Reels/TikTok/Shorts expect; Opus (48 kHz) when the browser has no AAC encoder
  async function pickAudioCodec(buf) {
    if (!window.AudioEncoder) return null;
    const ch = Math.min(2, buf.numberOfChannels);
    for (const [codec, mux, sampleRate] of [["mp4a.40.2", "aac", buf.sampleRate], ["opus", "opus", 48000]]) {
      const cfg = { codec, sampleRate, numberOfChannels: ch, bitrate: 192000 };
      try { if ((await AudioEncoder.isConfigSupported(cfg)).supported) return Object.assign(cfg, { mux }); } catch (e) {}
    }
    return null;
  }
  async function resample(buf, rate, ch) {
    if (buf.sampleRate === rate && buf.numberOfChannels === ch) return buf;
    const off = new OfflineAudioContext(ch, Math.ceil(buf.duration * rate), rate);
    const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
    return off.startRendering();
  }

  $("export").addEventListener("click", async () => {
    if (!S.audio || S.busy) return;
    stop(); setBusy(true); S.cancel = false; S.exporting = true;
    const preset = EXPORT_PRESETS[sel.value], prevScale = R.scale;
    let result = null;
    try {
      const vcfg = await pickVideoCodec(preset.bitrate), acfg = vcfg && await pickAudioCodec(S.audio);
      R.setScale(1);
      result = vcfg && acfg ? await exportFrames(vcfg, acfg) : await exportRealtime(preset.bitrate);
    } catch (e) {
      console.error(e); toast("Export failed: " + (e.message || e));
    }
    R.setScale(prevScale); R.clear();
    S.exporting = false; overlay(null); setBusy(false);
    resetScene(); S.offset = 0; S.needDraw = true; updateTime();
    if (result) showResult(result);
  });
  $("ov-cancel").addEventListener("click", () => { S.cancel = true; });

  async function exportFrames(vcfg, acfg) {
    const F = S.F, n = F.nframes, scene = new V.Scene(F, settings);
    const muxer = new Mp4Muxer.Muxer({
      target: new Mp4Muxer.ArrayBufferTarget(),
      video: { codec: "avc", width: Core.W, height: Core.H, frameRate: FPS },
      audio: { codec: acfg.mux, sampleRate: acfg.sampleRate, numberOfChannels: acfg.numberOfChannels },
      fastStart: "in-memory",
    });
    let err = null;
    const venc = new VideoEncoder({ output: (c, m) => muxer.addVideoChunk(c, m), error: e => err = e });
    venc.configure(vcfg);
    const t0 = performance.now();
    R.clear();
    for (let i = 0; i < n; i++) {
      if (S.cancel || err) break;
      scene.step(i); scene.draw(i, R); scene.compose(i, R);
      const vf = new VideoFrame(canvas, { timestamp: Math.round(i * 1e6 / FPS), duration: Math.round(1e6 / FPS) });
      venc.encode(vf, { keyFrame: i % 60 === 0 }); vf.close();
      while (venc.encodeQueueSize > 4) await new Promise(r => setTimeout(r, 1));
      if (i % 10 === 0) {
        const el = (performance.now() - t0) / 1000, left = el / (i + 1) * (n - i - 1);
        overlay("Rendering video", (i + 1) / n, `${tfmt(i / FPS)} of ${tfmt(F.duration)} · about ${tfmt(left)} left`);
        await yieldUI();
      }
    }
    await venc.flush(); venc.close();
    if (err) throw err;
    if (S.cancel) return null;

    overlay("Adding the audio", 1, "");
    const aenc = new AudioEncoder({ output: (c, m) => muxer.addAudioChunk(c, m), error: e => err = e });
    const { mux, ...encCfg } = acfg;
    aenc.configure(encCfg);
    const buf = await resample(S.audio, acfg.sampleRate, acfg.numberOfChannels), ch = acfg.numberOfChannels, sr = buf.sampleRate;
    const total = Math.min(buf.length, Math.round(n / FPS * sr)), CH = 1024;
    const chans = Array.from({ length: ch }, (_, c) => buf.getChannelData(c));
    for (let s = 0; s < total; s += CH) {
      const len = Math.min(CH, total - s), data = new Float32Array(len * ch);
      for (let c = 0; c < ch; c++) data.set(chans[c].subarray(s, s + len), c * len);
      const ad = new AudioData({ format: "f32-planar", sampleRate: sr, numberOfFrames: len, numberOfChannels: ch, timestamp: Math.round(s * 1e6 / sr), data });
      aenc.encode(ad); ad.close();
      if (aenc.encodeQueueSize > 20) await new Promise(r => setTimeout(r, 1));
    }
    await aenc.flush(); aenc.close();
    if (err) throw err;
    muxer.finalize();
    return { blob: new Blob([muxer.target.buffer], { type: "video/mp4" }), ext: "mp4", audio: mux === "aac" ? "AAC" : "Opus" };
  }

  async function exportRealtime(bitrate) {
    if (!window.MediaRecorder || !canvas.captureStream) throw new Error("this browser can't record video");
    const types = ["video/mp4;codecs=avc1.640028,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm"];
    const mime = types.find(t => MediaRecorder.isTypeSupported(t)) || "";
    const ctx = audioCtx(); await ctx.resume();
    const dest = ctx.createMediaStreamDestination();
    const stream = new MediaStream([...canvas.captureStream(FPS).getVideoTracks(), ...dest.stream.getAudioTracks()]);
    const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: bitrate, audioBitsPerSecond: 192000 });
    const parts = []; rec.ondataavailable = e => e.data.size && parts.push(e.data);
    const done = new Promise(r => rec.onstop = r);
    const scene = new V.Scene(S.F, settings); R.clear();
    const src = ctx.createBufferSource(); src.buffer = S.audio; src.connect(dest); src.connect(ctx.destination);
    rec.start(1000);
    const t0 = ctx.currentTime + 0.1; src.start(t0);
    let f = 0;
    await new Promise(resolve => {
      const loop = () => {
        const t = ctx.currentTime - t0;
        if (S.cancel || f >= S.F.nframes) return resolve();
        const target = Math.min(S.F.nframes - 1, Math.floor(Math.max(0, t) * FPS));
        let drew = false;
        while (f <= target) { scene.step(f); scene.draw(f, R); f++; drew = true; }
        if (drew) scene.compose(f - 1, R);
        overlay("Recording in real time", f / S.F.nframes, `${tfmt(t)} of ${tfmt(S.F.duration)} · keep this tab open`);
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    });
    try { src.stop(); } catch (e) {}
    rec.stop(); await done;
    if (S.cancel) return null;
    const type = mime.split(";")[0] || "video/webm";
    return { blob: new Blob(parts, { type }), ext: type.includes("mp4") ? "mp4" : "webm", realtime: true };
  }

  // ---------- result + saving ----------
  let lastURL = null;
  function showResult(r) {
    if (lastURL) URL.revokeObjectURL(lastURL);
    lastURL = URL.createObjectURL(r.blob);
    S.result = r;
    $("result-video").src = lastURL;
    $("result-size").textContent = `${(r.blob.size / 1048576).toFixed(1)} MB · ${r.ext.toUpperCase()} · 1080×1920 · 30 fps` +
      (r.audio ? ` · ${r.audio} audio` : "") + (r.realtime ? " · recorded in real time, so frames may drop on slow devices" : "");
    $("result").hidden = false;
  }
  $("result-close").addEventListener("click", () => { $("result").hidden = true; $("result-video").pause(); });
  const downloadsP = window.claude && window.claude.use ? window.claude.use("downloads").catch(() => null) : Promise.resolve(undefined);
  $("save").addEventListener("click", async () => {
    const r = S.result; if (!r) return;
    const filename = `${(S.trackName || "visualz").replace(/[^\w\- ]+/g, "").trim() || "visualz"} - ${V.name}.${r.ext}`;
    const dl = await downloadsP;
    if (dl) {
      try { await dl.save({ filename, data: r.blob }); toast("Saved " + filename); }
      catch (e) { if (e && e.code !== "declined") toast("Couldn't save: " + (e.message || e.code)); }
    } else if (dl === null) {
      toast("Saving isn't available in this view. Open the app in a browser to save.");
    } else {
      const a = document.createElement("a"); a.href = lastURL; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
    }
  });

  let toastTimer;
  function toast(msg) {
    const t = $("toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.hidden = true, 5000);
  }

  setBusy(false);
  window.__app = S; window.__R = R;   // handy for debugging
}
