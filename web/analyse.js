/*
 * analyse.js — turn an audio file into per-video-frame feature curves, in the
 * browser. A port of analyse.py (librosa) with plain JavaScript DSP.
 *
 * Every feature is sampled once per video frame and normalised to 0..1, so a
 * visualiser never has to think about audio. Same names as analyse.py:
 *   sub, bass, lowmid, mid, presence, air   band energies (smoothed)
 *   kick, snare, hat                        onset envelopes (spiky, decay)
 *   kick_hits / kick_hit_strength (etc.)    frame indices of hits + strengths
 *   chroma (N x 12)                         pitch-class strengths
 *   tonal, harmonic, rms, centroid          timbre and loudness
 *   section, section_energy_table, energy_slow   song structure
 *
 * Differences from the Python reference (kept simple on purpose):
 *   - chroma comes from the STFT, not a constant-Q transform
 *   - no harmonic/percussive separation; onset flux on the full spectrum
 *   - sections from Ward clustering of 2 s blocks (as librosa), on
 *     band + chroma features instead of MFCC + chroma
 */
(function (global) {
  "use strict";

  const SR = 22050, NFFT = 2048, HOP = 512, NB = NFFT / 2 + 1;

  // ---------- small helpers ----------
  function percentile(arr, p) {
    const a = Float64Array.from(arr).sort();
    const k = (a.length - 1) * p / 100, f = Math.floor(k), c = Math.min(a.length - 1, f + 1);
    return a[f] + (a[c] - a[f]) * (k - f);
  }
  function norm(x, lo = 5, hi = 99) {
    const l = percentile(x, lo), h = percentile(x, hi);
    const o = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) o[i] = Math.min(1, Math.max(0, (x[i] - l) / (h - l + 1e-9)));
    return o;
  }
  function attackRelease(x, attack = 0.6, release = 0.12) {
    const o = new Float32Array(x.length); let v = 0;
    for (let i = 0; i < x.length; i++) { const k = x[i] > v ? attack : release; v += (x[i] - v) * k; o[i] = v; }
    return o;
  }
  function uniform(x, size) {           // centred moving average, edges clamped
    const n = x.length, o = new Float32Array(n), h = Math.floor(size / 2);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = i - h; j < i - h + size; j++) s += x[Math.min(n - 1, Math.max(0, j))];
      o[i] = s / size;
    }
    return o;
  }
  // linear interpolation of an audio-rate curve onto video frames
  function toVideo(x, tAudio, tVideo) {
    const o = new Float32Array(tVideo.length); let j = 0;
    for (let i = 0; i < tVideo.length; i++) {
      const t = tVideo[i];
      while (j < tAudio.length - 2 && tAudio[j + 1] < t) j++;
      if (t <= tAudio[0]) o[i] = x[0];
      else if (t >= tAudio[tAudio.length - 1]) o[i] = x[x.length - 1];
      else { const f = (t - tAudio[j]) / (tAudio[j + 1] - tAudio[j]); o[i] = x[j] + (x[j + 1] - x[j]) * f; }
    }
    return o;
  }

  // in-place radix-2 FFT
  function makeFFT(n) {
    const rev = new Uint32Array(n), bits = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
    return function (re, im) {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let s = 0; s < n; s += size) for (let k = 0; k < half; k++) {
          const c = cos[k * step], si = sin[k * step], a = s + k, b = a + half;
          const tr = re[b] * c - im[b] * si, ti = re[b] * si + im[b] * c;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    };
  }

  // librosa.util.peak_pick
  function peakPick(x, preMax, postMax, preAvg, postAvg, delta, wait) {
    const out = []; let last = -Infinity;
    for (let n = 0; n < x.length; n++) {
      let mx = -Infinity;
      for (let j = Math.max(0, n - preMax); j <= Math.min(x.length - 1, n + postMax); j++) mx = Math.max(mx, x[j]);
      if (x[n] !== mx) continue;
      let s = 0, c = 0;
      for (let j = Math.max(0, n - preAvg); j <= Math.min(x.length - 1, n + postAvg); j++) { s += x[j]; c++; }
      if (x[n] >= s / c + delta && n - last > wait) { out.push(n); last = n; }
    }
    return out;
  }

  // Ward agglomerative clustering of a sequence with only neighbour merges
  function segment(blocks, k) {
    let segs = blocks.map((v, i) => ({ start: i, n: 1, m: Float64Array.from(v) }));
    while (segs.length > k) {
      let best = -1, bc = Infinity;
      for (let i = 0; i < segs.length - 1; i++) {
        const a = segs[i], b = segs[i + 1]; let d = 0;
        for (let j = 0; j < a.m.length; j++) { const e = a.m[j] - b.m[j]; d += e * e; }
        const cost = a.n * b.n / (a.n + b.n) * d;
        if (cost < bc) { bc = cost; best = i; }
      }
      const a = segs[best], b = segs[best + 1], n = a.n + b.n;
      for (let j = 0; j < a.m.length; j++) a.m[j] = (a.m[j] * a.n + b.m[j] * b.n) / n;
      a.n = n; segs.splice(best + 1, 1);
    }
    return segs.map(s => s.start);
  }

  const yieldUI = () => new Promise(r => setTimeout(r, 0));

  /**
   * analyse(audioBuffer, {fps, sections, onProgress}) -> features object
   * audioBuffer: a decoded Web Audio AudioBuffer (any sample rate/channels).
   */
  async function analyse(audioBuffer, opts = {}) {
    const fps = opts.fps || 30, nSec = opts.sections || 8, prog = opts.onProgress || (() => {});

    // 1. mono, 22.05 kHz
    prog(0.02, "Resampling");
    const len = Math.ceil(audioBuffer.duration * SR);
    const off = new OfflineAudioContext(1, len, SR);
    const src = off.createBufferSource(); src.buffer = audioBuffer; src.connect(off.destination); src.start();
    const y = (await off.startRendering()).getChannelData(0);
    const dur = y.length / SR, nframes = Math.ceil(dur * fps);

    // 2. one STFT pass: everything per audio frame
    const nA = 1 + Math.floor(y.length / HOP);
    const freqs = new Float64Array(NB); for (let b = 0; b < NB; b++) freqs[b] = b * SR / NFFT;
    const binsIn = (lo, hi) => { const r = []; for (let b = 0; b < NB; b++) if (freqs[b] >= lo && freqs[b] < hi) r.push(b); return r; };
    const BANDS = { sub: [20, 60], bass: [60, 160], lowmid: [160, 500], mid: [500, 2000], presence: [2000, 6000], air: [6000, 11000] };
    const bandBins = {}; for (const k in BANDS) bandBins[k] = binsIn(...BANDS[k]);
    const ONS = { kick: binsIn(30, 150), snare: binsIn(1500, 5000), hat: binsIn(7000, 11000) };
    const bandA = {}; for (const k in BANDS) bandA[k] = new Float32Array(nA);
    const onsA = {}; for (const k in ONS) onsA[k] = new Float32Array(nA);
    const prevDb = {}; for (const k in ONS) prevDb[k] = new Float32Array(ONS[k].length);
    const chromaA = Array.from({ length: 12 }, () => new Float32Array(nA));
    const flatA = new Float32Array(nA), rmsA = new Float32Array(nA), centA = new Float32Array(nA);
    // chroma: each bin 80 Hz .. 5 kHz spreads its energy over the two nearest pitch classes
    const chromaMap = [];
    for (let b = 0; b < NB; b++) {
      const f = freqs[b]; if (f < 80 || f > 5000) continue;
      const midi = 69 + 12 * Math.log2(f / 440), lo = Math.floor(midi), w = midi - lo;
      chromaMap.push([b, ((lo % 12) + 12) % 12, 1 - w], [b, (((lo + 1) % 12) + 12) % 12, w]);
    }
    const win = new Float64Array(NFFT); for (let i = 0; i < NFFT; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / NFFT);
    const fft = makeFFT(NFFT), re = new Float64Array(NFFT), im = new Float64Array(NFFT), mag = new Float64Array(NB);
    const DB_FLOOR = 1e-2;

    for (let t = 0; t < nA; t++) {
      const c = t * HOP - NFFT / 2;           // centred frames, zero padded
      let ss = 0;
      for (let i = 0; i < NFFT; i++) { const j = c + i; const v = j >= 0 && j < y.length ? y[j] : 0; re[i] = v * win[i]; im[i] = 0; ss += v * v; }
      rmsA[t] = Math.sqrt(ss / NFFT);
      fft(re, im);
      let sm = 0, sfm = 0, logp = 0, sp = 0;
      for (let b = 0; b < NB; b++) {
        const m = Math.hypot(re[b], im[b]); mag[b] = m; sm += m; sfm += m * freqs[b];
        const p = Math.max(1e-10, m * m); logp += Math.log(p); sp += p;
      }
      centA[t] = sm > 1e-9 ? sfm / sm : 0;
      flatA[t] = Math.exp(logp / NB) / (sp / NB);
      for (const k in bandBins) { const bb = bandBins[k]; let s = 0; for (const b of bb) s += mag[b]; bandA[k][t] = Math.log1p(s / bb.length * 50); }
      for (const k in ONS) {          // spectral flux on dB magnitudes
        const bb = ONS[k], pd = prevDb[k]; let f = 0;
        for (let j = 0; j < bb.length; j++) {
          const d = 20 * Math.log10(Math.max(DB_FLOOR, mag[bb[j]]));
          if (t > 0) f += Math.max(0, d - pd[j]); pd[j] = d;
        }
        onsA[k][t] = f / bb.length;
      }
      const ch = new Float64Array(12);
      for (const [b, pc, w] of chromaMap) ch[pc] += mag[b] * mag[b] * w;
      let mx = 1e-12; for (let p = 0; p < 12; p++) mx = Math.max(mx, ch[p]);
      for (let p = 0; p < 12; p++) chromaA[p][t] = ch[p] / mx;
      if (t % 400 === 0) { prog(0.05 + 0.8 * t / nA, "Listening"); await yieldUI(); }
    }

    // 3. resample to video frames, normalise, smooth
    prog(0.88, "Finding the beat");
    const tA = new Float64Array(nA); for (let t = 0; t < nA; t++) tA[t] = t * HOP / SR;
    const tV = new Float64Array(nframes); for (let i = 0; i < nframes; i++) tV[i] = i / fps;
    const F = { fps, duration: dur, nframes };
    for (const k in BANDS) F[k] = attackRelease(norm(toVideo(bandA[k], tA, tV)));

    const wait = s => Math.round(s * SR / HOP);
    for (const [name, delta, w, decay] of [["kick", 0.35, 0.18, 0.80], ["snare", 0.40, 0.20, 0.82], ["hat", 0.30, 0.08, 0.70]]) {
      const env = onsA[name], p99 = percentile(env, 99) + 1e-9;
      const envn = env.map(v => v / p99);
      const idx = peakPick(envn, 3, 3, 10, 10, delta, wait(w));
      const nrm = norm(envn);
      const hits = [], str = [];
      for (const n of idx) { const v = Math.round(tA[n] * fps); if (v >= 0 && v < nframes) { hits.push(v); str.push(nrm[n]); } }
      const e = new Float32Array(nframes);
      hits.forEach((h, j) => e[h] = Math.max(e[h], Math.min(1, Math.max(0.3, str[j]))));
      const out = new Float32Array(nframes); let v = 0;
      for (let i = 0; i < nframes; i++) { v = Math.max(v * decay, e[i]); out[i] = v; }
      F[name] = out; F[name + "_hits"] = hits; F[name + "_hit_strength"] = str;
    }

    const chV = chromaA.map(c => uniform(toVideo(c, tA, tV), 5));
    F.chroma = Array.from({ length: nframes }, (_, i) => {
      let mx = 1e-9; for (let p = 0; p < 12; p++) mx = Math.max(mx, chV[p][i]);
      return Float32Array.from({ length: 12 }, (_, p) => chV[p][i] / mx);
    });
    const flatV = norm(toVideo(flatA, tA, tV));
    F.tonal = attackRelease(flatV.map(v => 1 - v), 0.2, 0.08);
    const rmsV = norm(toVideo(rmsA, tA, tV));
    F.rms = attackRelease(rmsV, 0.4, 0.06);
    F.harmonic = attackRelease(norm(rmsV.map((v, i) => v * (1 - flatV[i]))), 0.3, 0.08);
    F.centroid = uniform(norm(toVideo(centA, tA, tV)), 9);

    // 4. structure: ~2 s blocks of standardised features, Ward segmentation
    prog(0.94, "Finding the sections");
    const rows = [...Object.keys(BANDS).map(k => bandA[k]), ...chromaA, rmsA];
    const z = rows.map(r => { let m = 0, s = 0; for (const v of r) m += v; m /= r.length; for (const v of r) s += (v - m) ** 2; s = Math.sqrt(s / r.length) + 1e-9; return r.map(v => (v - m) / s); });
    const bHop = Math.round(2.0 * SR / HOP), nB = Math.max(1, Math.ceil(nA / bHop));
    const blocks = Array.from({ length: nB }, (_, b) => z.map(r => { let s = 0, c = 0; for (let t = b * bHop; t < Math.min(nA, (b + 1) * bHop); t++) { s += r[t]; c++; } return s / Math.max(1, c); }));
    const k = Math.min(nSec, nB);
    const boundT = segment(blocks, k).map(b => b * bHop * HOP / SR);
    F.section = new Int32Array(nframes);
    for (let i = 0; i < nframes; i++) { let s = 0; while (s + 1 < boundT.length && boundT[s + 1] <= tV[i]) s++; F.section[i] = s; }
    F.section_energy_table = Array.from({ length: nSec }, (_, s) => { let sum = 0, c = 0; for (let i = 0; i < nframes; i++) if (F.section[i] === s) { sum += F.rms[i]; c++; } return c ? sum / c : 0; });
    F.energy_slow = norm(uniform(F.rms, fps * 4), 1, 99);
    F.section_bounds = boundT;
    prog(1, "Ready");
    return F;
  }

  /** Silent features, used for the idle screen before a track is loaded. */
  function silentFeatures(seconds = 3600, fps = 30) {
    const n = seconds * fps, z = new Float32Array(n);
    const F = { fps, duration: seconds, nframes: n, idle: true };
    // a gentle, steady "hum" so the idle screen looks alive
    const level = { sub: 0.35, bass: 0.35, lowmid: 0.4, mid: 0.3, presence: 0.2, air: 0.25, tonal: 0.5, harmonic: 0.4, rms: 0.5, centroid: 0.5, energy_slow: 0.35 };
    for (const k of ["sub", "bass", "lowmid", "mid", "presence", "air", "kick", "snare", "hat", "tonal", "harmonic", "rms", "centroid", "energy_slow"]) F[k] = level[k] ? new Float32Array(n).fill(level[k]) : z;
    for (const k of ["kick", "snare", "hat"]) { F[k + "_hits"] = []; F[k + "_hit_strength"] = []; }
    F.chroma = new Array(n).fill(new Float32Array(12));
    F.section = new Int32Array(n); F.section_energy_table = [0.7];
    return F;
  }

  global.Analyse = { analyse, silentFeatures };
})(window);
