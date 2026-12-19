/*
 * Gravity Harp — visualiser #1. Browser port of prototypes/gravity_harp/render.py.
 *
 * What each element of the music drives
 *   SUB + BASS   -> mass of the central gravity well (tighter, faster orbits)
 *   KICK         -> radial pressure blast from the core + a small camera punch-in
 *   SNARE        -> shockwave rings that travel outward and shove particles
 *   LOW-MIDS     -> vortex torque (spins the accretion disk)
 *   HATS + AIR   -> curl-noise turbulence and spark emission
 *   CHROMA       -> 12 vibrating strings (1-D wave equation), circle-of-fifths colours
 *   BRIGHTNESS   -> warmth of the particle colours
 *   SECTIONS     -> palette changes; quiet sections loosen gravity into a halo
 *
 * Interface shared by every visualiser:
 *   new Scene(features, config)   step(i)   draw(i, renderer)
 */
(function (global) {
  "use strict";

  // ============================ CONFIG ======================================
  const CONFIG = {
    SEED: 7,
    N_PARTICLES: 34000,
    N_SPARKS: 4000,
    STRING_NODES: 72,
    STRING_INNER: 150.0, STRING_OUTER: 820.0,   // px from centre
    CENTER: [1080 * 0.5, 1920 * 0.47],

    G_BASE: 1.6e7,        // gravity strength (px^3/s^2); multiplied by bass
    G_BASS: 2.2e7,
    SOFTEN: 60.0,         // gravitational softening radius
    KICK_PUSH: 280.0,     // px/s radial impulse on kick
    KICK_RANGE: 380.0,    // e-folding radius of kick impulse
    SNARE_SPEED: 950.0,   // shockwave speed px/s
    SNARE_PUSH: 40.0,
    SNARE_WIDTH: 70.0,
    TORQUE: 0.25,         // low-mid: extra orbital spin (fraction)
    TURB: 55.0,           // hat/air turbulence strength
    DISK_INNER: 90.0,     // disk inner edge, px
    DISK_SPREAD: 175.0,   // disk radial scale, px
    DISK_RESTORE: 2.0,    // how hard matter drifts back toward its home orbit, 1/s
    DRAG: 1.6,            // viscosity: relaxation rate toward orbit, 1/s
    TRAIL: 0.80,          // light persistence per frame (0..1)
    EXPOSURE: 1.6,
    GLOW: 1.1,
    PARTICLE_INT: 0.15,
    STRING_INT: 1.6,
    SPIN_BASE: 0.03, SPIN_ENERGY: 0.12,          // camera rotation rad/s

    // Section palettes: [background, cold, hot, accent] — linear RGB 0..1
    PALETTES: [
      [[0.010, 0.012, 0.035], [0.10, 0.35, 1.00], [1.00, 0.45, 0.85], [0.6, 0.9, 1.0]],
      [[0.020, 0.008, 0.030], [0.55, 0.15, 1.00], [1.00, 0.60, 0.25], [1.0, 0.8, 0.6]],
      [[0.004, 0.018, 0.025], [0.05, 0.70, 0.75], [0.75, 1.00, 0.85], [0.6, 1.0, 0.9]],
      [[0.010, 0.010, 0.030], [0.25, 0.30, 1.00], [0.95, 0.95, 1.00], [0.8, 0.8, 1.0]],
      [[0.025, 0.006, 0.015], [1.00, 0.18, 0.35], [1.00, 0.85, 0.40], [1.0, 0.6, 0.5]],
      [[0.008, 0.014, 0.035], [0.15, 0.55, 1.00], [1.00, 0.35, 0.60], [0.7, 0.9, 1.0]],
      [[0.018, 0.008, 0.032], [0.65, 0.20, 1.00], [0.30, 1.00, 0.90], [0.9, 0.7, 1.0]],
      [[0.006, 0.006, 0.020], [0.30, 0.40, 0.80], [0.80, 0.70, 1.00], [0.7, 0.7, 0.9]],
    ],
    FADE_IN: 1.5, FADE_OUT: 3.0,
  };

  // The few settings the app exposes as sliders: [key, label, min, max, step]
  const CONTROLS = [
    ["GLOW", "Glow", 0, 3, 0.05],
    ["TRAIL", "Trails", 0.5, 0.95, 0.01],
    ["EXPOSURE", "Exposure", 0.6, 3, 0.05],
    ["TURB", "Turbulence", 0, 160, 1],
    ["KICK_PUSH", "Kick blast", 0, 600, 5],
    ["SNARE_PUSH", "Snare shockwave", 0, 100, 1],
  ];
  // ==========================================================================

  const FPS = 30, DT = 1 / FPS, TAU = Math.PI * 2;

  // seeded random numbers so every render of a track is identical
  function makeRng(seed) {
    let a = seed >>> 0;
    const rnd = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    rnd.normal = () => { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * rnd()); };
    rnd.gamma = (k, scale) => {           // Marsaglia–Tsang, k >= 1
      const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
      for (;;) { let x, v; do { x = rnd.normal(); v = 1 + c * x; } while (v <= 0); v = v * v * v; const u = rnd(); if (Math.log(u) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v * scale; }
    };
    rnd.int = n => Math.floor(rnd() * n);
    return rnd;
  }

  function hsv(h, s, v) {
    const i = Math.floor(h * 6) % 6, f = h * 6 - Math.floor(h * 6);
    const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    return [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i];
  }
  // pitch class -> hue on the circle of fifths, so consonant notes sit nearby
  const STRING_COLORS = Array.from({ length: 12 }, (_, k) => hsv(((k * 7) % 12) / 12, 0.65, 1.0));

  // analytic curl of a sum-of-sines stream function -> divergence-free flow
  const k1 = 0.0045, k2 = 0.0081, k3 = 0.0137;
  function curl(x, y, t, out) {
    const c2 = Math.cos(k2 * (x + y) * 0.7 - 1.1 * t) * k2 * 0.7 * 0.6;
    const c3 = Math.cos(k3 * y - k3 * 0.5 * x + 1.9 * t);
    out[0] = (Math.cos(k1 * y + 0.7 * t) * k1 + c2 + c3 * k3 * 0.35) / 0.0045;
    out[1] = -(Math.cos(k1 * x - 0.5 * t) * k1 + c2 + c3 * (-k3 * 0.5) * 0.35) / 0.0045;
  }

  class Scene {
    constructor(F, overrides = {}) {
      const C = this.C = Object.assign({}, CONFIG, overrides);
      this.F = F;
      const rng = this.rng = makeRng(C.SEED);
      const [cx, cy] = C.CENTER, N = C.N_PARTICLES;
      this.px = new Float64Array(N); this.py = new Float64Array(N);
      this.vx = new Float64Array(N); this.vy = new Float64Array(N);
      this.home = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const a = rng() * TAU;
        // each particle's home orbit: dense inner disk, long faint tail
        const r = Math.min(1150, C.DISK_INNER + rng.gamma(1.8, C.DISK_SPREAD));
        this.home[i] = r;
        this.px[i] = cx + Math.cos(a) * r; this.py[i] = cy + Math.sin(a) * r;
        const s2 = r * r + C.SOFTEN ** 2, vc = Math.sqrt(C.G_BASE * r * r / s2 ** 1.5);
        this.vx[i] = -Math.sin(a) * vc; this.vy[i] = Math.cos(a) * vc;
      }
      const SN = C.STRING_NODES;
      this.u = Array.from({ length: 12 }, () => new Float64Array(SN));
      this.uv = Array.from({ length: 12 }, () => new Float64Array(SN));
      this.harm = Array.from({ length: 12 }, (_, k) => 1 + (k * 5) % 4);
      this.prevChroma = new Float64Array(12);
      this.hann10 = Array.from({ length: 10 }, (_, n) => 0.5 - 0.5 * Math.cos(TAU * n / 9));
      const NS = C.N_SPARKS;
      this.sx = new Float64Array(NS); this.sy = new Float64Array(NS);
      this.svx = new Float64Array(NS); this.svy = new Float64Array(NS);
      this.slife = new Float64Array(NS); this.smax = new Float64Array(NS).fill(1);
      this.scol = new Float32Array(NS * 3); this.sparkPtr = 0;
      this.rings = [];          // {x, y, r, push, age}
      this.ringSide = 0;
      this.theta = 0;
      this.pal = C.PALETTES[0].map(c => c.slice());
      this.gm = C.G_BASE; this.turb = 0;
      this.hits = {};
      for (const k of ["kick", "snare", "hat"]) { const m = new Map(); (F[k + "_hits"] || []).forEach((h, j) => m.set(h, F[k + "_hit_strength"][j])); this.hits[k] = m; }
      this.batch = new Core.PointBatch();
      this.tmp = [0, 0];
    }

    // world positions of all string nodes
    stringPoints() {
      const C = this.C, [cx, cy] = C.CENTER, SN = C.STRING_NODES, pts = [];
      for (let k = 0; k < 12; k++) {
        const xs = new Float64Array(SN), ys = new Float64Array(SN);
        for (let n = 0; n < SN; n++) {
          const f = n / (SN - 1), rad = C.STRING_INNER + (C.STRING_OUTER - C.STRING_INNER) * f;
          const ang = k * (TAU / 12) - Math.PI / 2 + 0.55 * f;   // gentle spiral, not spokes
          const ux = Math.cos(ang), uy = Math.sin(ang);
          xs[n] = cx + ux * rad - uy * this.u[k][n]; ys[n] = cy + uy * rad + ux * this.u[k][n];
        }
        pts.push([xs, ys]);
      }
      return pts;
    }

    step(i) {
      const C = this.C, F = this.F, rng = this.rng, t = i * DT, [cx, cy] = C.CENTER;
      const bass = 0.6 * F.sub[i] + 0.4 * F.bass[i];
      const sec = F.section[i], secE = F.section_energy_table[sec] || 0;
      const calm = Math.min(1, Math.max(0, 1 - secE / 0.6));        // 1 in breakdowns
      const gm = (C.G_BASE + C.G_BASS * bass) * (1 - 0.45 * calm);
      this.gm = gm;

      const kickImp = this.hits.kick.has(i) ? C.KICK_PUSH * (0.4 + 0.6 * this.hits.kick.get(i)) : 0;

      // snare -> new shockwave, alternating either side of the core
      if (this.hits.snare.has(i) && F.snare[i] > 0.25) {
        const side = this.ringSide++ % 2 === 0 ? 1 : -1;
        const off = 160 + 140 * rng(), ang = this.theta + side * 1.2 + rng.normal() * 0.3;
        if (this.rings.length >= 16) this.rings.sort((a, b) => a.age - b.age).pop();
        this.rings.push({ x: cx + Math.cos(ang) * off, y: cy + Math.sin(ang) * off, r: 0, push: C.SNARE_PUSH * (0.5 + 0.5 * this.hits.snare.get(i)), age: 0 });
      }
      for (const r of this.rings) { r.r += C.SNARE_SPEED * DT; r.age += DT; }
      this.rings = this.rings.filter(r => r.age < 1.6);

      const torque = 0.85 + C.TORQUE * F.lowmid[i];
      const turb = this.turb = C.TURB * (0.15 + 0.6 * F.air[i] + 0.9 * F.hat[i]);
      const drag = C.DRAG * (1 - 0.5 * calm);
      const diskScale = 1 + 0.6 * calm;
      this.stepParticles(gm, kickImp, torque, turb, drag, t, diskScale);

      // strings: driven by chroma, plucked on rising notes
      const ch = F.chroma[i];
      const harm = F.harmonic[i] * (0.4 + 0.6 * F.tonal[i]);
      const amp = new Float64Array(12);
      for (let k = 0; k < 12; k++) {
        amp[k] = ch[k] * ch[k] * harm * 9000;
        const rise = Math.max(0, ch[k] - this.prevChroma[k]);
        for (let n = 0; n < 10; n++) this.uv[k][10 + n] += rise * 900 * harm * this.hann10[n];
        this.prevChroma[k] = ch[k] * 0.7 + this.prevChroma[k] * 0.3;
      }
      this.stepStrings(amp, t, 8);

      // sparks on hats, born on the vibrating strings
      if (this.hits.hat.has(i)) {
        const nsp = Math.floor(40 + 160 * this.hits.hat.get(i) * (0.3 + F.air[i]));
        const pts = this.stringPoints();
        for (let s = 0; s < nsp; s++) {
          const k = rng.int(12), n = 8 + rng.int(C.STRING_NODES - 10), p = this.sparkPtr;
          this.sparkPtr = (p + 1) % C.N_SPARKS;
          this.sx[p] = pts[k][0][n]; this.sy[p] = pts[k][1][n];
          const a = rng() * TAU, sp = 150 + 500 * rng();
          this.svx[p] = Math.cos(a) * sp; this.svy[p] = Math.sin(a) * sp;
          const life = 0.35 + 0.55 * rng(); this.slife[p] = life; this.smax[p] = life;
          for (let c = 0; c < 3; c++) this.scol[p * 3 + c] = 0.5 * STRING_COLORS[k][c] + 0.5;
        }
      }
      this.stepSparks(gm, turb, t);

      // camera + palette
      this.theta += (C.SPIN_BASE + C.SPIN_ENERGY * F.energy_slow[i]) * DT;
      const target = C.PALETTES[sec % C.PALETTES.length], ease = 1 - Math.exp(-1.2 * DT);
      for (let a = 0; a < 4; a++) for (let c = 0; c < 3; c++) this.pal[a][c] += (target[a][c] - this.pal[a][c]) * ease;
    }

    stepParticles(gm, kickImp, torque, turb, drag, t, diskScale) {
      const C = this.C, [cx, cy] = C.CENTER, { px, py, vx, vy, home } = this, N = px.length;
      const S2 = C.SOFTEN * C.SOFTEN, KR = C.KICK_RANGE, SW = C.SNARE_WIDTH, REST = C.DISK_RESTORE;
      const rings = this.rings, nr = rings.length, tmp = this.tmp, rng = this.rng;
      for (let i = 0; i < N; i++) {
        const dx = px[i] - cx, dy = py[i] - cy, r2 = dx * dx + dy * dy, r = Math.sqrt(r2) + 1e-3;
        const s2 = r2 + S2, inv = 1 / (s2 * Math.sqrt(s2));
        let ax = -gm * dx * inv, ay = -gm * dy * inv;
        // viscosity: relax toward a circular orbit around each particle's own home
        const vc = Math.sqrt(gm * r2 * inv) * torque;
        const vr = -REST * (r - home[i] * diskScale);
        ax += -drag * (vx[i] - (-dy / r) * vc - dx / r * vr);
        ay += -drag * (vy[i] - (dx / r) * vc - dy / r * vr);
        curl(px[i], py[i], t, tmp);
        ax += tmp[0] * turb; ay += tmp[1] * turb;
        let vxi = vx[i] + ax * DT, vyi = vy[i] + ay * DT;
        if (kickImp > 0) { const k = kickImp * Math.exp(-r / KR); vxi += dx / r * k; vyi += dy / r * k; }
        for (let j = 0; j < nr; j++) {
          const R = rings[j], rx = px[i] - R.x, ry = py[i] - R.y, d = Math.sqrt(rx * rx + ry * ry) + 1e-3, off = d - R.r;
          if (off > -SW && off < SW * 0.3) { const f = R.push * (1 - Math.abs(off) / SW); vxi += rx / d * f; vyi += ry / d * f; }
        }
        px[i] += vxi * DT; py[i] += vyi * DT; vx[i] = vxi; vy[i] = vyi;
        if (r < 22 || r > 1350) {            // respawn if swallowed or escaped
          const a = rng() * TAU, rr = home[i] * diskScale;
          px[i] = cx + Math.cos(a) * rr; py[i] = cy + Math.sin(a) * rr;
          const q = rr * rr + S2, v = Math.sqrt(gm * rr * rr / (q * Math.sqrt(q)));
          vx[i] = -Math.sin(a) * v; vy[i] = Math.cos(a) * v;
        }
      }
    }

    stepStrings(amp, t, sub) {
      const c2 = 55 * 55, h = DT / sub, nn = this.C.STRING_NODES;
      for (let s = 0; s < sub; s++) {
        for (let k = 0; k < 12; k++) {
          const u = this.u[k], v = this.uv[k];
          const f = amp[k] * Math.sin(TAU * 0.45 * this.harm[k] * t + k);
          for (let n = 1; n < nn - 1; n++) { let a = c2 * (u[n - 1] - 2 * u[n] + u[n + 1]) - 2.2 * v[n]; if (n === 6) a += f; v[n] += a * h; }
          for (let n = 1; n < nn - 1; n++) u[n] += v[n] * h;
        }
        t += h;
      }
      for (const u of this.u) for (let n = 0; n < nn; n++) u[n] = Math.max(-140, Math.min(140, u[n]));
    }

    stepSparks(gm, turb, t) {
      const [cx, cy] = this.C.CENTER, S2 = this.C.SOFTEN ** 2, tmp = this.tmp, damp = 1 - 1.6 * DT;
      for (let i = 0; i < this.sx.length; i++) {
        if (this.slife[i] <= 0) continue;
        const dx = this.sx[i] - cx, dy = this.sy[i] - cy, r2 = dx * dx + dy * dy + S2, inv = 1 / (r2 * Math.sqrt(r2));
        curl(this.sx[i] * 1.7, this.sy[i] * 1.7, t * 1.5, tmp);
        this.svx[i] += (-gm * dx * inv * 0.5 + tmp[0] * turb * 2) * DT;
        this.svy[i] += (-gm * dy * inv * 0.5 + tmp[1] * turb * 2) * DT;
        this.svx[i] *= damp; this.svy[i] *= damp;
        this.sx[i] += this.svx[i] * DT; this.sy[i] += this.svy[i] * DT;
        this.slife[i] -= DT;
      }
    }

    /** draw frame i into the renderer's light buffer (call compose() after) */
    draw(i, R) {
      const C = this.C, F = this.F, [cx, cy] = C.CENTER, B = this.batch;
      const [, cold, hot, accent] = this.pal;
      const ca = Math.cos(this.theta), sa = Math.sin(this.theta);
      const zoom = 1 + 0.035 * F.kick[i] + 0.04 * F.energy_slow[i];
      B.reset();
      // camera: rotate + zoom about the core
      const put = (x, y, r, g, b, it) => {
        const dx = (x - cx) * zoom, dy = (y - cy) * zoom;
        B.push(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, r, g, b, it);
      };
      R.fade(C.TRAIL);

      // particles: colour from speed, warmer when the mix is brighter
      const warmth = F.centroid[i], base = C.PARTICLE_INT * (0.6 + 0.6 * F.rms[i]), vmax = 650 - 250 * warmth;
      for (let p = 0; p < this.px.length; p++) {
        let t = Math.min(1, Math.hypot(this.vx[p], this.vy[p]) / vmax); t = t * t * (3 - 2 * t);
        put(this.px[p], this.py[p], cold[0] * (1 - t) + hot[0] * t, cold[1] * (1 - t) + hot[1] * t, cold[2] * (1 - t) + hot[2] * t, base * (0.45 + 1.3 * t));
      }

      // shockwave rings: slightly wobbly, refracted wavefronts
      for (const g of this.rings) {
        if (g.r < 4) continue;
        const m = Math.floor(TAU * g.r / 1.2), fade = (1 - g.age / 1.6) ** 2 * (g.push / C.SNARE_PUSH || 0), it = 0.16 * fade;
        for (let j = 0; j < m; j++) {
          const a = j / m * TAU, rr = g.r * (1 + 0.012 * Math.sin(a * 7 + g.age * 9));
          put(g.x + Math.cos(a) * rr, g.y + Math.sin(a) * rr, accent[0], accent[1], accent[2], it);
        }
      }

      // strings, resampled every 1.6 px along their length
      const pts = this.stringPoints(), ch = F.chroma[i], SN = C.STRING_NODES;
      for (let k = 0; k < 12; k++) {
        const [xs, ys] = pts[k], L = new Float64Array(SN);
        for (let n = 1; n < SN; n++) L[n] = L[n - 1] + Math.hypot(xs[n] - xs[n - 1], ys[n] - ys[n - 1]);
        const col = STRING_COLORS[k], amp = C.STRING_INT * (0.06 + 0.5 * ch[k] * ch[k]);
        let n = 0;
        for (let s = 0; s < L[SN - 1]; s += 1.6) {
          while (n < SN - 2 && L[n + 1] < s) n++;
          const f = (s - L[n]) / (L[n + 1] - L[n] || 1);
          const x = xs[n] + (xs[n + 1] - xs[n]) * f, y = ys[n] + (ys[n + 1] - ys[n]) * f;
          const disp = Math.abs(this.u[k][n]) * (1 - f) + Math.abs(this.u[k][n + 1]) * f;
          const taper = Math.sin(Math.PI * s / L[SN - 1]) ** 0.6;
          put(x, y, col[0], col[1], col[2], amp * taper * (0.5 + disp / 40));
        }
      }

      // sparks, drawn as short streaks along their velocity
      for (let p = 0; p < this.sx.length; p++) {
        if (this.slife[p] <= 0) continue;
        const fr = this.slife[p] / this.smax[p], r = this.scol[p * 3], g = this.scol[p * 3 + 1], b = this.scol[p * 3 + 2];
        for (let q = 0; q < 10; q++) {
          const back = 0.03 * q / 9;
          put(this.sx[p] - this.svx[p] * back, this.sy[p] - this.svy[p] * back, r, g, b, 0.45 * fr * (1 - back / 0.035));
        }
      }
      R.splat(B);

      // core: a dark well ringed by a bright photon ring that swells with the
      // sub and flares on kicks (brighter on the approaching side)
      B.reset();
      const pr = 46 * (1 + 0.25 * F.sub[i] + 0.18 * F.kick[i]);
      const flare = 0.10 + 0.25 * F.kick[i] + 0.1 * F.sub[i];
      const hc = hot.map(c => c * 0.6 + 0.4);
      for (const [dr, w] of [[0, 1], [2.5, 0.5], [-2.5, 0.5], [6, 0.2]]) {
        for (let j = 0; j < 900; j++) {
          const a = j / 900 * TAU, dop = 0.55 + 0.45 * Math.cos(a - 0.6);
          const dx = Math.cos(a) * (pr + dr) * zoom, dy = Math.sin(a) * (pr + dr) * 0.92 * zoom;
          B.push(cx + dx, cy + dy, hc[0], hc[1], hc[2], flare * w * dop);
        }
      }
      R.splat(B);
      R.disk(cx, cy, Math.floor(pr * zoom * 0.8));
    }

    /** light buffer -> finished picture on the canvas */
    compose(i, R) {
      const C = this.C, F = this.F;
      const dur = F.duration, t = i * DT;
      const fade = F.idle ? Math.min(1, t / C.FADE_IN) : Math.min(1, t / C.FADE_IN, Math.max(0, (dur - t) / C.FADE_OUT));
      R.compose({
        bg: this.pal[0], glow: C.GLOW, exposure: C.EXPOSURE, fade,
        lift: 0.5 + 1.2 * F.energy_slow[i] + 0.6 * F.bass[i],
        grainSeed: i % 8, center: C.CENTER,
      });
    }
  }

  global.Visualisers = global.Visualisers || {};
  global.Visualisers.gravityHarp = { id: "gravity-harp", name: "Gravity Harp", CONFIG, CONTROLS, Scene };
})(window);
