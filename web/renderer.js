/*
 * renderer.js — shared WebGL2 drawing engine for the visualisers.
 *
 * It mirrors what render.py does with numpy + OpenCV:
 *   - an HDR "light" buffer that keeps trails (multiplied by TRAIL each frame)
 *   - additive, sub-pixel (bilinear) splats of points: particles, strings, rings
 *   - two-scale bloom, filmic exposure, background glow, vignette, fades, grain
 *
 * Coordinates are always in the 1080x1920 design space; the buffer itself can
 * be smaller (preview quality) and intensities are scaled to match.
 */
(function (global) {
  "use strict";

  const W = 1080, H = 1920;
  const BLOOM1 = [W / 4, H / 4], BLOOM2 = [Math.round(W / 16), H / 16];

  const VS_QUAD = `#version 300 es
  in vec2 p; out vec2 uv;
  void main(){ uv = p*0.5+0.5; gl_Position = vec4(p,0.,1.); }`;

  // a point of size 2 covers the 4 pixels around it; weight them bilinearly
  const VS_POINT = `#version 300 es
  in vec2 pos; in vec4 col;
  uniform vec2 res; uniform float scale;
  out vec4 vcol; flat out vec2 ctr;
  void main(){
    vec2 px = (pos + 0.5) * scale;              // pixel centres sit at +0.5
    px.y = res.y - px.y;                         // design space is y-down
    ctr = px;
    vcol = col;
    gl_PointSize = 2.0;
    gl_Position = vec4(px / res * 2.0 - 1.0, 0., 1.);
  }`;
  const FS_POINT = `#version 300 es
  precision highp float;
  in vec4 vcol; flat in vec2 ctr; out vec4 o;
  void main(){
    vec2 d = abs(gl_FragCoord.xy - ctr);
    float w = max(0., 1.-d.x) * max(0., 1.-d.y);
    o = vec4(vcol.rgb * vcol.a * w, 1.);
  }`;
  const FS_FADE = `#version 300 es
  precision highp float; uniform float k; out vec4 o;
  void main(){ o = vec4(0.,0.,0.,k); }`;
  const FS_DISK = `#version 300 es
  precision highp float; uniform vec3 disk; uniform float scale; uniform vec2 res; out vec4 o;
  void main(){
    vec2 p = vec2(gl_FragCoord.x, res.y - gl_FragCoord.y) / scale;
    if (distance(p, disk.xy) > disk.z) discard;
    o = vec4(0.);
  }`;
  // box-average downsample by an integer factor
  const FS_DOWN = `#version 300 es
  precision highp float; uniform sampler2D src; uniform int f; in vec2 uv; out vec4 o;
  void main(){
    ivec2 base = ivec2(gl_FragCoord.xy) * f; vec3 s = vec3(0.);
    for (int y=0;y<f;y++) for (int x=0;x<f;x++) s += texelFetch(src, base+ivec2(x,y), 0).rgb;
    o = vec4(s/float(f*f), 1.);
  }`;
  const FS_BLUR = `#version 300 es
  precision highp float; uniform sampler2D src; uniform vec2 dir; uniform float sigma; in vec2 uv; out vec4 o;
  void main(){
    int r = int(ceil(sigma*3.)); vec3 s = vec3(0.); float ws = 0.;
    vec2 ts = 1.0/vec2(textureSize(src,0));
    for (int i=-r;i<=r;i++){ float w = exp(-0.5*float(i*i)/(sigma*sigma)); s += texture(src, uv + dir*ts*float(i)).rgb*w; ws += w; }
    o = vec4(s/ws, 1.);
  }`;
  const FS_COMPOSE = `#version 300 es
  precision highp float;
  uniform sampler2D img, b1, b2;
  uniform vec3 bg; uniform float glow, lift, exposure, fade, grainSeed, gamma;
  uniform vec2 center, res; uniform float scale;
  in vec2 uv; out vec4 o;
  float hash(vec2 p){ p = fract(p*vec2(123.34, 456.21)); p += dot(p, p+45.32); return fract(p.x*p.y); }
  void main(){
    vec2 q = vec2(gl_FragCoord.x, res.y - gl_FragCoord.y) / scale;   // design-space pixel
    vec3 x = texture(img, uv).rgb;
    vec3 bloom = (texture(b1, uv).rgb*0.9 + texture(b2, uv).rgb*1.6) * glow;
    float d = length(vec2(q.x-center.x, (q.y-center.y)*0.8)) / 1100.;
    float bgs = pow(clamp(1.-d, 0., 1.), 1.6);
    float vig = clamp(1.15 - 0.55*d*d, 0., 1.);
    x = x + bloom + bgs * bg * lift * 0.7;
    x = 1. - exp(-x*exposure);
    x *= vig * fade;
    x = pow(clamp(x, 0., 1.), vec3(1./gamma));
    // film grain on a half-resolution grid, 8 variations like the original
    vec2 g = floor(q*0.5);
    float n = (hash(g + grainSeed*17.13) + hash(g*1.7 + grainSeed*3.1) + hash(g*0.37 + grainSeed*9.7) - 1.5) * 2.0;
    x += n * (1.2/255.);
    o = vec4(clamp(x, 0., 1.), 1.);
  }`;

  function compile(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, 0, "p"); gl.bindAttribLocation(p, 0, "pos"); gl.bindAttribLocation(p, 1, "col");
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
    return { p, u };
  }

  /** Grows as needed; scenes push points as x, y, r, g, b, intensity. */
  class PointBatch {
    constructor() { this.data = new Float32Array(6 * 65536); this.n = 0; }
    reset() { this.n = 0; }
    push(x, y, r, g, b, it) {
      if (this.n * 6 + 6 > this.data.length) { const d = new Float32Array(this.data.length * 2); d.set(this.data); this.data = d; }
      const d = this.data, o = this.n * 6;
      d[o] = x; d[o + 1] = y; d[o + 2] = r; d[o + 3] = g; d[o + 4] = b; d[o + 5] = it; this.n++;
    }
  }

  class Renderer {
    constructor(canvas) {
      const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true, premultipliedAlpha: false });
      if (!gl) throw new Error("This browser has no WebGL2.");
      if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float"))
        throw new Error("This browser can't draw to HDR buffers (EXT_color_buffer_float).");
      this.gl = gl; this.canvas = canvas;
      this.progs = {
        point: compile(gl, VS_POINT, FS_POINT), fade: compile(gl, VS_QUAD, FS_FADE), disk: compile(gl, VS_QUAD, FS_DISK),
        down: compile(gl, VS_QUAD, FS_DOWN), blur: compile(gl, VS_QUAD, FS_BLUR), compose: compile(gl, VS_QUAD, FS_COMPOSE),
      };
      this.quad = gl.createVertexArray(); gl.bindVertexArray(this.quad);
      const qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      this.pvao = gl.createVertexArray(); gl.bindVertexArray(this.pvao);
      this.pbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.pbuf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 24, 8);
      gl.bindVertexArray(null);
      this.b1 = [this.target(...BLOOM1), this.target(...BLOOM1)];
      this.b2 = [this.target(...BLOOM2), this.target(...BLOOM2)];
      this.setScale(1);
    }

    target(w, h) {
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("HDR framebuffer not supported");
      gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
      return { t, fb, w, h };
    }

    /** scale 1 = full 1080x1920, 0.5 = 540x960 (preview on phones). */
    setScale(s) {
      if (s === this.scale) return;
      const gl = this.gl;
      if (this.img) { gl.deleteTexture(this.img.t); gl.deleteFramebuffer(this.img.fb); }
      this.scale = s;
      this.canvas.width = Math.round(W * s); this.canvas.height = Math.round(H * s);
      this.img = this.target(this.canvas.width, this.canvas.height);
    }

    clear() { const gl = this.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, this.img.fb); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); }

    use(name, fbo, w, h) {
      const gl = this.gl, pr = this.progs[name];
      gl.useProgram(pr.p); gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, w, h);
      return pr.u;
    }
    tex(unit, t, loc) { const gl = this.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(loc, unit); }
    quadDraw() { const gl = this.gl; gl.bindVertexArray(this.quad); gl.drawArrays(gl.TRIANGLES, 0, 3); }

    /** buffer *= trail (the persistence of light from frame to frame) */
    fade(trail) {
      const gl = this.gl, u = this.use("fade", this.img.fb, this.img.w, this.img.h);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ZERO, gl.SRC_ALPHA);
      gl.uniform1f(u.k, trail); this.quadDraw(); gl.disable(gl.BLEND);
    }

    /** additive splat of a PointBatch (design-space coordinates) */
    splat(batch) {
      if (!batch.n) return;
      const gl = this.gl, u = this.use("point", this.img.fb, this.img.w, this.img.h);
      gl.uniform2f(u.res, this.img.w, this.img.h); gl.uniform1f(u.scale, this.scale);
      // a smaller buffer pixel covers 1/s^2 design pixels and gathers that many
      // more splats: scale energy by s^2 so brightness matches full size
      const s2 = this.scale * this.scale;
      if (s2 !== 1) for (let i = 0; i < batch.n; i++) batch.data[i * 6 + 5] *= s2;
      gl.bindVertexArray(this.pvao); gl.bindBuffer(gl.ARRAY_BUFFER, this.pbuf);
      gl.bufferData(gl.ARRAY_BUFFER, batch.data.subarray(0, batch.n * 6), gl.STREAM_DRAW);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      gl.drawArrays(gl.POINTS, 0, batch.n); gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
    }

    /** paint a black disk into the light buffer (the event horizon) */
    disk(cx, cy, r) {
      const gl = this.gl, u = this.use("disk", this.img.fb, this.img.w, this.img.h);
      gl.uniform3f(u.disk, cx, cy, r); gl.uniform1f(u.scale, this.scale); gl.uniform2f(u.res, this.img.w, this.img.h);
      this.quadDraw();
    }

    /** bloom + tone map to the canvas */
    compose(p) {
      const gl = this.gl;
      let u = this.use("down", this.b1[0].fb, ...BLOOM1);
      this.tex(0, this.img.t, u.src); gl.uniform1i(u.f, Math.max(1, Math.round(this.img.w / BLOOM1[0]))); this.quadDraw();
      this.blur(this.b1, 4);
      u = this.use("down", this.b2[0].fb, ...BLOOM2);
      this.tex(0, this.b1[0].t, u.src); gl.uniform1i(u.f, 4); this.quadDraw();
      this.blur(this.b2, 3);
      u = this.use("compose", null, this.canvas.width, this.canvas.height);
      this.tex(0, this.img.t, u.img); this.tex(1, this.b1[0].t, u.b1); this.tex(2, this.b2[0].t, u.b2);
      gl.uniform3f(u.bg, ...p.bg); gl.uniform1f(u.glow, p.glow); gl.uniform1f(u.lift, p.lift);
      gl.uniform1f(u.exposure, p.exposure); gl.uniform1f(u.fade, p.fade); gl.uniform1f(u.grainSeed, p.grainSeed);
      gl.uniform1f(u.gamma, 1.5); gl.uniform2f(u.center, ...p.center); gl.uniform2f(u.res, this.canvas.width, this.canvas.height);
      gl.uniform1f(u.scale, this.scale);
      this.quadDraw();
    }
    blur(pair, sigma) {
      const gl = this.gl;
      for (const [from, to, dir] of [[0, 1, [1, 0]], [1, 0, [0, 1]]]) {
        const u = this.use("blur", pair[to].fb, pair[to].w, pair[to].h);
        this.tex(0, pair[from].t, u.src); gl.uniform2f(u.dir, ...dir); gl.uniform1f(u.sigma, sigma); this.quadDraw();
      }
    }
  }

  global.Core = { W, H, Renderer, PointBatch };
})(window);
