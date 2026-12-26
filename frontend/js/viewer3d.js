// 3D inspection viewer: dependency-free WebGL2 (works offline, no build step).
//
// Each part is a 256x256 displaced surface textured with the photo. Height = subtle relief from
// image luminance (so the part looks physical) minus extra depth from the anomaly map, so defects
// form a visible crater. A finer normal map derived from the same height field gives surface detail.
// Lighting: warm key light (adjustable angle) + cool fill + sky/ground ambient + GGX-style specular,
// ACES tone mapping, sRGB output. A studio floor with soft contact shadows and a fog falloff into a
// vignette background. Defect regions get animated glowing outlines in 3D and HTML labels that follow
// the camera; clicking a label focuses the camera on it.

const N = 256;                // vertices per side
const BASE = 0.09;            // tile thickness (floor sits at y = -BASE)
const FOV = 35 * Math.PI / 180;

// ------------------------------------------------------------------ tiny mat4 helpers (column-major)
const m4 = {
  persp(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  },
  lookAt(e, t, up = [0, 1, 0]) {
    let z = norm(sub(e, t)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
  },
  mul(a, b) {
    const o = new Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
    }
    return o;
  },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const lerp = (a, b, t) => a + (b - a) * t;

// ------------------------------------------------------------------ shaders
const PART_VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aGrid;
uniform mat4 uVP;
uniform vec3 uOffset;
uniform vec2 uSize;
uniform sampler2D uPhoto, uHeat;
uniform float uRelief, uDefect, uLift;
out vec2 vUv; out vec3 vWorld; out float vSide;
float heightAt(vec2 uv) {
  float lum = dot(textureLod(uPhoto, uv, 3.0).rgb, vec3(0.299, 0.587, 0.114));
  float an = textureLod(uHeat, uv, 2.0).a;
  return max(uRelief * (lum - 0.35) * 0.05 - uDefect * smoothstep(0.25, 0.9, an) * 0.045, -0.08);
}
void main() {
  vec2 uv = aGrid;
  bool border = aGrid.x <= 0.0 || aGrid.y <= 0.0 || aGrid.x >= 1.0 || aGrid.y >= 1.0;
  float h = border ? -${BASE.toFixed(3)} : heightAt(uv) + uLift;
  vec3 p = vec3((uv.x - 0.5) * uSize.x, h, (uv.y - 0.5) * uSize.y) + uOffset;
  vUv = uv; vWorld = p; vSide = border ? 1.0 : 0.0;
  gl_Position = uVP * vec4(p, 1.0);
}`;

const PART_FS = `#version 300 es
precision highp float;
in vec2 vUv; in vec3 vWorld; in float vSide;
uniform sampler2D uPhoto, uHeat;
uniform vec3 uEye, uLightDir, uAccent;
uniform vec2 uSize, uTexel;
uniform float uRelief, uDefect, uHeatOpacity, uTime, uWire, uFogNear, uFogFar, uMarkers;
uniform int uMode, uBoxCount;
uniform vec4 uBoxes[8];
out vec4 outColor;
vec3 toLin(vec3 c) { return pow(c, vec3(2.2)); }
float hFine(vec2 uv) {
  float lum = dot(textureLod(uPhoto, uv, 0.6).rgb, vec3(0.299, 0.587, 0.114));
  float an = textureLod(uHeat, uv, 1.0).a;
  return max(uRelief * (lum - 0.35) * 0.05 - uDefect * smoothstep(0.25, 0.9, an) * 0.045, -0.08);
}
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
void main() {
  if (uWire > 0.5) { outColor = vec4(uAccent * 0.9, 0.55); return; }
  vec3 V = normalize(uEye - vWorld);
  vec3 n; vec3 albedo; float rough; float metal;
  vec4 heat = texture(uHeat, vUv);
  float an = heat.a;
  vec3 heatC = toLin(heat.rgb);
  if (vSide > 0.001) {                       // tile walls: dark anodised metal
    n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
    if (dot(n, V) < 0.0) n = -n;
    albedo = vec3(0.035, 0.04, 0.05); rough = 0.35; metal = 0.6;
  } else {
    vec2 e = uTexel * 1.5;
    float hl = hFine(vUv - vec2(e.x, 0.0)), hr = hFine(vUv + vec2(e.x, 0.0));
    float hu = hFine(vUv - vec2(0.0, e.y)), hd = hFine(vUv + vec2(0.0, e.y));
    n = normalize(vec3(-(hr - hl) / (2.0 * e.x * uSize.x), 1.0, -(hd - hu) / (2.0 * e.y * uSize.y)));
    vec3 photo = toLin(texture(uPhoto, vUv).rgb);
    if (uMode == 0) albedo = photo;
    else if (uMode == 1) albedo = mix(photo, heatC, smoothstep(0.3, 0.65, an) * uHeatOpacity);
    else albedo = mix(photo * 0.15, heatC, 0.35 + 0.65 * uHeatOpacity);
    rough = 0.5; metal = 0.15;
  }
  // lights
  vec3 L1 = normalize(uLightDir), L2 = normalize(vec3(-uLightDir.x, 0.55, -uLightDir.z));
  vec3 col = vec3(0.0);
  float a2 = rough * rough * rough * rough;
  vec3 F0 = mix(vec3(0.04), albedo, metal);
  for (int i = 0; i < 2; i++) {
    vec3 L = i == 0 ? L1 : L2;
    vec3 lc = i == 0 ? vec3(1.0, 0.96, 0.9) * 3.2 : vec3(0.55, 0.7, 1.0) * 0.9;
    vec3 H = normalize(L + V);
    float NdL = max(dot(n, L), 0.0), NdH = max(dot(n, H), 0.0), NdV = max(dot(n, V), 0.001);
    float d = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * d * d);
    float k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float G = (NdV / (NdV * (1.0 - k) + k)) * (NdL / (NdL * (1.0 - k) + k));
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    vec3 spec = D * G * F / (4.0 * NdV * NdL + 0.001);
    vec3 kd = (1.0 - F) * (1.0 - metal);
    col += (kd * albedo / 3.14159 + spec) * lc * NdL;
  }
  vec3 sky = vec3(0.32, 0.4, 0.55), ground = vec3(0.06, 0.055, 0.05);
  col += albedo * mix(ground, sky, n.y * 0.5 + 0.5) * 0.55;
  col += pow(1.0 - max(dot(n, V), 0.0), 4.0) * vec3(0.25, 0.4, 0.6) * 0.35;   // rim
  if (vSide < 0.001) {
    // defect glow pulse
    if (uMode != 0) col += heatC * smoothstep(0.45, 0.85, an) * uHeatOpacity * (0.18 + 0.14 * sin(uTime * 2.6));
    // animated outlines around detected regions
    if (uMarkers > 0.5) for (int k = 0; k < 8; k++) {
      if (k >= uBoxCount) break;
      vec4 b = uBoxes[k];
      vec2 c = (b.xy + b.zw) * 0.5, hs = (b.zw - b.xy) * 0.5 + 0.012;
      vec2 q = abs(vUv - c) - hs;
      float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
      float pulse = 0.65 + 0.35 * sin(uTime * 4.0 - float(k));
      float dash = step(0.35, fract((vUv.x + vUv.y) * 60.0 - uTime * 1.5));
      col += uAccent * exp(-abs(sd) * 320.0) * 2.4 * pulse * (0.55 + 0.45 * dash);
      col += uAccent * exp(-abs(sd) * 60.0) * 0.12 * pulse;
    }
  }
  col = aces(col * 1.05);
  col = pow(col, vec3(1.0 / 2.2));
  float fog = smoothstep(uFogNear, uFogFar, length(vWorld.xz));
  col = mix(col, vec3(0.05, 0.06, 0.075), fog);
  outColor = vec4(col * (1.0 - fog * 0.8), 1.0 - fog * 0.8);
}`;

const FLOOR_VS = `#version 300 es
layout(location=0) in vec2 aPos;
uniform mat4 uVP;
out vec3 vWorld;
void main() { vWorld = vec3(aPos.x, -${(BASE + 0.0005).toFixed(4)}, aPos.y); gl_Position = uVP * vec4(vWorld, 1.0); }`;

const FLOOR_FS = `#version 300 es
precision highp float;
in vec3 vWorld;
uniform vec4 uParts[2];      // xy = offset.xz, zw = half size
uniform float uPartOn[2];
uniform vec3 uLightDir, uAccent;
out vec4 outColor;
float sdBox(vec2 p, vec2 b) { vec2 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0); }
void main() {
  vec2 p = vWorld.xz;
  float r = length(p);
  vec3 col = vec3(0.03, 0.035, 0.045) + vec3(0.05, 0.06, 0.08) * exp(-r * r * 0.5);
  vec2 g = abs(fract(p * 4.0 - 0.5) - 0.5) / fwidth(p * 4.0);
  col += vec3(0.035, 0.05, 0.07) * (1.0 - min(min(g.x, g.y), 1.0)) * exp(-r * 0.6);
  vec2 shift = -normalize(uLightDir.xz + 1e-4) * 0.06;
  for (int i = 0; i < 2; i++) {
    if (uPartOn[i] < 0.5) continue;
    float sd = sdBox(p - uParts[i].xy - shift, uParts[i].zw);
    col *= 1.0 - 0.7 * (1.0 - smoothstep(-0.03, 0.22, sd));
    float sd0 = sdBox(p - uParts[i].xy, uParts[i].zw);
    col += uAccent * exp(-abs(sd0) * 70.0) * 0.18;
  }
  float a = 1.0 - smoothstep(1.4, 4.2, r);
  outColor = vec4(col * a, a);
}`;

// ------------------------------------------------------------------ renderer
function compile(gl, vs, fs) {
  const mk = (type, src) => {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = new Proxy({}, { get: (c, k) => (k in c ? c[k] : (c[k] = gl.getUniformLocation(p, k))) });
  return { p, u };
}

export class Inspection3D {
  constructor(stage, { mini = false } = {}) {
    this.stage = stage; this.mini = mini;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'v3d-canvas';
    this.overlay = document.createElement('div');
    this.overlay.className = 'v3d-overlay';
    stage.append(this.canvas, this.overlay);
    stage.viewer3d = this;   // handy for debugging from the console
    const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    this.part = compile(gl, PART_VS, PART_FS);
    this.floor = compile(gl, FLOOR_VS, FLOOR_FS);
    this._buildGeometry();
    this.parts = [null, null];      // {photo, heat, size:[sx,sz], boxes, regions, title, offset:[x,z]}
    this.params = { depth: 1, heatOpacity: 0.85, light: 35, mode: 1, wire: false, autoRotate: mini, markers: true };
    this.cam = { yaw: 0.0, pitch: 0.62, dist: 1.9, target: [0, 0, 0] };
    this.slots = [{ x: 0, on: 1 }, { x: 2.6, on: 0 }];
    this.tweens = [];
    this.t0 = performance.now();
    this.visible = true;
    this._bindInput();
    this._ro = new ResizeObserver(() => this._resize()); this._ro.observe(stage);
    this._io = new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; }); this._io.observe(stage);
    this._resize();
    this._raf = requestAnimationFrame(this._frame);
  }

  _buildGeometry() {
    const gl = this.gl;
    const grid = new Float32Array(N * N * 2);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { grid[(j * N + i) * 2] = i / (N - 1); grid[(j * N + i) * 2 + 1] = j / (N - 1); }
    const tri = new Uint16Array((N - 1) * (N - 1) * 6);
    let k = 0;
    for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) {
      const a = j * N + i, b = a + 1, c = a + N, d = c + 1;
      tri.set([a, c, b, b, c, d], k); k += 6;
    }
    const lines = [];
    for (let j = 1; j < N - 1; j += 4) for (let i = 1; i < N - 2; i++) lines.push(j * N + i, j * N + i + 1);
    for (let i = 1; i < N - 1; i += 4) for (let j = 1; j < N - 2; j++) lines.push(j * N + i, (j + 1) * N + i);
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    this.vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo); gl.bufferData(gl.ARRAY_BUFFER, grid, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, tri, gl.STATIC_DRAW);
    this.triCount = tri.length;
    this.lineVao = gl.createVertexArray(); gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.lbo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.lbo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(lines), gl.STATIC_DRAW);
    this.lineCount = lines.length;
    this.floorVao = gl.createVertexArray(); gl.bindVertexArray(this.floorVao);
    this.fbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.fbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-6, -6, 6, -6, -6, 6, 6, 6]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.blank = this._tex(null);
  }

  _tex(img) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    if (img) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      const ext = gl.getExtension('EXT_texture_filter_anisotropic');
      if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([40, 44, 52, 0]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  /** slot 0 = inspected part, slot 1 = good reference.
   *  spec: {imageUrl, heatUrl, size:[w,h], regions:[{bbox,label}], title, tone:'bad'|'good'} */
  async setPart(slot, spec) {
    const load = url => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(`Could not load ${url}`)); im.src = url; });
    const [photo, heat] = await Promise.all([load(spec.imageUrl), load(spec.heatUrl)]);
    if (this.disposed) return;
    const [w, h] = spec.size || [photo.naturalWidth, photo.naturalHeight];
    const asp = w / h, size = asp >= 1 ? [1, 1 / asp] : [asp, 1];
    const old = this.parts[slot];
    if (old) { this.gl.deleteTexture(old.photo); this.gl.deleteTexture(old.heat); old.labels.forEach(l => l.remove()); }
    const boxes = (spec.regions || []).slice(0, 8).map(r => { const [x, y, bw, bh] = r.bbox; return [x / w, y / h, (x + bw) / w, (y + bh) / h]; });
    const labels = (spec.regions || []).slice(0, 8).map((r, i) => {
      const d = document.createElement('button');
      d.className = 'v3d-marker'; d.type = 'button';
      d.innerHTML = `<span class="ring"></span><span class="lbl"><b>${i + 1}</b> ${r.label || 'Defect region'}</span>`;
      d.addEventListener('pointerdown', e => e.stopPropagation());
      d.addEventListener('click', e => { e.stopPropagation(); this.focusRegion(slot, i); });
      this.overlay.append(d);
      return d;
    });
    const tag = document.createElement('div');
    tag.className = `v3d-tag ${spec.tone || ''}`; tag.innerHTML = spec.title || '';
    this.overlay.append(tag);
    labels.push(tag);
    this.parts[slot] = { photo: this._tex(photo), heat: this._tex(heat), size, boxes, labels, tag, texel: [1 / w, 1 / h] };
  }

  setMode(mode, animate = true) {           // 'damaged' | 'good' | 'both'
    this.modeName = mode;
    const target = { damaged: [[0, 1], [2.6, 0]], good: [[-2.6, 0], [0, 1]], both: [[-0.62, 1], [0.62, 1]] }[mode];
    target.forEach(([x, on], i) => {
      const s = this.slots[i];
      if (on) s.on = 1;
      this._tween(s, 'x', x, animate ? 900 : 0, () => { s.on = on; });
    });
    this._tween(this.cam, 'dist', this._fitDist(mode), animate ? 900 : 0);
    this._tweenVec(this.cam.target, [0, 0, 0], animate ? 900 : 0);
  }

  _fitDist(mode) {
    // distance that frames one part (or both side by side) for the current canvas aspect
    const t = Math.tan(FOV / 2), asp = (this.w || 4) / (this.h || 3);
    const halfW = mode === 'both' ? 1.28 : 0.62, halfH = 0.62;
    return Math.max(halfH / t, halfW / (t * asp)) * (this.mini ? 0.82 : 1.02);
  }

  focusRegion(slot, i) {
    const p = this.parts[slot]; if (!p) return;
    const b = p.boxes[i], s = this.slots[slot];
    const cx = ((b[0] + b[2]) / 2 - 0.5) * p.size[0] + s.x, cz = ((b[1] + b[3]) / 2 - 0.5) * p.size[1];
    const extent = Math.max(b[2] - b[0], b[3] - b[1]);
    this._tweenVec(this.cam.target, [cx, 0, cz], 800);
    this._tween(this.cam, 'dist', Math.max(0.62, Math.min(0.95, extent * 2.6)), 800);
    this._tween(this.cam, 'pitch', 0.75, 800);
    this.params.autoRotate = false; this.onAutoRotateChange?.(false);
  }

  resetView() {
    this._tween(this.cam, 'yaw', 0, 700); this._tween(this.cam, 'pitch', 0.62, 700);
    this._tween(this.cam, 'dist', this._fitDist(this.modeName), 700);
    this._tweenVec(this.cam.target, [0, 0, 0], 700);
  }

  screenshot(name = 'inspection_3d.png') {
    this._draw();
    this.canvas.toBlob(b => {
      const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(b), download: name });
      a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    }, 'image/png');
  }

  _tween(obj, key, to, dur, done) {
    this.tweens = this.tweens.filter(t => !(t.obj === obj && t.key === key));
    if (!dur) { obj[key] = to; done?.(); return; }
    this.tweens.push({ obj, key, from: obj[key], to, start: performance.now(), dur, done });
  }
  _tweenVec(v, to, dur) { to.forEach((x, i) => this._tween(v, i, x, dur)); }

  _bindInput() {
    const c = this.canvas, ptrs = new Map();
    let last = null, pinch = 0;
    this.interacting = false;
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => {
      c.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      last = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
      this.interacting = true; this.tweens = this.tweens.filter(t => t.obj !== this.cam && t.obj !== this.cam.target);
    });
    c.addEventListener('pointermove', e => {
      if (!ptrs.has(e.pointerId)) return;
      const prev = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) this.cam.dist = Math.min(6, Math.max(0.35, this.cam.dist * pinch / d));
        pinch = d; return;
      }
      const dx = e.clientX - prev[0], dy = e.clientY - prev[1];
      if (last?.pan) this._pan(dx, dy);
      else { this.cam.yaw -= dx * 0.006; this.cam.pitch = Math.min(1.5, Math.max(0.08, this.cam.pitch + dy * 0.005)); }
    });
    const up = e => { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = 0; if (!ptrs.size) this.interacting = false; };
    c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
    c.addEventListener('wheel', e => {
      if (this.mini) return;
      e.preventDefault();
      this.cam.dist = Math.min(6, Math.max(0.35, this.cam.dist * Math.exp(e.deltaY * 0.0012)));
    }, { passive: false });
    c.addEventListener('dblclick', () => this.resetView());
  }

  _pan(dx, dy) {
    const s = this.cam.dist * 0.0012, cy = Math.cos(this.cam.yaw), sy = Math.sin(this.cam.yaw);
    const t = this.cam.target;
    t[0] += (-dx * cy - dy * sy) * s;
    t[2] += (dx * sy - dy * cy) * s;
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, this.mini ? 1.5 : 2);
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    if (!w || !h) return;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.canvas.style.width = `${w}px`; this.canvas.style.height = `${h}px`;
    this.w = w; this.h = h;
  }

  _frame = now => {
    if (this.disposed) return;
    if (!this.canvas.isConnected) { this.dispose(); return; }
    this._raf = requestAnimationFrame(this._frame);
    const dt = Math.min(0.05, (now - (this._last || now)) / 1000); this._last = now;
    this.tweens = this.tweens.filter(t => {
      const k = Math.min(1, (now - t.start) / t.dur);
      t.obj[t.key] = lerp(t.from, t.to, ease(k));
      if (k >= 1) { t.done?.(); return false; }
      return true;
    });
    if (this.params.autoRotate && !this.interacting) this.cam.yaw += dt * 0.25;
    if (this.visible || this.tweens.length) this._draw();
  };

  _draw() {
    const gl = this.gl, P = this.params, cam = this.cam;
    if (!this.w) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const t = cam.target;
    const eye = [t[0] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw), t[1] + cam.dist * Math.sin(cam.pitch), t[2] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw)];
    const vp = m4.mul(m4.persp(FOV, this.w / this.h, 0.05, 30), m4.lookAt(eye, t));
    this.vp = vp;
    const la = P.light * Math.PI / 180, light = [Math.sin(la) * 0.75, 0.82, Math.cos(la) * 0.75];
    const accent = [0.2, 0.72, 1.0];
    const time = (performance.now() - this.t0) / 1000;

    // floor
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.floor.p);
    const fu = this.floor.u;
    gl.uniformMatrix4fv(fu.uVP, false, vp);
    gl.uniform3fv(fu.uLightDir, light); gl.uniform3fv(fu.uAccent, accent);
    const pv = [], on = [];
    this.parts.forEach((p, i) => { const s = this.slots[i]; pv.push(s.x, 0, (p?.size[0] || 1) / 2, (p?.size[1] || 1) / 2); on.push(p && s.on ? 1 : 0); });
    gl.uniform4fv(fu['uParts[0]'], pv); gl.uniform1fv(fu['uPartOn[0]'], on);
    gl.bindVertexArray(this.floorVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // parts
    gl.useProgram(this.part.p);
    const u = this.part.u;
    gl.uniformMatrix4fv(u.uVP, false, vp);
    gl.uniform3fv(u.uEye, eye); gl.uniform3fv(u.uLightDir, light); gl.uniform3fv(u.uAccent, accent);
    gl.uniform1f(u.uRelief, P.depth); gl.uniform1f(u.uDefect, P.depth);
    gl.uniform1f(u.uHeatOpacity, P.heatOpacity); gl.uniform1f(u.uTime, time);
    gl.uniform1f(u.uFogNear, 1.6); gl.uniform1f(u.uFogFar, 4.2);
    gl.uniform1f(u.uMarkers, P.markers ? 1 : 0);
    gl.uniform1i(u.uMode, P.mode); gl.uniform1i(u.uPhoto, 0); gl.uniform1i(u.uHeat, 1);
    this.parts.forEach((p, i) => {
      const s = this.slots[i];
      if (!p || !s.on) return;
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.photo);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.heat);
      gl.uniform3fv(u.uOffset, [s.x, 0, 0]); gl.uniform2fv(u.uSize, p.size); gl.uniform2fv(u.uTexel, p.texel);
      gl.uniform1i(u.uBoxCount, p.boxes.length);
      if (p.boxes.length) gl.uniform4fv(u['uBoxes[0]'], p.boxes.flat());
      gl.uniform1f(u.uWire, 0); gl.uniform1f(u.uLift, 0);
      gl.disable(gl.BLEND);
      gl.bindVertexArray(this.vao); gl.drawElements(gl.TRIANGLES, this.triCount, gl.UNSIGNED_SHORT, 0);
      if (P.wire) {
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1f(u.uWire, 1); gl.uniform1f(u.uLift, 0.0025);
        gl.bindVertexArray(this.lineVao); gl.drawElements(gl.LINES, this.lineCount, gl.UNSIGNED_SHORT, 0);
      }
    });
    gl.bindVertexArray(null);
    this._placeLabels(vp);
  }

  _project(vp, p) {
    const x = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
    const y = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
    const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
    if (w <= 0.01) return null;
    return [(x / w * 0.5 + 0.5) * this.w, (1 - (y / w * 0.5 + 0.5)) * this.h, w];
  }

  _placeLabels(vp) {
    this.parts.forEach((p, i) => {
      if (!p) return;
      const s = this.slots[i], vis = s.on && Math.abs(s.x) < 1.6;
      p.boxes.forEach((b, k) => {
        const el = p.labels[k];
        const q = vis && this.params.markers && this._project(vp, [((b[0] + b[2]) / 2 - 0.5) * p.size[0] + s.x, 0.03, ((b[1] + b[3]) / 2 - 0.5) * p.size[1]]);
        if (!q) { el.style.display = 'none'; return; }
        el.style.display = '';
        el.style.transform = `translate(${q[0].toFixed(1)}px, ${q[1].toFixed(1)}px)`;
        el.style.zIndex = String(1000 - Math.round(q[2] * 100));
        el.classList.toggle('flip', q[0] > this.w - 170);
      });
      const q = vis && this._project(vp, [s.x, 0, -p.size[1] / 2 - 0.06]);
      if (!q) { p.tag.style.display = 'none'; return; }
      p.tag.style.display = '';
      p.tag.style.transform = `translate(${q[0].toFixed(1)}px, ${q[1].toFixed(1)}px)`;
    });
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this._raf);
    this._ro.disconnect(); this._io.disconnect();
    const gl = this.gl;
    this.parts.forEach(p => { if (p) { gl.deleteTexture(p.photo); gl.deleteTexture(p.heat); } });
    [this.vbo, this.ibo, this.lbo, this.fbo].forEach(b => gl.deleteBuffer(b));
    [this.vao, this.lineVao, this.floorVao].forEach(v => gl.deleteVertexArray(v));
    gl.deleteTexture(this.blank);
    gl.deleteProgram(this.part.p); gl.deleteProgram(this.floor.p);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

export function webglAvailable() {
  try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; }
}
