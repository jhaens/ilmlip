// ILMlip Playground 3D viewer: raw WebGL2, no dependencies. API: VIEWER.md.
// Element data: symbols, Jmol colours, Cordero and Bondi radii (as in ase.data).
const SYM = 'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm'.split(' ');
const HEX = 'ffffffd9ffffcc80ffc2ff00ffb5b59090903050f8ff0d0d90e050b3e3f5ab5cf28aff00bfa6a6f0c8a0ff8000ffff301ff01f80d1e38f40d43dff00e6e6e6bfc2c7a6a6ab8a99c79c7ac7e06633f090a050d050c880337d80b0c28f8f668f8fbd80e3ffa100a629295cb8d1702eb000ff0094ffff94e0e073c2c954b5b53b9e9e248f8f0a7d8c006985c0c0c0ffd98fa675736680809e63b5d47a00940094429eb057178f00c90070d4ffffffc7d9ffc7c7ffc7a3ffc78fffc761ffc745ffc730ffc71fffc700ff9c00e67500d45200bf3800ab244dc2ff4da6ff2194d6267dab266696175487d0d0e0ffd123b8b8d0a6544d5759619e4fb5ab5c00754f45428296420066007d0070abfa00baff00a1ff008fff0080ff006bff545cf2785ce3';
const COV = [.31,.28,1.28,.96,.84,.76,.71,.66,.57,.58,1.66,1.41,1.21,1.11,1.07,1.05,1.02,1.06,2.03,1.76,1.7,1.6,1.53,1.39,1.39,1.32,1.26,1.24,1.32,1.22,1.22,1.2,1.19,1.2,1.2,1.16,2.2,1.95,1.9,1.75,1.64,1.54,1.47,1.46,1.42,1.39,1.45,1.44,1.42,1.39,1.39,1.38,1.39,1.4,2.44,2.15,2.07,2.04,2.03,2.01,1.99,1.98,1.98,1.96,1.94,1.92,1.92,1.89,1.9,1.87,1.87,1.75,1.7,1.62,1.51,1.44,1.41,1.36,1.36,1.32,1.45,1.46,1.48,1.4,1.5,1.5,2.6,2.21,2.15,2.06,2,1.96,1.9,1.87,1.8,1.69];
const VDW = [1.2,1.4,1.82,1.53,1.92,1.7,1.55,1.52,1.47,1.54,2.27,1.73,1.84,2.1,1.8,1.8,1.75,1.88,2.75,2.31,2,2,2,2,2,2,2,1.63,1.4,1.39,1.87,2.11,1.85,1.9,1.85,2.02,3.03,2.49,2,2,2,2,2,2,2,1.63,1.72,1.58,1.93,2.17,2.06,2.06,1.98,2.16,3.43,2.49,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1.75,1.66,1.55,1.96,2.02,2.07,1.97,2.02,2.2,3.48,2.83,2,2,2,1.86,2,2,2,2];
const col = (z) => { const k = HEX.substr(6 * (z - 1), 6); return k.length < 6 ? [.6, .6, .6] : [0, 2, 4].map((o) => parseInt(k.substr(o, 2), 16) / 255); };
const cov = (z) => COV[z - 1] || 1.4, vdw = (z) => VDW[z - 1] || 2;
const ACC = [0.482, 0.431, 0.941]; // #7b6ef0
const AXL = [[0.69, 0.23, 0.18], [0.12, 0.48, 0.27], [0.18, 0.37, 0.75]], AXD = [[1, 0.54, 0.5], [0.44, 0.83, 0.6], [0.48, 0.65, 1]]; // a, b, c
const lum = (c) => { const f = (x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4); return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
const contrast = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
const GREY = [0.62, 0.64, 0.68];

// per style: ball radius, stick radius, bonds, grey mix, shading
const STYLES = {
  clean: { ball: (z) => 0.25 + 0.3 * cov(z), stick: 0.11, bonds: 1, grey: 0.55, mode: 0 },
  spacefill: { ball: (z) => 0.85 * vdw(z), stick: 0, bonds: 0, grey: 0, mode: 0 },
  licorice: { ball: () => 0.16, stick: 0.16, bonds: 1, grey: 0, mode: 0, lone: 0.4 },
  paper: { ball: (z) => 0.2 + 0.22 * cov(z), stick: 0.07, bonds: 1, grey: 0.5, mode: 1 },
  wireframe: { ball: () => 0.3, stick: 0, bonds: 1, grey: 0, mode: 2 }, // bond lines and atom points only
};
const ALIAS = { 'ball-stick': 'clean', wire: 'wireframe', stick: 'licorice' };

const FOV = 0.5236; // 30 degrees
const COMMON = `#version 300 es
precision highp float;
uniform mat3 uR; uniform vec3 uC; uniform float uD, uOrtho, uMode, uRs, uFog; uniform mat4 uP;
uniform vec3 uBg, uInk, uAcc; uniform vec2 uPx; // uPx: pixels per view unit at unit depth, outline width in px
vec3 view(vec3 p) { vec3 v = uR * (p - uC); v.z -= uD; return v; }`;
const SPH_VS = COMMON + `
layout(location=0) in vec4 iA; layout(location=1) in vec4 iB;
out vec3 vQ; flat out vec4 vCR; flat out vec4 vB;
void main() {
  vec3 c = view(iA.xyz); vec2 k = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.;
  vQ = c + vec3(k * iA.w * 1.3, iA.w); vCR = vec4(c, iA.w); vB = iB;
  gl_Position = uP * vec4(vQ, 1);
}`;
const CYL_VS = COMMON + `
layout(location=0) in vec3 m; layout(location=1) in vec4 iA; layout(location=2) in vec4 iB; layout(location=3) in vec3 iC;
out vec3 vN; out vec3 vP; out vec3 vC; out float vR;
void main() {
  vec3 a = view(iA.xyz), b = view(iB.xyz), ax = b - a; float L = max(length(ax), 1e-6); vec3 u = ax / L;
  vec3 e1 = normalize(cross(u, abs(u.z) > .9 ? vec3(1, 0, 0) : vec3(0, 0, 1))), e2 = cross(u, e1);
  vec3 rad = m.x * e1 + m.y * e2; vec3 p = mix(a, b, m.z) + mix(iA.w, iB.w, m.z) * rad;
  vN = normalize(rad + u * (iA.w - iB.w) / L); vR = mix(iA.w, iB.w, m.z); vP = p; vC = iC; gl_Position = uP * vec4(p, 1);
}`;
const SHADE = `
out vec4 o;
vec4 shade(vec3 n, vec3 p, vec3 base, float sel, float rad) {
  vec3 V = uOrtho > .5 ? vec3(0, 0, 1) : normalize(-p);
  if (dot(n, V) < 0.) { if (sel < -.5) discard; n = -n; } // tube interiors are not drawn
  float nz = clamp(dot(n, V), 0., 1.); vec3 L = normalize(vec3(-.4, .6, .7)), c;
  float dif = max(dot(n, L), 0.);
  if (uMode < .5) {
    c = base * (mix(.42, .64, .5 + .5 * n.y) + .5 * dif) * (sel < -.5 ? 1. : mix(.8, 1., smoothstep(0., .45, nz)));
    c += .05 * pow(max(dot(reflect(-L, n), V), 0.), 24.);
  } else {
    c = mix(base, uBg, .3) * (.92 + .08 * dif);
    float rpx = rad * uPx.x / (uOrtho > .5 ? uD : -p.z), e = min(.85, sqrt(2. * uPx.y / max(rpx, 1.)));
    c = mix(uInk, c, smoothstep(e * .8, e, nz));
  }
  if (sel > .5) { c = mix(c, uAcc, .22); c = mix(uAcc, c, smoothstep(.3, .38, nz)); }
  float fg = clamp((-p.z - (uD - uRs)) / (2. * uRs), 0., 1.);
  return vec4(mix(c, uBg, .5 * fg * uFog), 1);
}`;
const SPH_FS = COMMON + SHADE + `
in vec3 vQ; flat in vec4 vCR; flat in vec4 vB;
void main() {
  bool ort = uOrtho > .5; vec3 O = ort ? vec3(vQ.xy, 0.) : vec3(0.), D = ort ? vec3(0, 0, -1.) : normalize(vQ);
  vec3 oc = O - vCR.xyz; float b = dot(oc, D), h = b * b - dot(oc, oc) + vCR.w * vCR.w;
  if (h < 0.) discard;
  vec3 p = O + D * (-b - sqrt(h)); vec4 q = uP * vec4(p, 1);
  gl_FragDepth = q.z / q.w * .5 + .5;
  o = shade((p - vCR.xyz) / vCR.w, p, vB.rgb, vB.a, vCR.w);
}`;
const LINE_VS = COMMON + `
layout(location=0) in vec4 aP; layout(location=1) in vec4 aC; uniform float uPt;
out vec4 vC; out float vT;
void main() { vC = aC; vT = aP.w; gl_PointSize = uPt; gl_Position = uP * vec4(view(aP.xyz), 1); }`;
const LINE_FS = COMMON + `
in vec4 vC; in float vT; uniform float uPt; out vec4 o;
void main() {
  if (uPt > 0.) { vec2 q = gl_PointCoord * 2. - 1.; if (dot(q, q) > 1.) discard; }
  if (vT >= 0. && fract(vT / 0.4) > 0.6) discard;
  o = vC;
}`;
const CYL_FS = COMMON + SHADE + `
in vec3 vN; in vec3 vP; in vec3 vC; in float vR;
void main() { o = shade(normalize(vN), vP, vC, -1., vR); }`;

const CSS = `.mv{position:relative;overflow:hidden;touch-action:none;user-select:none;--mv-fg:#1d2129;--mv-bg:#fff;--mv-line:#d8dbe2}
.mv.mv{border:0;outline:0}.mv canvas{position:absolute;inset:0;width:100%;height:100%;display:block;border:0;outline:none;touch-action:none}
.mv .mv-t{position:absolute;pointer-events:none;font:12px system-ui,sans-serif;padding:2px 7px;border-radius:6px;background:var(--mv-bg);color:var(--mv-fg);box-shadow:0 1px 4px rgba(0,0,0,.18);white-space:nowrap;transform:translate(10px,10px);display:none;z-index:1}
.mv .mv-m{box-shadow:0 0 0 2px #7b6ef0;font-weight:600;transform:translate(-50%,-130%)}
.mv .mv-a{position:absolute;pointer-events:none;font:italic 600 12px system-ui,sans-serif;transform:translate(-50%,-110%);display:none}
.mv .mv-b{position:absolute;left:8px;top:8px;display:flex;gap:6px;align-items:center;z-index:2}
.mv button{font:12px system-ui,sans-serif;padding:3px 9px;border-radius:7px;border:0;background:var(--mv-bg);color:var(--mv-fg);cursor:pointer;box-shadow:0 1px 4px rgba(0,0,0,.18)}.mv button:hover{box-shadow:0 0 0 2px rgba(123,110,240,.6)}
.mv .mv-e{position:absolute;inset:0;display:grid;place-items:center;text-align:center;padding:16px;font:14px system-ui,sans-serif;color:var(--mv-fg)}`;

const NONMETAL = new Set([1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54]);   // two metals get no bond
const NOOP = ['photo', 'film', 'setMoveMode', 'setFrames', 'appendFrame', 'replaceLast', 'setFrame', 'clear', 'onFrame', 'setStyle', 'showForces', 'showCell', 'resetView', 'setDark', 'setAutoRotate', 'setOrthographic', 'play', 'pause', 'setFps', 'setLoop', 'setOverlay', 'fitTo', 'onPick', 'onView', 'onSelect', 'select'];

export function createViewer(host, opts = {}) {
  const { controls = true, onEdit, canEdit } = opts;
  if (!document.getElementById('mv-css')) { const s = document.createElement('style'); s.id = 'mv-css'; s.textContent = CSS; document.head.append(s); }
  host.classList.add('mv');
  const canvas = document.createElement('canvas');
  canvas.tabIndex = 0; canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', '3D structure view');
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: true });
  if (!gl) {
    const m = document.createElement('div'); m.className = 'mv-e';
    m.textContent = 'The 3D view needs WebGL 2, which this browser or device does not provide. Results and downloads still work.';
    host.append(m);
    const api = {};
    for (const k of NOOP) api[k] = () => api;
    return api;
  }
  host.prepend(canvas);

  const prog = (vs, fs) => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const k = gl.getActiveUniform(p, i).name; u[k] = gl.getUniformLocation(p, k); }
    return { p, u };
  };
  let PS, PC, PL, sBuf, cBuf, mBuf, iBuf, lBuf, oBuf, sVao, cVao, lVao, oVao, lost = false;

  // instance buffers: spheres, cylinders, the cylinder mesh (cos, sin, t)
  const mkVao = (setup) => { const v = gl.createVertexArray(); gl.bindVertexArray(v); setup(); gl.bindVertexArray(null); return v; };
  const inst = (loc, size, stride, off) => { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off); gl.vertexAttribDivisor(loc, 1); };
  let meshSides = 0, meshIdx = 0;
  const cylVao = (buf) => mkVao(() => {
    gl.bindBuffer(gl.ARRAY_BUFFER, mBuf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); inst(1, 4, 44, 0); inst(2, 4, 44, 16); inst(3, 3, 44, 32);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iBuf);
  });
  const setMesh = (n) => {
    if (n === meshSides) return; meshSides = n;
    const v = new Float32Array(6 * n), ix = new Uint16Array(6 * n);
    for (let k = 0; k < n; k++) {
      const a = 2 * Math.PI * k / n;
      v.set([Math.cos(a), Math.sin(a), 0, Math.cos(a), Math.sin(a), 1], 6 * k);
      const a0 = 2 * k, a1 = 2 * ((k + 1) % n);
      ix.set([a0, a0 + 1, a1, a1, a0 + 1, a1 + 1], 6 * k);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, mBuf); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
    gl.bindVertexArray(cVao); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ix, gl.STATIC_DRAW); gl.bindVertexArray(null); meshIdx = ix.length;
  };
  // programs, buffers and vertex arrays; again: after a lost context
  function initGL(again) {
    PS = prog(SPH_VS, SPH_FS); PC = prog(CYL_VS, CYL_FS); PL = prog(LINE_VS, LINE_FS);
    oBuf = gl.createBuffer(); sBuf = gl.createBuffer(); cBuf = gl.createBuffer(); mBuf = gl.createBuffer(); iBuf = gl.createBuffer(); lBuf = gl.createBuffer();
    sVao = mkVao(() => { gl.bindBuffer(gl.ARRAY_BUFFER, sBuf); inst(0, 4, 32, 0); inst(1, 4, 32, 16); });
    cVao = cylVao(cBuf);
    meshSides = 0; setMesh(14);
    // line, point and face vertices: xyz, dash coordinate (< 0: solid), rgba
    const lineVao = (buf) => mkVao(() => { gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16); });
    lVao = lineVao(lBuf); oVao = lineVao(oBuf);
    if (again) { fbo = undefined; cw = 0; built = false; }
  }
  initGL(false);
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); lost = true; });
  canvas.addEventListener('webglcontextrestored', () => { lost = false; initGL(true); draw(); });
  let nL = 0, nP = 0, nPs = 0, nF = 0;

  // growable CPU-side arrays
  const grow = (a, n) => (a.length >= n ? a : new Float32Array(Math.max(n, a.length * 2)));
  let sArr = new Float32Array(8 * 256), cArr = new Float32Array(44 * 1024), nS = 0, nC = 0;

  // state
  let frames = [], cur = 0, follow = true, style = 'clean', forces = false, cell = true, ortho = false, obBtn = null;
  let touched = false, R, C = [0, 0, 0], D = 10, Rs = 5, sel = [], fscale = 0, playing = null, fps = 20, loop = true, bg = [1, 1, 1], isDark = false;
  let frameCbs = [], dirty = false, built = false;
  let ov = null, ovSph = [], fitPts = null, pickCbs = [], viewCbs = [], selCbs = [];
  const defaultR = () => mul(rotX(-0.35), rotY(0.55));
  R = defaultR();

  function mul(a, b) { const r = []; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r.push(a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j]); return r; }
  function rotX(t) { const c = Math.cos(t), s = Math.sin(t); return [1, 0, 0, 0, c, -s, 0, s, c]; }
  function rotY(t) { const c = Math.cos(t), s = Math.sin(t); return [c, 0, s, 0, 1, 0, -s, 0, c]; }

  const cellOf = (f) => {
    if (!f.cell) return null;
    const c = Array.from(f.cell.flat ? f.cell.flat() : f.cell);
    return c.length === 9 && c.some((x) => x) ? c : null;
  };
  const inv3 = (m) => {
    const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = f * g - d * i, Cc = d * h - e * g, det = a * A + b * B + c * Cc;
    if (Math.abs(det) < 1e-9) return null;
    return [A, c * h - b * i, b * f - c * e, B, a * i - c * g, c * d - a * f, Cc, b * g - a * h, a * e - b * d].map((x) => x / det);
  };

  // directed neighbour pairs (i, j, cell shift) within covalent-radius cutoffs
  function findBonds(f) {
    const n = f.numbers.length, Z = f.numbers, P = f.positions, out = [];
    let rmax = 0; for (let i = 0; i < n; i++) rmax = Math.max(rmax, cov(Z[i]));
    const rc = 2 * rmax + 0.4, pbc = f.pbc ? Array.from(f.pbc, Boolean) : [false, false, false];
    let A = cellOf(f), per = pbc, org = [0, 0, 0];
    if (!A || !pbc.some(Boolean)) { per = [false, false, false]; A = null; }
    if (!A) {
      const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30];
      for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P[3 * i + k]); hi[k] = Math.max(hi[k], P[3 * i + k]); }
      A = [Math.max(hi[0] - lo[0], rc), 0, 0, 0, Math.max(hi[1] - lo[1], rc), 0, 0, 0, Math.max(hi[2] - lo[2], rc)]; // thin boxes (planar molecules) would need thousands of bins
      org = lo;
    }
    const Ai = inv3(A); if (!Ai) return out;
    // fractional s = Ai^T-ish: p = s * A (rows are lattice vectors) -> s = p * Ai
    const s = new Float64Array(3 * n), wi = new Int32Array(3 * n), lo = [0, 0, 0], hi = [1, 1, 1], nb = [1, 1, 1], hgt = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
      const x = P[3 * i] - org[0], y = P[3 * i + 1] - org[1], z = P[3 * i + 2] - org[2];
      s[3 * i + k] = x * Ai[k] + y * Ai[3 + k] + z * Ai[6 + k];
    }
    for (let k = 0; k < 3; k++) {
      const o = A.slice(3 * ((k + 1) % 3), 3 * ((k + 1) % 3) + 3), q = A.slice(3 * ((k + 2) % 3), 3 * ((k + 2) % 3) + 3), cr = [o[1] * q[2] - o[2] * q[1], o[2] * q[0] - o[0] * q[2], o[0] * q[1] - o[1] * q[0]];
      hgt[k] = Math.abs(A[3 * k] * cr[0] + A[3 * k + 1] * cr[1] + A[3 * k + 2] * cr[2]) / Math.hypot(...cr);
      if (per[k]) for (let i = 0; i < n; i++) { const w = -Math.floor(s[3 * i + k]); wi[3 * i + k] = w; s[3 * i + k] += w; }
      else { let a = 1e30, b = -1e30; for (let i = 0; i < n; i++) { a = Math.min(a, s[3 * i + k]); b = Math.max(b, s[3 * i + k]); } lo[k] = a; hi[k] = Math.max(b, a + rc / hgt[k]); }
      nb[k] = Math.max(1, Math.min(64, Math.floor((hi[k] - lo[k]) * hgt[k] / rc)));
    }
    const bin = new Int32Array(n), cnt = new Int32Array(nb[0] * nb[1] * nb[2] + 1), b3 = new Int32Array(3 * n);
    for (let i = 0; i < n; i++) {
      let id = 0;
      for (let k = 0; k < 3; k++) { const b = Math.min(nb[k] - 1, Math.max(0, Math.floor((s[3 * i + k] - lo[k]) / (hi[k] - lo[k]) * nb[k]))); b3[3 * i + k] = b; id = id * nb[k] + b; }
      bin[i] = id; cnt[id + 1]++;
    }
    for (let i = 0; i < cnt.length - 1; i++) cnt[i + 1] += cnt[i];
    const ord = new Int32Array(n), fill = cnt.slice(); for (let i = 0; i < n; i++) ord[fill[bin[i]]++] = i;
    const kk = [0, 1, 2].map((k) => Math.max(1, Math.ceil(rc / ((hi[k] - lo[k]) * hgt[k] / nb[k]) - 1e-9)));
    // wrapped Cartesian positions
    const W = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) W[3 * i + c] = P[3 * i + c] + wi[3 * i] * A[c] + wi[3 * i + 1] * A[3 + c] + wi[3 * i + 2] * A[6 + c];
    const t = [0, 0, 0], bn = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      for (let ox = -kk[0]; ox <= kk[0]; ox++) for (let oy = -kk[1]; oy <= kk[1]; oy++) for (let oz = -kk[2]; oz <= kk[2]; oz++) {
        let ok = true; const off = [ox, oy, oz];
        for (let k = 0; k < 3; k++) {
          const raw = b3[3 * i + k] + off[k];
          if (per[k]) { t[k] = Math.floor(raw / nb[k]); bn[k] = raw - t[k] * nb[k]; } else { t[k] = 0; bn[k] = raw; if (raw < 0 || raw >= nb[k]) ok = false; }
        }
        if (!ok) continue;
        const id = (bn[0] * nb[1] + bn[1]) * nb[2] + bn[2], tx = t[0] * A[0] + t[1] * A[3] + t[2] * A[6], ty = t[0] * A[1] + t[1] * A[4] + t[2] * A[7], tz = t[0] * A[2] + t[1] * A[5] + t[2] * A[8];
        for (let q = cnt[id]; q < cnt[id + 1]; q++) {
          const j = ord[q];
          if (j === i && !(t[0] || t[1] || t[2])) continue;
          if (!NONMETAL.has(Z[i]) && !NONMETAL.has(Z[j])) continue;       // metals get no sticks between each other
          const dx = W[3 * j] + tx - W[3 * i], dy = W[3 * j + 1] + ty - W[3 * i + 1], dz = W[3 * j + 2] + tz - W[3 * i + 2], d2 = dx * dx + dy * dy + dz * dz, cut = cov(Z[i]) + cov(Z[j]) + 0.4;
          if (d2 < cut * cut && d2 > 0.16) out.push(i, dx, dy, dz);
        }
      }
    }
    return out; // flat: atom, displacement to the neighbour (nearest image)
  }

  const acol = (i, z) => {
    const c = ov?.colors?.[i] || col(z), d = ov?.dim?.[i] || 0;
    return d ? c.map((x, k) => x + (bg[k] - x) * d) : c;
  };

  // photo of all frames in one: extra spheres along each atom's path (Catmull-Rom, so the sweep is smooth).
  // The path runs through the atom's position of now, crossing periodic boundaries the short way
  let trail = false;
  function sweep() {
    const f = frames[cur], n = f.numbers.length, cl = cellOf(f), Ai = cl && inv3(cl), pbc = f.pbc || [];
    const list = frames.filter((g) => g.numbers.length === n), at = list.indexOf(f), paths = [], out = [];
    out.moving = new Set();
    let total = 0;
    for (let i = 0; i < n; i++) {
      const q = [], go = (t, from) => {
        const a = list[from].positions, d = [0, 1, 2].map((k) => list[t].positions[3 * i + k] - a[3 * i + k]);
        if (Ai) {
          const s = [0, 1, 2].map((k) => (pbc[k] ? Math.round(d[0] * Ai[k] + d[1] * Ai[3 + k] + d[2] * Ai[6 + k]) : 0));
          for (let c = 0; c < 3; c++) d[c] -= s[0] * cl[c] + s[1] * cl[3 + c] + s[2] * cl[6 + c];
        }
        q[t] = d.map((x, k) => q[from][k] + x); total += Math.hypot(...d);
      };
      q[at] = [0, 1, 2].map((k) => f.positions[3 * i + k]);
      for (let t = at + 1; t < list.length; t++) go(t, t - 1);
      for (let t = at - 1; t >= 0; t--) go(t, t + 1);
      paths.push(q);
    }
    const step = Math.max(0.01, total / 30000);    // Angstrom between spheres (finer shows no ridges); the cap keeps a long MD drawable
    paths.forEach((q, i) => {
      const far = q.reduce((m, p) => Math.max(m, Math.hypot(...p.map((x, k) => x - q[at][k]))), 0);
      if (far < step) return;    // stays put
      if (far > 0.2) out.moving.add(i);    // Angstrom: more than the wobble of a bystander
      out.push([i, q[0]]);
      for (let t = 0; t + 1 < q.length; t++) {
        const a = q[Math.max(0, t - 1)], b = q[t], c = q[t + 1], d = q[Math.min(q.length - 1, t + 2)];
        const m = Math.ceil(Math.hypot(...c.map((x, k) => x - b[k])) / step);
        for (let j = 1; j <= m; j++) {
          const u = j / m;
          out.push([i, b.map((x, k) => x + 0.5 * u * (c[k] - a[k] + u * (2 * a[k] - 5 * x + 4 * c[k] - d[k] + u * (3 * (x - c[k]) + d[k] - a[k]))))]);
        }
      }
    });
    return out;
  }

  function build() {
    built = true; const f = frames[cur]; nS = nC = 0;
    if (!f) return;
    const n = f.numbers.length, Z = f.numbers, P = f.positions, st = STYLES[style], wire = st.mode === 2;
    const extra = trail && !wire ? sweep() : [];
    let bl = st.bonds && f.numbers.some((z) => NONMETAL.has(z)) ? findBonds(f) : [];
    if (trail === 'bare' && extra.moving?.size) {    // no stick on a moving atom: bonds among the others only
      const still = [...Z.keys()].filter((i) => !extra.moving.has(i));
      bl = findBonds({ ...f, numbers: still.map((i) => Z[i]), positions: still.flatMap((i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]]) });
      for (let k = 0; k < bl.length; k += 4) bl[k] = still[bl[k]];
    }
    const nbond = new Uint16Array(n); for (let k = 0; k < bl.length; k += 4) nbond[bl[k]]++;
    const stick = st.stick;
    sArr = grow(sArr, 8 * (n + extra.length));
    const ball = (k, i, p) => sArr.set([...p, st.lone && !nbond[i] ? st.lone : st.ball(Z[i]), ...acol(i, Z[i]), !trail && (sel.includes(i) || ov?.halo?.includes(i)) ? 1 : 0], 8 * k);
    for (let i = 0; i < n; i++) ball(i, i, [P[3 * i], P[3 * i + 1], P[3 * i + 2]]);
    extra.forEach(([i, p], k) => ball(n + k, i, p));
    nS = wire ? 0 : n + extra.length;
    setMesh(bl.length / 4 + n > 15000 ? 6 : 14);
    const fl = forces && !trail && f.forces, cl = cell && cellOf(f);
    cArr = grow(cArr, 11 * (bl.length / 4 + (fl ? 2 * n : 0) + (ov ? (ov.edges?.length || 0) + 2 * (ov.arrows?.length || 0) : 0) + 8));
    const put = (a, ra, b, rb, c) => { cArr.set([a[0], a[1], a[2], ra, b[0], b[1], b[2], rb, c[0], c[1], c[2]], 11 * nC++); };
    if (!wire) for (let k = 0; k < bl.length; k += 4) {
      const i = bl[k], c = acol(i, Z[i]), g = st.grey, p = [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
      put(p, stick, [p[0] + bl[k + 1] / 2, p[1] + bl[k + 2] / 2, p[2] + bl[k + 3] / 2], stick, [c[0] + (GREY[0] - c[0]) * g, c[1] + (GREY[1] - c[1]) * g, c[2] + (GREY[2] - c[2]) * g]);
    }
    if (fl) {
      const F = f.forces, hr = st.mode ? 0.07 : 0.1;
      if (!fscale) { let m = 0; for (let i = 0; i < n; i++) m = Math.max(m, Math.hypot(F[3 * i], F[3 * i + 1], F[3 * i + 2])); fscale = m > 0 ? Math.min(2, 1.4 / m) : 1; }
      for (let i = 0; i < n; i++) {
        const fx = F[3 * i], fy = F[3 * i + 1], fz = F[3 * i + 2], m = Math.hypot(fx, fy, fz), L = m * fscale;
        if (L < 0.08) continue;
        const h = Math.min(0.35, L * 0.45), u = [fx / m, fy / m, fz / m], p = [P[3 * i], P[3 * i + 1], P[3 * i + 2]], q = p.map((x, k) => x + u[k] * (L - h)), e = p.map((x, k) => x + u[k] * L);
        put(p, hr * 0.45, q, hr * 0.45, ACC); put(q, hr, e, 0, ACC);
      }
    }
    const Lv = [], Pv = [], Sv = [], Fv = [], ink = isDark ? [0.85, 0.87, 0.92] : [0.15, 0.16, 0.2];
    const mixc = (a, b, t) => a.map((x, k) => x + (b[k] - x) * t);
    ovSph = [];
    if (ov) {
      const at = (x) => (typeof x === 'number' ? [P[3 * x], P[3 * x + 1], P[3 * x + 2]] : x), fade = (c, a) => (a === undefined || a >= 1 ? c : mixc(bg, c, a));
      for (const e of ov.edges || []) { const r = e.radius ?? 0.05, c = fade(e.color, e.alpha); put(at(e.a), r, at(e.b), r, c); }
      for (const w of ov.arrows || []) {
        const p = at(w.a), L = Math.hypot(...w.vec); if (L < 1e-6) continue;
        const h = Math.min(0.3, 0.4 * L), u = w.vec.map((x) => x / L), q = p.map((x, k) => x + u[k] * (L - h)), e = p.map((x, k) => x + u[k] * L), c = w.color || ACC;
        put(p, 0.035, q, 0.035, c); put(q, 0.1, e, 0, c);
      }
      for (const s of ov.spheres || []) {
        const c = at(s.center), r = s.radius, col3 = s.color || ACC, a = s.alpha ?? 0.1, nu = 28, nv = 16;
        ovSph.push({ c, r, col: col3 });
        const V = (i, j) => { const th = Math.PI * j / nv, ph = 2 * Math.PI * i / nu; return [c[0] + r * Math.sin(th) * Math.cos(ph), c[1] + r * Math.cos(th), c[2] + r * Math.sin(th) * Math.sin(ph)]; };
        for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
          const p00 = V(i, j), p10 = V(i + 1, j), p01 = V(i, j + 1), p11 = V(i + 1, j + 1);
          for (const p of [p00, p10, p01, p10, p11, p01]) Fv.push(...p, -1, ...col3, a);
        }
      }
    }
    const vis = (c) => (Math.abs(lum(c) - lum(bg)) < 0.35 ? mixc(c, ink, 0.6) : c);
    if (wire) {
      for (let k = 0; k < bl.length; k += 4) {
        const i = bl[k], c = vis(col(Z[i]));
        Lv.push(P[3 * i], P[3 * i + 1], P[3 * i + 2], -1, ...c, 1, P[3 * i] + bl[k + 1] / 2, P[3 * i + 1] + bl[k + 2] / 2, P[3 * i + 2] + bl[k + 3] / 2, -1, ...c, 1);
      }
      for (let i = 0; i < n; i++) (sel.includes(i) ? Sv : Pv).push(P[3 * i], P[3 * i + 1], P[3 * i + 2], -1, ...(sel.includes(i) ? ACC : vis(col(Z[i]))), 1);
    }
    for (let k = 1; k < sel.length && sel.length <= 4; k++) { // measurement chain a-b-c-d
      const a = sel[k - 1], b = sel[k];
      if (a < n && b < n) Lv.push(P[3 * a], P[3 * a + 1], P[3 * a + 2], -1, ...ACC, 1, P[3 * b], P[3 * b + 1], P[3 * b + 2], -1, ...ACC, 1);
    }
    if (cl) {
      const edge = mixc(ink, bg, 0.6), axc = (isDark ? AXD : AXL).map((c) => mixc(c, bg, 0.25)), cor = (a, b, c) => [0, 1, 2].map((q) => a * cl[q] + b * cl[3 + q] + c * cl[6 + q]);
      for (let m = 1; m < 8; m++) for (let k = 0; k < 3; k++) {
        if (m >> k & 1) continue; // each edge once, from its lower corner
        const o = cor(m & 1, m >> 1 & 1, m >> 2 & 1), len = Math.hypot(cl[3 * k], cl[3 * k + 1], cl[3 * k + 2]);
        Lv.push(...o, 0, ...edge, 1, o[0] + cl[3 * k], o[1] + cl[3 * k + 1], o[2] + cl[3 * k + 2], len, ...edge, 1);
      }
      for (let k = 0; k < 3; k++) {
        const len = Math.hypot(cl[3 * k], cl[3 * k + 1], cl[3 * k + 2]), t = Math.min(0.35, 3 / len);
        Lv.push(0, 0, 0, -1, ...axc[k], 1, t * cl[3 * k], t * cl[3 * k + 1], t * cl[3 * k + 2], -1, ...axc[k], 1);
      }
      for (let k = 0; k < 3; k++) for (let s = 0; s < 2; s++) {
        const u = (k + 1) % 3, w = (k + 2) % 3, q = (i, j) => { const e = [0, 0, 0]; e[k] = s; e[u] = i; e[w] = j; return cor(...e); };
        for (const p of [q(0, 0), q(1, 0), q(1, 1), q(0, 0), q(1, 1), q(0, 1)]) Fv.push(...p, -1, ...ink, isDark ? 0.035 : 0.03);
      }
    }
    nL = Lv.length / 8; nP = Pv.length / 8; nPs = Sv.length / 8; nF = Fv.length / 8;
    gl.bindBuffer(gl.ARRAY_BUFFER, lBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...Lv, ...Pv, ...Sv, ...Fv]), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, sBuf); gl.bufferData(gl.ARRAY_BUFFER, sArr.subarray(0, 8 * nS), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.bufferData(gl.ARRAY_BUFFER, cArr.subarray(0, 11 * nC), gl.DYNAMIC_DRAW);
  }

  const kx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  const rgb = (v, fb) => { kx.fillStyle = fb; if (v) kx.fillStyle = v; kx.clearRect(0, 0, 1, 1); kx.fillRect(0, 0, 1, 1); const d = kx.getImageData(0, 0, 1, 1).data; return [d[0] / 255, d[1] / 255, d[2] / 255]; };
  const css = (c) => `rgb(${c.map((x) => Math.round(255 * x)).join(',')})`;
  const themeKey = () => { const s = getComputedStyle(host); return s.getPropertyValue('--panel') + s.getPropertyValue('--fg') + s.getPropertyValue('--text'); };
  let tkey = '';
  function readTheme() {
    const s = getComputedStyle(host); tkey = themeKey();
    bg = rgb(s.getPropertyValue('--panel').trim(), opts.dark ? '#14161c' : '#ffffff'); isDark = 0.3 * bg[0] + 0.59 * bg[1] + 0.11 * bg[2] < 0.5;
    const ink = isDark ? '#e6edf3' : '#1d2129'; let fg = rgb((s.getPropertyValue('--fg') || s.getPropertyValue('--text')).trim(), ink);
    if (contrast(fg, bg) < 7) fg = rgb('', ink);
    host.style.setProperty('--mv-fg', css(fg)); host.style.setProperty('--mv-bg', css(bg));
    host.style.setProperty('--mv-line', css(bg.map((x, k) => x + (fg[k] - x) * 0.3)));
    aLab.forEach((e, k) => { e.style.color = css((isDark ? AXD : AXL)[k]); });
    built = false;
  }
  function sphereExt() {
    const f = frames[0] || frames[cur]; if (!f || !ov?.spheres) return [];
    return ov.spheres.map((s) => [...(typeof s.center === 'number' ? Array.from(f.positions.slice(3 * s.center, 3 * s.center + 3)) : s.center), s.radius]);
  }
  function fit() {
    const f = frames[0] || frames[cur]; if (!f) return;
    const n = f.numbers.length, P = f.positions, lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30], cl = cell && cellOf(f);
    const pts = []; for (let i = 0; i < n; i++) pts.push([P[3 * i], P[3 * i + 1], P[3 * i + 2]]);
    const ext = fitPts ? [] : sphereExt(); // [x, y, z, radius]
    if (fitPts) { pts.length = 0; pts.push(...fitPts); }
    if (cl && !fitPts) for (let m = 0; m < 8; m++) pts.push([0, 1, 2].map((c) => (m & 1 ? cl[c] : 0) + (m & 2 ? cl[3 + c] : 0) + (m & 4 ? cl[6 + c] : 0)));
    for (const p of pts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
    for (const e of ext) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], e[k] - e[3]); hi[k] = Math.max(hi[k], e[k] + e[3]); }
    C = lo.map((x, k) => (x + hi[k]) / 2); Rs = 1.5;
    for (const p of pts) Rs = Math.max(Rs, Math.hypot(p[0] - C[0], p[1] - C[1], p[2] - C[2]) + 1);
    for (const e of ext) Rs = Math.max(Rs, Math.hypot(e[0] - C[0], e[1] - C[1], e[2] - C[2]) + e[3] + 0.3);
    const asp = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    D = Rs * 1.05 * Math.hypot(1, 1 / (Math.tan(FOV / 2) * Math.min(1, asp || 1))); fscale = 0;
  }
  function resetView() { glide = 0; R = defaultR(); touched = false; fit(); built = false; draw(); return api; }

  let fbo, rbC, rbD, fw = 0, fh = 0, cw = 0, ch = 0;
  function size() {
    const dpr = devicePixelRatio || 1, w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === cw && h === ch) return;
    cw = canvas.width = w; ch = canvas.height = h;
    const ss = dpr >= 2 || w * 2 > gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) ? 1 : 2;
    alloc(w * ss, h * ss);
  }
  function alloc(w, h) {
    fw = w; fh = h;
    if (!fbo) { fbo = gl.createFramebuffer(); rbC = gl.createRenderbuffer(); rbD = gl.createRenderbuffer(); }
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbC); gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, fw, fh);
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbD); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, fw, fh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, rbC);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbD);
  }
  // radius around the view centre that holds the atoms and cell corners
  function reach() {
    const f = frames[cur]; if (!f) return Rs;
    const P = f.positions, n = f.numbers.length, cl = cell && cellOf(f); let m = 0;
    const far = (x, y, z) => { m = Math.max(m, (x - C[0]) ** 2 + (y - C[1]) ** 2 + (z - C[2]) ** 2); };
    for (let i = 0; i < n; i++) far(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
    if (cl) for (let k = 0; k < 8; k++) far(...[0, 1, 2].map((c) => (k & 1 ? cl[c] : 0) + (k & 2 ? cl[3 + c] : 0) + (k & 4 ? cl[6 + c] : 0)));
    let r = Math.sqrt(m) + 3;
    for (const e of sphereExt()) r = Math.max(r, Math.hypot(e[0] - C[0], e[1] - C[1], e[2] - C[2]) + e[3] + 0.5);
    return Math.max(Rs, r);
  }
  const proj = () => {
    const Rc = reach(), asp = cw / ch, n = Math.max(0.02 * D, D - 1.1 * Rc), fr = D + 1.1 * Rc, t = Math.tan(FOV / 2), P = new Float32Array(16);
    if (ortho) { const hh = D * t; P[0] = 1 / (hh * asp); P[5] = 1 / hh; P[10] = -2 / (fr - n); P[14] = -(fr + n) / (fr - n); P[15] = 1; }
    else { P[0] = 1 / (t * asp); P[5] = 1 / t; P[10] = (fr + n) / (n - fr); P[11] = -1; P[14] = 2 * fr * n / (n - fr); }
    return P;
  };
  function uniforms(p, P, zoom = 1) {
    const u = p.u, T = new Float32Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) T[c * 3 + r] = R[r * 3 + c];
    gl.useProgram(p.p); gl.uniformMatrix3fv(u.uR, false, T); gl.uniform3fv(u.uC, C); gl.uniform1f(u.uD, D); gl.uniformMatrix4fv(u.uP, false, P);
    gl.uniform1f(u.uOrtho, ortho ? 1 : 0); gl.uniform1f(u.uMode, STYLES[style].mode); gl.uniform1f(u.uRs, Rs); gl.uniform1f(u.uFog, STYLES[style].mode ? 0 : 1);
    gl.uniform2f(u.uPx, P[5] * fh * 0.5, 1.5 * zoom * fh / ch); gl.uniform3fv(u.uBg, bg); gl.uniform3fv(u.uAcc, ACC); gl.uniform3fv(u.uInk, isDark ? [0.82, 0.84, 0.9] : [0.16, 0.17, 0.2]);
  }
  // silhouette of each overlay sphere: a thin screen-width ring on the tangent circle
  function drawRings(P) {
    const out = [], T = Math.tan(FOV / 2), w2 = (v) => { const x = v[0], y = v[1], z = v[2] + D; return [R[0] * x + R[3] * y + R[6] * z + C[0], R[1] * x + R[4] * y + R[7] * z + C[1], R[2] * x + R[5] * y + R[8] * z + C[2]]; };
    for (const s of ovSph) {
      const c = toView(s.c), d = Math.hypot(...c); if (!ortho && d <= s.r) continue;
      const w = ortho ? [0, 0, -1] : c.map((x) => x / d), k = ortho ? 0 : 1 - (s.r / d) ** 2, c0 = ortho ? c : c.map((x) => x * k), rho = ortho ? s.r : s.r * Math.sqrt(k);
      let u = [w[2], 0, -w[0]]; if (Math.hypot(...u) < 1e-3) u = [1, 0, 0]; const ul = Math.hypot(...u); u = u.map((x) => x / ul);
      const v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]];
      const hw = 0.9 * (2 * (ortho ? D : -c[2]) * T / canvas.clientHeight), N = 72, a = 0.7;
      const pt = (th, q) => w2(c0.map((x, m) => x + (rho + q) * (Math.cos(th) * u[m] + Math.sin(th) * v[m])));
      for (let n = 0; n < N; n++) {
        const t0 = 2 * Math.PI * n / N, t1 = 2 * Math.PI * (n + 1) / N, A = pt(t0, -hw), B = pt(t0, hw), Cc = pt(t1, -hw), E = pt(t1, hw);
        for (const p of [A, B, Cc, B, E, Cc]) out.push(...p, -1, ...s.col, a);
      }
    }
    uniforms(PL, P); gl.bindVertexArray(oVao); gl.bindBuffer(gl.ARRAY_BUFFER, oBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(out), gl.DYNAMIC_DRAW);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); gl.uniform1f(PL.u.uPt, 0);
    gl.drawArrays(gl.TRIANGLES, 0, out.length / 8); gl.depthMask(true); gl.disable(gl.BLEND);
  }
  function render() {
    dirty = false; if (lost) return;
    if (!canvas.clientWidth || !canvas.clientHeight) return;
    size(); if (!built) build();
    paint();
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, fbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.blitFramebuffer(0, 0, fw, fh, 0, 0, cw, ch, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindVertexArray(null); placeLabel(); viewCbs.forEach((cb) => cb());
  }
  // the scene into fbo; alpha 0 leaves the background transparent (colours come out premultiplied)
  function paint(alpha = 1, zoom = 1) {
    const P = proj(), blend = () => { gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA); };
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, fw, fh);
    gl.clearColor(bg[0] * alpha, bg[1] * alpha, bg[2] * alpha, alpha); gl.clearDepth(1); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (nS) { uniforms(PS, P, zoom); gl.bindVertexArray(sVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, nS); }
    if (nC) { uniforms(PC, P, zoom); gl.bindVertexArray(cVao); gl.drawElementsInstanced(gl.TRIANGLES, meshIdx, gl.UNSIGNED_SHORT, 0, nC); }
    if (nL + nP + nPs + nF) {
      uniforms(PL, P); const U = PL.u.uPt, px = 4 * Math.min(2, devicePixelRatio || 1) * zoom * fh / ch; gl.bindVertexArray(lVao); blend();
      // GL lines are one pixel wide: a saved image draws them twice more, one pixel aside
      gl.uniform1f(U, 0); if (nL) for (const [x, y] of alpha ? [[0, 0]] : [[0, 0], [1, 0], [0, 1]]) { gl.viewport(x, y, fw, fh); gl.drawArrays(gl.LINES, 0, nL); }
      gl.viewport(0, 0, fw, fh);
      gl.uniform1f(U, px); if (nP) gl.drawArrays(gl.POINTS, nL, nP);
      gl.uniform1f(U, 2.2 * px); if (nPs) gl.drawArrays(gl.POINTS, nL + nP, nPs);
      gl.uniform1f(U, 0); gl.depthMask(false); if (nF) gl.drawArrays(gl.TRIANGLES, nL + nP + nPs, nF);
      gl.depthMask(true); gl.disable(gl.BLEND);
    }
    if (ovSph.length) drawRings(P);
  }
  // the measurement and the cell axis letters are page elements: paint them into a saved image where they are on screen
  function drawLabels(c, k) {
    const o = canvas.getBoundingClientRect();
    for (const e of [lab, ...aLab]) {
      const s = getComputedStyle(e); if (s.display === 'none') continue;
      const r = e.getBoundingClientRect(), x = (r.left - o.left) * k, y = (r.top - o.top) * k, w = r.width * k, h = r.height * k;
      c.font = `${s.fontStyle} ${s.fontWeight} ${parseFloat(s.fontSize) * k}px ${s.fontFamily}`; c.textAlign = 'center'; c.textBaseline = 'middle';
      if (e === lab) {    // on its own box, so it reads on any background
        c.beginPath(); c.roundRect(x, y, w, h, 6 * k); c.fillStyle = s.backgroundColor; c.fill();
        c.lineWidth = 2 * k; c.strokeStyle = 'rgb(123,110,240)'; c.stroke();
      } else { c.lineWidth = 3 * k; c.lineJoin = 'round'; c.strokeStyle = css(bg); c.strokeText(e.textContent, x + w / 2, y + h / 2); }
      c.fillStyle = s.color; c.fillText(e.textContent, x + w / 2, y + h / 2);
    }
  }
  // PNG of the current view on a transparent background, twice the on-screen size or the device's if finer
  function photo(edge, all) { // edge: return the canvas itself, its long edge at most this; all: every frame at once ('bare': without sticks on moving atoms)
    const dpr = devicePixelRatio || 1, k = Math.min(Math.max(2, dpr), (edge || Infinity) / Math.max(canvas.clientWidth, canvas.clientHeight)), w = Math.round(canvas.clientWidth * k), h = Math.round(canvas.clientHeight * k);
    if (all) { trail = all; built = false; }
    render();
    const ss = 2 * Math.max(w, h) > gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) ? 1 : 2;     // supersampling smooths the edges
    const sides = meshSides; setMesh(64);      // round sticks and arrows; the screen keeps its coarser mesh
    cw = w; ch = h; alloc(w * ss, h * ss); paint(0, k / dpr);
    const px = new Uint8ClampedArray(4 * fw * fh);
    gl.readPixels(0, 0, fw, fh, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(px.buffer));
    if (all) { trail = false; built = false; }
    setMesh(sides); cw = 0; render();               // back to the screen
    for (let i = 0; i < px.length; i += 4) if (px[i + 3] && px[i + 3] < 255) for (let c = 0; c < 3; c++) px[i + c] = px[i + c] * 255 / px[i + 3];
    const big = document.createElement('canvas'), out = document.createElement('canvas');
    big.width = w * ss; big.height = h * ss; out.width = w; out.height = h;
    big.getContext('2d').putImageData(new ImageData(px, w * ss, h * ss), 0, 0);
    const c2 = out.getContext('2d'); c2.imageSmoothingQuality = 'high'; c2.translate(0, h); c2.scale(1, -1); c2.drawImage(big, 0, 0, w, h);
    c2.setTransform(1, 0, 0, 1, 0, 0); drawLabels(c2, k);
    return edge ? out : new Promise((res) => out.toBlob(res, 'image/png'));
  }
  // what a GIF shows, with the camera of now: the frames at the playback speed, or a turn of the only one.
  // A shot borrows the viewer and gives it back before the browser paints, so playback and input go on meanwhile
  function film(most = 120, edge = 1600) {
    const list = frames.slice(), view = [R, C, D], turn = list.length === 1, n = turn ? 72 : list.length, count = Math.min(most, n);
    const at = (j) => (turn || count === n ? j : Math.round(j * (n - 1) / (count - 1))), time = (j) => Math.round(100 * j * n / (count * (turn ? 20 : fps)));
    return list.length && {
      count, cs: (j) => Math.max(2, time(j + 1) - time(j)),
      shot(j) {
        const keep = [R, C, D, frames, cur, sel];
        [R, C, D] = view; frames = list; cur = turn ? 0 : at(j); built = false;
        if (turn) R = mul(rotY(2 * Math.PI * j / count), R);
        const c = photo(edge);
        [R, C, D, frames, cur, sel] = keep; built = false; render();
        return c;
      },
    };
  }
  function draw() { if (!dirty) { dirty = true; requestAnimationFrame(render); } }

  const pos = (i) => { const f = frames[cur]; return [f.positions[3 * i], f.positions[3 * i + 1], f.positions[3 * i + 2]]; };
  const toView = (p) => { const x = p[0] - C[0], y = p[1] - C[1], z = p[2] - C[2]; return [R[0] * x + R[1] * y + R[2] * z, R[3] * x + R[4] * y + R[5] * z, R[6] * x + R[7] * y + R[8] * z - D]; };
  function project(p) { // -> css px
    const v = toView(p), t = Math.tan(FOV / 2), asp = canvas.clientWidth / canvas.clientHeight, hh = ortho ? D * t : -v[2] * t;
    return [(v[0] / (hh * asp) * 0.5 + 0.5) * canvas.clientWidth, (0.5 - v[1] / hh * 0.5) * canvas.clientHeight];
  }
  function pick(px, py) {
    const f = frames[cur]; if (!f) return -1;
    const t = Math.tan(FOV / 2), asp = canvas.clientWidth / canvas.clientHeight, nx = (px / canvas.clientWidth * 2 - 1), ny = 1 - py / canvas.clientHeight * 2;
    const O = ortho ? [nx * D * t * asp, ny * D * t, 0] : [0, 0, 0], d0 = ortho ? [0, 0, -1] : [nx * t * asp, ny * t, -1], dl = Math.hypot(...d0), Dv = d0.map((x) => x / dl);
    const st = STYLES[style], n = f.numbers.length; let best = -1, bt = 1e30;
    for (let i = 0; i < n; i++) {
      const c = toView(pos(i)), r = st.ball(f.numbers[i]), oc = [O[0] - c[0], O[1] - c[1], O[2] - c[2]];
      const b = oc[0] * Dv[0] + oc[1] * Dv[1] + oc[2] * Dv[2], h = b * b - (oc[0] ** 2 + oc[1] ** 2 + oc[2] ** 2) + r * r;
      if (h >= 0) { const tt = -b - Math.sqrt(h); if (tt > 0 && tt < bt) { bt = tt; best = i; } }
    }
    return best;
  }
  // signed dihedral a-b-c-d in degrees (IUPAC), NaN when b-c or a-b-c / b-c-d are collinear; no minimum image
  function dihedral(a, b, c, d) {
    const s = (u, w) => [w[0] - u[0], w[1] - u[1], w[2] - u[2]], X = (u, w) => [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], dot = (u, w) => u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
    const b1 = s(a, b), b2 = s(b, c), b3 = s(c, d), n1 = X(b1, b2), n2 = X(b2, b3), l = Math.hypot(...b2);
    if (Math.hypot(...n1) < 1e-6 * l * Math.hypot(...b1) || Math.hypot(...n2) < 1e-6 * l * Math.hypot(...b3) || !l) return NaN;
    return Math.atan2(l * dot(b1, n2), dot(n1, n2)) * 180 / Math.PI;
  }
  function measureNow() {
    const f = frames[cur]; if (!f || sel.length < 2 || sel.length > 4 || sel.some((i) => i >= f.numbers.length)) return null;
    const p = sel.map(pos), v = (a, b) => [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    if (sel.length === 2) return { atoms: sel.slice(), kind: 'distance', value: Math.hypot(...v(p[0], p[1])) };
    if (sel.length === 4) return { atoms: sel.slice(), kind: 'dihedral', value: dihedral(...p) };
    const x = v(p[1], p[0]), y = v(p[1], p[2]);
    return { atoms: sel.slice(), kind: 'angle', value: Math.acos(Math.max(-1, Math.min(1, (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) / Math.hypot(...x) / Math.hypot(...y)))) * 180 / Math.PI };
  }
  const tip = Object.assign(document.createElement('div'), { className: 'mv-t' }), lab = Object.assign(document.createElement('div'), { className: 'mv-t mv-m' });
  const aLab = ['a', 'b', 'c'].map((t) => Object.assign(document.createElement('div'), { className: 'mv-a', textContent: t }));
  host.append(tip, lab, ...aLab);
  function placeLabel() {
    const cl = cell && frames[cur] && cellOf(frames[cur]);
    aLab.forEach((e, k) => {
      if (!cl) { e.style.display = 'none'; return; }
      const len = Math.hypot(cl[3 * k], cl[3 * k + 1], cl[3 * k + 2]), t = Math.min(0.35, 3 / len), q = project([t * cl[3 * k], t * cl[3 * k + 1], t * cl[3 * k + 2]]);
      e.style.display = 'block'; e.style.left = q[0] + 'px'; e.style.top = q[1] + 'px';
    });
    const m = measureNow(); if (!m) { lab.style.display = 'none'; return; }
    const p = m.kind === 'distance' ? pos(m.atoms[0]).map((x, k) => (x + pos(m.atoms[1])[k]) / 2) : m.kind === 'dihedral' ? pos(m.atoms[1]).map((x, k) => (x + pos(m.atoms[2])[k]) / 2) : pos(m.atoms[1]), q = project(p);
    lab.textContent = m.kind === 'distance' ? m.value.toFixed(3) + ' Å' : Number.isNaN(m.value) ? 'undefined' : m.value.toFixed(1) + '°';
    lab.style.display = 'block'; lab.style.left = q[0] + 'px'; lab.style.top = q[1] + 'px';
  }
  const emitSel = () => { built = false; draw(); selCbs.forEach((cb) => cb()); };

  const ptrs = new Map(); let moved = 0;
  const rect = () => canvas.getBoundingClientRect();
  function panBy(dx, dy) {
    const k = 2 * D * Math.tan(FOV / 2) / canvas.clientHeight, a = -dx * k, b = dy * k;
    C = C.map((c, i) => c + R[i] * a + R[3 + i] * b); touched = true; draw();
  }
  let spin = 0;
  function spinTick() { if (!spin) return; R = mul(rotY(0.004), R); draw(); requestAnimationFrame(spinTick); }
  function setAutoRotate(b) { const was = spin; spin = b ? 1 : 0; if (spin && !was) requestAnimationFrame(spinTick); return api; }
  let vel = [0, 0], velT = 0, glide = 0, dragEdit = false, edited = false, moveMode = false, grab = null;     // grab: the atom a plain drag began on
  function moveSel(dx, dy) { // rigid move of the selection in the screen plane, at its mean depth
    const P = frames[cur].positions, c = [0, 0, 0];
    for (const i of sel) { const q = pos(i); for (let k = 0; k < 3; k++) c[k] += q[k] / sel.length; }
    const depth = ortho ? D : -toView(c)[2], k = 2 * depth * Math.tan(FOV / 2) / canvas.clientHeight, a = dx * k, b = -dy * k;
    for (const i of sel) for (let m = 0; m < 3; m++) P[3 * i + m] += R[m] * a + R[3 + m] * b;
    edited = true; built = false; draw();
  }
  function glideTick(t0) {
    const id = ++glide, tStart = t0;
    const tick = (now) => {
      if (glide !== id) return;
      const dt = Math.min(50, now - t0); t0 = now;
      rotBy(vel[0] * dt, vel[1] * dt);
      const sp = Math.hypot(vel[0], vel[1]), k = Math.max(0, sp * Math.exp(-dt / 300) - 0.0001 * dt) / (sp || 1);
      vel = [vel[0] * k, vel[1] * k];
      if (Math.hypot(vel[0], vel[1]) < 0.01 || now - tStart > 1500) glide = 0; else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  function rotBy(dx, dy) { R = mul(mul(rotX(dy * 0.006), rotY(dx * 0.006)), R); touched = true; draw(); }
  const zoomBy = (f) => { D = Math.max(Rs * 0.05, Math.min(Rs * 60, D * f)); touched = true; draw(); };
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true });
    tip.style.display = 'none'; glide = 0; vel = [0, 0]; velT = 0; ptrs.set(e.pointerId, [e.clientX, e.clientY]); if (ptrs.size === 1) moved = 0; else moved = 99;
    dragEdit = ptrs.size === 1 && e.pointerType === 'mouse' && (e.button === 0 || e.button === 2 && e.ctrlKey) && (e.ctrlKey || e.metaKey || e.altKey) && sel.length > 0 && !!onEdit && (!canEdit || canEdit());
    grab = null;
    if (moveMode && ptrs.size === 1 && e.button === 0 && !(e.shiftKey || e.ctrlKey || e.metaKey || e.altKey)) {
      const r = rect(), i = pick(e.clientX - r.left, e.clientY - r.top);
      if (i >= 0) { grab = { i, x: e.clientX, y: e.clientY }; dragEdit = true; }
    }
    if (ptrs.size > 1) grab = null;
    if (dragEdit) { pause(); follow = false; frames[cur] = { ...frames[cur], positions: Float64Array.from(frames[cur].positions) }; }
  });
  canvas.addEventListener('pointermove', (e) => {
    const old = ptrs.get(e.pointerId);
    if (!old) { if (e.pointerType === 'mouse') hoverAt(e); return; }
    const nw = [e.clientX, e.clientY];
    if (ptrs.size === 1) {
      const dx = nw[0] - old[0], dy = nw[1] - old[1]; moved += Math.abs(dx) + Math.abs(dy);
      if (dragEdit && grab) {     // nothing moves until it is more than a click
        if (moved >= (e.pointerType === 'mouse' ? 5 : 14)) {
          if (!sel.includes(grab.i)) { sel = [grab.i]; emitSel(); }
          moveSel(edited ? dx : nw[0] - grab.x, edited ? dy : nw[1] - grab.y);
        }
      } else if (dragEdit) moveSel(dx, dy);
      else if (e.buttons & 2 || e.shiftKey || e.buttons & 4) panBy(dx, dy); else { rotBy(dx, dy); const t = performance.now(), dt = Math.max(8, t - (velT || t - 16)); vel = [0.6 * vel[0] + 0.4 * dx / dt, 0.6 * vel[1] + 0.4 * dy / dt]; velT = t; }
      tip.style.display = 'none';
    } else if (ptrs.size === 2) {
      const other = [...ptrs].find(([id]) => id !== e.pointerId)[1], d0 = Math.hypot(old[0] - other[0], old[1] - other[1]), d1 = Math.hypot(nw[0] - other[0], nw[1] - other[1]);
      panBy((nw[0] - old[0]) / 2, (nw[1] - old[1]) / 2); if (d0 > 5 && d1 > 5) zoomBy(d0 / d1);
    }
    ptrs.set(e.pointerId, nw);
  });
  const up = (e) => {
    if (!ptrs.delete(e.pointerId)) return;
    if (!ptrs.size && dragEdit) {
      dragEdit = false;
      if (edited) { edited = false; onEdit(Array.from(frames[cur].positions)); return; }
      if (!grab) return;      // a plain click on an atom in move mode still selects it
    }
    if (!ptrs.size && moved >= 5 && e.type === 'pointerup' && performance.now() - velT < 80 && Math.hypot(...vel) > 0.08) { glideTick(performance.now()); }
    velT = 0;
    if (moved < (e.pointerType === 'mouse' ? 5 : 14) && e.type === 'pointerup' && !ptrs.size) {     // a finger jitters
      const r = rect(), i = pick(e.clientX - r.left, e.clientY - r.top);
      if (pickCbs.length) { pickCbs.forEach((cb) => cb(i)); return; }
      if (i < 0) sel = e.shiftKey ? sel : []; else if (e.shiftKey) sel = sel.includes(i) ? sel.filter((x) => x !== i) : [...sel, i]; else sel = sel.length === 1 && sel[0] === i ? [] : [i];
      emitSel();
    }
  };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('pointerleave', () => { tip.style.display = 'none'; });
  const stacked = matchMedia('(max-width: 960px)');   // the page scrolls there: zoom needs Ctrl (trackpad pinch sends it)
  canvas.addEventListener('wheel', (e) => { if (stacked.matches && !e.ctrlKey) return; e.preventDefault(); glide = 0; zoomBy(Math.exp(Math.max(-100, Math.min(100, e.deltaY)) * 0.0012)); }, { passive: false });
  canvas.addEventListener('dblclick', () => resetView());
  canvas.addEventListener('keydown', (e) => {
    const k = { r: () => resetView(), o: () => setOrthographic(!ortho), ' ': () => (playing ? pause() : play()), ArrowLeft: () => setFrame(cur - 1), ArrowRight: () => setFrame(cur + 1) }[e.key];
    if (k) { e.preventDefault(); k(); }
  });
  let hovTimer = 0;
  function hoverAt(e) {
    if (hovTimer) return; const r = rect(), x = e.clientX - r.left, y = e.clientY - r.top;
    hovTimer = requestAnimationFrame(() => {
      hovTimer = 0; const i = pick(x, y), f = frames[cur];
      if (i < 0 || !f) { tip.style.display = 'none'; return; }
      const p = pos(i), F = f.forces && f.forces.length >= 3 * i + 3 ? Math.hypot(f.forces[3 * i], f.forces[3 * i + 1], f.forces[3 * i + 2]) : null;
      tip.textContent = `${SYM[f.numbers[i] - 1] || f.numbers[i]} #${i}  (${p.map((v) => v.toFixed(2)).join(', ')})` + (F === null ? '' : `  |F| ${F.toFixed(3)}`);
      tip.style.display = 'block'; tip.style.left = Math.min(x, r.width - 200) + 'px'; tip.style.top = y + 'px';
    });
  }

  let bar, pbtn;
  if (controls) {
    bar = document.createElement('div'); bar.className = 'mv-b';
    const mk = (t, f) => { const e = document.createElement('button'); e.type = 'button'; e.textContent = t; e.onclick = f; return e; };
    const ob = obBtn = mk('Ortho', () => setOrthographic(!ortho));
    if (controls !== 'mini') { pbtn = mk('Play', () => (playing ? pause() : play())); pbtn.hidden = true; bar.append(pbtn); }
    const rv = mk('Reset view', () => resetView()); rv.title = 'Reset view'; bar.append(rv, ob); host.append(bar);
  }
  function sync() {
    if (!pbtn) return; const m = frames.length > 1; pbtn.hidden = !m;
    pbtn.textContent = playing ? 'Pause' : 'Play';
  }

  function show(i) {
    cur = Math.max(0, Math.min(frames.length - 1, i)); built = false; sel = sel.filter((k) => frames[cur] && k < frames[cur].numbers.length);
    sync(); draw(); frameCbs.forEach((cb) => cb(cur)); selCbs.forEach((cb) => cb());
  }
  function setFrames(fs, keep) { frames = Array.from(fs); if (!keep) { sel = []; touched = false; fit(); } cur = 0; follow = frames.length <= 1; show(0); return Promise.resolve(); }
  function appendFrame(f) {
    frames.push(f); if (frames.length === 1) { fit(); follow = true; }
    if (follow) show(frames.length - 1); else sync();
  }
  function replaceLast(f) { frames[frames.length - 1] = f; if (follow) show(frames.length - 1); }
  function setFrame(i) { show(i); follow = cur === frames.length - 1; return api; }
  function clear() { pause(); frames = []; sel = []; cur = 0; follow = true; sync(); built = false; nS = nC = 0; draw(); emitSel(); }
  function setStyle(s) { s = ALIAS[s] || s; if (STYLES[s]) { glide = 0; style = s; built = false; draw(); } return api; }
  function setOrthographic(b) { ortho = !!b; if (obBtn) obBtn.textContent = ortho ? 'Persp' : 'Ortho'; draw(); return api; }
  function play() {
    if (playing || frames.length < 2) return api;
    if (cur >= frames.length - 1) show(0);
    playing = setInterval(() => { if (cur >= frames.length - 1) { if (!loop) return pause(); show(0); } else show(cur + 1); follow = false; }, 1000 / fps); sync(); return api;
  }
  function pause() { clearInterval(playing); playing = null; sync(); return api; }
  function setDark(b) { if (b !== undefined) opts.dark = b; readTheme(); draw(); return api; }
  const api = {
    setFrames, appendFrame, replaceLast, setFrame, clear, play, pause, setStyle, resetView, setDark, setAutoRotate, setOrthographic,
    project: (i) => project(Array.isArray(i) ? i : pos(i)), positions: () => Array.from(frames[cur].positions),
    snapshot: () => new Promise((res) => { render(); canvas.toBlob(res, 'image/png'); }), photo: (all) => photo(0, all), film,
    setMoveMode(b) { moveMode = !!b; return api; },
    setFps(f) { fps = f; if (playing) { pause(); play(); } return api; },
    setLoop(b) { loop = !!b; return api; },
    showForces(b) { forces = !!b; built = false; draw(); return api; },
    showCell(b) { cell = !!b; built = false; draw(); return api; },
    setOverlay(o) { ov = o || null; built = false; draw(); return api; },
    fitTo(pts) { fitPts = pts && pts.length ? pts : null; touched = false; fit(); built = false; draw(); return api; },
    selection: () => sel.slice(), frame: () => frames[cur], select(ids) { sel = [...ids]; emitSel(); return api; },
    onSelect: (cb) => { selCbs.push(cb); return () => (selCbs = selCbs.filter((x) => x !== cb)); },
    onPick: (cb) => { pickCbs.push(cb); return () => (pickCbs = pickCbs.filter((x) => x !== cb)); },
    onView: (cb) => { viewCbs.push(cb); return () => (viewCbs = viewCbs.filter((x) => x !== cb)); },
    onFrame: (cb) => { frameCbs.push(cb); return () => (frameCbs = frameCbs.filter((x) => x !== cb)); },
  };
  const ro = new ResizeObserver(() => { cw = 0; if (themeKey() !== tkey) readTheme(); if (!touched) fit(); draw(); });
  ro.observe(host);
  const mq = matchMedia('(prefers-color-scheme: dark)'), onScheme = () => { readTheme(); draw(); };
  mq.addEventListener?.('change', onScheme);
  const mo = new MutationObserver(onScheme); mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class', 'style'] });
  let dq; const onDpr = () => { cw = 0; watchDpr(); draw(); };
  function watchDpr() { dq?.removeEventListener?.('change', onDpr); dq = matchMedia(`(resolution: ${devicePixelRatio}dppx)`); dq.addEventListener?.('change', onDpr); }
  watchDpr();
  readTheme(); draw();
  return api;
}
