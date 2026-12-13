// WebGPU readout kernel: the SiLU MLP over the per-atom features, its head energy and the gradient
// to the features. Classic script (worker importScripts or a page script tag), global IlmlipGpu.
'use strict';
(function (root) {
  const TILE = 16;

  const WGSL = `
struct P { m: u32, k: u32, n: u32, flags: u32, nsp: u32, ldb: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A: array<f32>;      // m x k
@group(0) @binding(2) var<storage, read> W: array<f32>;      // nout x nin, as stored
@group(0) @binding(3) var<storage, read> B: array<f32>;      // bias rows (forward)
@group(0) @binding(4) var<storage, read> mu: array<i32>;
@group(0) @binding(5) var<storage, read_write> Z: array<f32>;  // forward: pre-activation out; backward: previous pre-activation in
@group(0) @binding(6) var<storage, read_write> O: array<f32>;  // forward: activation out; backward: gradient out

var<workgroup> ta: array<f32, ${TILE * TILE}>;
var<workgroup> tw: array<f32, ${TILE * TILE}>;

fn sig(z: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(z, -80.0, 80.0))); }

// flags bit 0: backward (W is k x n, out = A W); else forward (W is n x k, out = A W^T + bias)
// bit 1: forward bias per species; bit 2: backward through the previous SiLU
@compute @workgroup_size(${TILE}, ${TILE})
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let back = (p.flags & 1u) != 0u;
  let row = g.y;
  let col = g.x;
  var acc = 0.0;
  let nt = (p.k + ${TILE}u - 1u) / ${TILE}u;
  for (var t = 0u; t < nt; t++) {
    let ka = t * ${TILE}u + l.x;
    ta[l.y * ${TILE}u + l.x] = select(0.0, A[row * p.k + ka], row < p.m && ka < p.k);
    // tile of W for output columns (workgroup x0 + l.y) and k index t*16 + l.x
    let wc = (g.x - l.x) + l.y;
    var w = 0.0;
    if (wc < p.n && ka < p.k) { w = select(W[wc * p.k + ka], W[ka * p.n + wc], back); }
    tw[l.y * ${TILE}u + l.x] = w;
    workgroupBarrier();
    for (var i = 0u; i < ${TILE}u; i++) { acc += ta[l.y * ${TILE}u + i] * tw[l.x * ${TILE}u + i]; }
    workgroupBarrier();
  }
  if (row >= p.m || col >= p.n) { return; }
  let at = row * p.n + col;
  if (back) {
    var v = acc;
    if ((p.flags & 4u) != 0u) { let s = sig(Z[at]); v = v * (s * (1.0 + Z[at] * (1.0 - s))); }
    O[at] = v;
  } else {
    var b = 0.0;
    if ((p.flags & 2u) != 0u) { b = B[u32(mu[row]) * p.n + col]; } else { b = B[col]; }
    let z = acc + b;
    Z[at] = z;
    O[at] = z * sig(z);
  }
}`;

  const WGSL_HEAD = `
struct P { m: u32, n: u32, scale: f32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> H: array<f32>;      // species x n
@group(0) @binding(4) var<storage, read> mu: array<i32>;
@group(0) @binding(5) var<storage, read_write> G: array<f32>;
@group(0) @binding(6) var<storage, read_write> E: array<f32>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let i = w.x;
  let h = u32(mu[i]) * p.n;
  var acc = 0.0;
  for (var c = l.x; c < p.n; c += 64u) {
    let z = Z[i * p.n + c];
    let s = 1.0 / (1.0 + exp(-clamp(z, -80.0, 80.0)));
    acc += H[h + c] * A[i * p.n + c];
    G[i * p.n + c] = p.scale * H[h + c] * (s * (1.0 + z * (1.0 - s)));
  }
  red[l.x] = acc;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) {
    if (l.x < st) { red[l.x] += red[l.x + st]; }
    workgroupBarrier();
  }
  if (l.x == 0u) { E[i] = red[0]; }
}`;

  // adapter report; never throws
  async function detect() {
    try {
      if (!root.navigator || !navigator.gpu) return {ok: false, reason: 'no navigator.gpu'};
      const a = await navigator.gpu.requestAdapter();
      if (!a) return {ok: false, reason: 'no adapter'};
      let i = a.info;
      if (!i && a.requestAdapterInfo) { try { i = await a.requestAdapterInfo(); } catch (e) { /* older API, blocked */ } }
      i = i || {};
      const l = a.limits;
      const fallback = !!(a.isFallbackAdapter || i.isFallbackAdapter);
      const text = [i.vendor, i.architecture, i.device, i.description].join(' ');
      return {ok: true, vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '',
        description: i.description || '', name: i.description || [i.vendor, i.architecture].filter(Boolean).join(' ') || 'WebGPU adapter',
        infoSource: a.info ? 'adapter.info' : (i.vendor !== undefined || i.description !== undefined ? 'requestAdapterInfo()' : 'none'),
        isFallbackAdapter: fallback, software: fallback || /swiftshader|llvmpipe|lavapipe|software|basic render|warp|microsoft/i.test(text),
        features: Array.from(a.features || []),
        maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize,
        maxComputeWorkgroupStorageSize: l.maxComputeWorkgroupStorageSize,
        maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage, adapter: a};
    } catch (e) { return {ok: false, reason: String(e && e.message || e)}; }
  }

  // the readout section of a model .bin (see docs/wasm/README.md): layers {nin, nout, W, bias}, head, e0, scale
  function parseReadout(buf) {
    const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(u8.subarray(4, 4 + hl)));
    const base = 4 + hl, [ia, fa] = head.arrays;
    if (fa.dtype !== 'float32') throw new Error('readout: float32 models only');
    const ints = new BigInt64Array(u8.buffer.slice(u8.byteOffset + base + ia.offset, u8.byteOffset + base + ia.offset + ia.shape[0] * 8));
    const fl = new Float32Array(u8.buffer.slice(u8.byteOffset + base + fa.offset, u8.byteOffset + base + fa.offset + fa.shape[0] * 4));
    const I = Array.from(ints, Number), S = I[2], L = I[3], nh = I[9];
    const p = I.indexOf(2000, I.length - 4 * nh - 40);
    if (p < 0 || I[p + 2 + 2 * nh] !== 2500) throw new Error('readout: unexpected integer stream');
    const F = I[p + 1], dims = [];
    for (let h = 0; h < nh; h++) dims.push([I[p + 2 + 2 * h], I[p + 3 + 2 * h]]);
    const gate = I[p + 3 + 2 * nh], squash = I[p + 4 + 2 * nh];
    const vc = I[I.length - 2] === 3000;
    const last = dims[nh - 1][1];
    // the float stream ends with: head, e0, zbl z, zbl rcov, 4 scalars, [gate sigmas], [whitening], [vc tables]
    const tail = S * last + 3 * S + 4 + (gate ? L : 0) + (squash ? 2 * F : 0) + (vc ? 2 * S * S : 0);
    let dense = 0;
    dims.forEach(([a, b], h) => { dense += a * b + (h ? 1 : S) * b; });
    let at = fl.length - tail - dense;
    const layers = dims.map(([nin, nout], h) => {
      const W = fl.subarray(at, at += nin * nout);
      const bias = fl.subarray(at, at += (h ? 1 : S) * nout);
      return {nin, nout, W, bias};
    });
    const hd = fl.subarray(at, at += S * last), e0 = fl.subarray(at, at += S);
    return {S, F, layers, head: hd, e0, scale: fl[2], squash: !!squash, name: head.name};
  }

  class Readout {
    static async create(device, ro) {
      const r = new Readout();
      r.dev = device; r.ro = ro;
      device.addEventListener('uncapturederror', (e) => { r.error = e.error.message; });
      const mod = (code) => device.createShaderModule({code});
      r.gemm = await device.createComputePipelineAsync({layout: 'auto', compute: {module: mod(WGSL), entryPoint: 'main'}});
      r.headP = await device.createComputePipelineAsync({layout: 'auto', compute: {module: mod(WGSL_HEAD), entryPoint: 'main'}});
      const up = (a) => {
        const b = device.createBuffer({size: Math.max(16, a.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
        device.queue.writeBuffer(b, 0, a);
        return b;
      };
      r.W = ro.layers.map((l) => up(l.W));
      r.B = ro.layers.map((l) => up(l.bias));
      r.H = up(ro.head);
      r.pad = [0, 1].map(() => device.createBuffer({size: 16, usage: GPUBufferUsage.STORAGE}));
      r.cap = 0;
      return r;
    }
    // why m atoms do not fit on this device, or ''
    misfit(m) {
      const lim = this.dev.limits, ro = this.ro;
      const wide = Math.max(ro.F, ...ro.layers.map((l) => l.nout));
      if (m * wide * 4 > Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize)) return `${m} atoms need more than the adapter's buffer limit`;
      if (m > lim.maxComputeWorkgroupsPerDimension) return `${m} atoms exceed the adapter's dispatch limit`;
      return '';
    }
    alloc(m) {
      if (m <= this.cap) return;
      const why = this.misfit(m);
      if (why) throw new Error('readout too large: ' + why);
      const d = this.dev, ro = this.ro, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const mk = (n) => d.createBuffer({size: Math.max(16, n * 4), usage: st});
      for (const k of ['x', 'mu', 'z', 'a', 'g', 'gp', 'e', 'eRead', 'gxRead']) [].concat(this[k] || []).forEach((b) => b.destroy());
      this.x = mk(m * ro.F); this.mu = mk(m);
      this.z = ro.layers.map((l) => mk(m * l.nout)); this.a = ro.layers.map((l) => mk(m * l.nout));
      this.g = ro.layers.map((l) => mk(m * l.nout));
      this.gp = ro.layers.map((l) => mk(m * l.nin));
      this.e = mk(m + 1);                       // head sums; one more word for the list check
      const rd = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;
      this.eRead = d.createBuffer({size: Math.max(16, (m + 1) * 4), usage: rd});
      this.gxRead = d.createBuffer({size: Math.max(16, m * ro.F * 4), usage: rd});
      this.cap = m;
    }
    destroy() {
      for (const k of ['x', 'mu', 'z', 'a', 'g', 'gp', 'e', 'eRead', 'gxRead', 'W', 'B', 'H', 'pad']) [].concat(this[k] || []).forEach((b) => b.destroy());
      if (this.uc) for (const b of this.uc.values()) b.destroy();
      this.uc = null;
      this.cap = 0;
    }
    uni(words) {
      const key = words.map((w) => (w.f !== undefined ? 'f' + w.f : w)).join(',');
      this.uc = this.uc || new Map();
      if (this.uc.has(key)) return this.uc.get(key);
      const b = this.dev.createBuffer({size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
      const ab = new ArrayBuffer(32), u = new Uint32Array(ab), f = new Float32Array(ab);
      words.forEach((w, i) => { if (w.f !== undefined) f[i] = w.f; else u[i] = w; });
      this.dev.queue.writeBuffer(b, 0, ab);
      this.uc.set(key, b);
      return b;
    }
    upload(x, mu, m) {
      this.alloc(m);
      this.dev.queue.writeBuffer(this.x, 0, x, 0, m * this.ro.F);
      this.dev.queue.writeBuffer(this.mu, 0, mu, 0, m);
    }
    // records the kernels for m atoms; qs (optional {set}) gets GPU timestamps around the whole chain
    encode(enc, m, qs) {
      const d = this.dev, ro = this.ro, H = ro.layers.length, last = 2 * H;
      let n = 0;
      const pass = (pipe, entries, gx, gy) => {
        const bg = d.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: entries.map((resource, binding) => ({binding, resource: {buffer: resource}}))});
        const desc = {};
        if (qs && n === 0) desc.timestampWrites = {querySet: qs, beginningOfPassWriteIndex: 0};
        if (qs && n === last) desc.timestampWrites = {querySet: qs, endOfPassWriteIndex: 1};
        const c = enc.beginComputePass(desc);
        c.setPipeline(pipe); c.setBindGroup(0, bg); c.dispatchWorkgroups(gx, gy);
        c.end();
        n++;
      };
      for (let h = 0; h < H; h++) {
        const l = ro.layers[h];
        pass(this.gemm, [this.uni([m, l.nin, l.nout, h === 0 ? 2 : 0, ro.S]), h ? this.a[h - 1] : this.x, this.W[h], this.B[h], this.mu, this.z[h], this.a[h]],
             Math.ceil(l.nout / TILE), Math.ceil(m / TILE));
      }
      const ll = ro.layers[H - 1];
      pass(this.headP, [this.uni([m, ll.nout, {f: ro.scale}]), this.z[H - 1], this.a[H - 1], this.H, this.mu, this.g[H - 1], this.e], m, 1);
      for (let h = H - 1; h >= 0; h--) {
        const l = ro.layers[h], out = h ? this.g[h - 1] : this.gp[0];
        pass(this.gemm, [this.uni([m, l.nout, l.nin, h ? 1 | 4 : 1, ro.S]), this.g[h], this.W[h], this.pad[0], this.mu, h ? this.z[h - 1] : this.pad[1], out],
             Math.ceil(l.nin / TILE), Math.ceil(m / TILE));
      }
    }
    copyOut(enc, m) {
      enc.copyBufferToBuffer(this.e, 0, this.eRead, 0, (m + 1) * 4);
      enc.copyBufferToBuffer(this.gp[0], 0, this.gxRead, 0, m * this.ro.F * 4);
    }
    async readBack(m) {
      const F = this.ro.F;
      await Promise.all([this.eRead.mapAsync(GPUMapMode.READ, 0, (m + 1) * 4), this.gxRead.mapAsync(GPUMapMode.READ, 0, m * F * 4)]);
      const eb = this.eRead.getMappedRange(0, (m + 1) * 4).slice(0);
      const hs = new Float32Array(eb, 0, m), flag = new Uint32Array(eb)[m];
      const gx = new Float32Array(this.gxRead.getMappedRange(0, m * F * 4)).slice();
      this.eRead.unmap(); this.gxRead.unmap();
      if (this.error) throw new Error('WebGPU: ' + this.error);
      this.reads = (this.reads || 0) + 1;
      return {hs, gx, flag};
    }
    // x: Float32Array [m][F] (already whitened), mu: Int32Array [m]; returns hs (head sums) and gx = scale dE/dx
    // post(enc, buffer, byteOffset), if given, records more work whose one word lands after the head sums (flag)
    async run(x, mu, m, post) {
      this.upload(x, mu, m);
      const enc = this.dev.createCommandEncoder();
      this.encode(enc, m);
      if (post) post(enc, this.e, m * 4);
      this.copyOut(enc, m);
      this.dev.queue.submit([enc.finish()]);
      return this.readBack(m);
    }
    // the kernels k times back to back, one read-back at the end (inputs must be uploaded)
    async runK(m, k) {
      const enc = this.dev.createCommandEncoder();
      for (let i = 0; i < k; i++) this.encode(enc, m);
      this.copyOut(enc, m);
      this.dev.queue.submit([enc.finish()]);
      return this.readBack(m);
    }
    // GPU kernel time of one call in ms from timestamp queries (device needs 'timestamp-query'); inputs must be uploaded
    async gpuTime(m) {
      const d = this.dev;
      const qs = d.createQuerySet({type: 'timestamp', count: 2});
      const res = d.createBuffer({size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
      const rd = d.createBuffer({size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      const enc = d.createCommandEncoder();
      this.encode(enc, m, qs);
      enc.resolveQuerySet(qs, 0, 2, res, 0);
      enc.copyBufferToBuffer(res, 0, rd, 0, 16);
      d.queue.submit([enc.finish()]);
      await rd.mapAsync(GPUMapMode.READ);
      const t = new BigInt64Array(rd.getMappedRange().slice(0));
      rd.unmap(); qs.destroy(); res.destroy(); rd.destroy();
      return Number(t[1] - t[0]) / 1e6;
    }
  }

  // float64 reference of the same MLP (JS), for the self-test and timing
  function referenceJs(ro, x, mu, m) {
    const H = ro.layers.length, zs = [], as = [];
    let inp = x, w = ro.F;
    for (let h = 0; h < H; h++) {
      const {nin, nout, W, bias} = ro.layers[h];
      const z = new Float32Array(m * nout), a = new Float32Array(m * nout);
      for (let i = 0; i < m; i++) {
        const b = (h ? 0 : mu[i]) * nout;
        for (let n = 0; n < nout; n++) {
          let s = bias[b + n];
          const wr = n * nin, xr = i * nin;
          for (let k = 0; k < nin; k++) s += inp[xr + k] * W[wr + k];
          z[i * nout + n] = s; a[i * nout + n] = s / (1 + Math.exp(-s));
        }
      }
      zs.push(z); as.push(a); inp = a; w = nout;
    }
    const hs = new Float32Array(m);
    let g = new Float32Array(m * w);
    for (let i = 0; i < m; i++) for (let n = 0; n < w; n++) {
      const hv = ro.head[mu[i] * w + n], z = zs[H - 1][i * w + n], s = 1 / (1 + Math.exp(-z));
      hs[i] += hv * as[H - 1][i * w + n];
      g[i * w + n] = ro.scale * hv * s * (1 + z * (1 - s));
    }
    for (let h = H - 1; h >= 0; h--) {
      const {nin, nout, W} = ro.layers[h];
      const gin = new Float32Array(m * nin);
      for (let i = 0; i < m; i++) for (let n = 0; n < nout; n++) {
        const gv = g[i * nout + n], wr = n * nin;
        for (let k = 0; k < nin; k++) gin[i * nin + k] += gv * W[wr + k];
      }
      if (h) for (let q = 0; q < gin.length; q++) { const z = zs[h - 1][q], s = 1 / (1 + Math.exp(-z)); gin[q] *= s * (1 + z * (1 - s)); }
      g = gin;
    }
    return {hs, gx: g};
  }

  root.IlmlipGpu = {detect, parseReadout, Readout, referenceJs};
})(typeof self !== 'undefined' ? self : globalThis);
