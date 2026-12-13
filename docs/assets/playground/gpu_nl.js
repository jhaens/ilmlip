// WebGPU neighbour list: cell binning on the device, candidate pairs within the cutoff plus skin over the
// periodic images of a general cell, fixed-width rows with an overflow counter, reverse-bond slots, and a
// displacement check that decides on the device whether the list is still valid. Classic script, adds
// NeighbourList to IlmlipGpu (load after gpu.js). The list stays in device buffers; rebuild() reads back the
// rows once and turns them into the CSR arrays the CPU engine takes (off, cj, csh, rev).
'use strict';
(function (root) {
  const WG = 64;
  const ALL_PAIRS = 128;                                // up to this many atoms one bin holds everything

  const WGSL = `
struct P {
  invc: array<vec4<f32>, 3>, cell: array<vec4<f32>, 3>, lo: vec4<f32>, span: vec4<f32>,
  nb: vec4<i32>,   // bins per axis, atom count
  rr: vec4<i32>,   // bin offsets searched per axis, row width
  pb: vec4<i32>,   // periodic per axis, species count
  c: vec4<i32>,    // bins in total
};
struct Q { m: array<vec4<f32>, 3>, v: vec4<f32>, n: vec4<u32> };   // v: strain, skin, reach
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read_write> pw: array<f32>;      // positions wrapped into the cell
@group(0) @binding(3) var<storage, read_write> img: array<i32>;     // per atom: wrapping shift (3), bin
@group(0) @binding(4) var<storage, read> mu: array<i32>;
@group(0) @binding(5) var<storage, read> rc2: array<f32>;           // (cutoff + skin)^2 per species pair
@group(0) @binding(6) var<storage, read_write> sorted: array<u32>;
@group(0) @binding(7) var<storage, read_write> start: array<u32>;
@group(0) @binding(8) var<storage, read_write> cnt: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> rows: array<atomic<i32>>;  // [max count, min d^2, -, -, count per atom, rows of 5: j, shift xyz, reverse slot]
@group(0) @binding(10) var<storage, read> refp: array<f32>;
@group(0) @binding(11) var<storage, read_write> flag: array<atomic<u32>>;
@group(0) @binding(12) var<uniform> q: Q;

@compute @workgroup_size(${WG})
fn bin(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= u32(p.nb.w)) { return; }
  let r = vec3<f32>(pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u]);
  var b = vec3<i32>(0);
  var s = vec3<i32>(0);
  for (var k = 0u; k < 3u; k++) {
    let f = dot(r, p.invc[k].xyz);
    var fw = f;
    if (p.pb[k] != 0) { s[k] = i32(floor(f)); fw = f - f32(s[k]); }
    b[k] = clamp(i32(floor((fw - p.lo[k]) / p.span[k] * f32(p.nb[k]))), 0, p.nb[k] - 1);
  }
  let w = r - f32(s.x) * p.cell[0].xyz - f32(s.y) * p.cell[1].xyz - f32(s.z) * p.cell[2].xyz;
  let id = b.x + p.nb.x * (b.y + p.nb.y * b.z);
  pw[3u * i] = w.x; pw[3u * i + 1u] = w.y; pw[3u * i + 2u] = w.z;
  img[4u * i] = s.x; img[4u * i + 1u] = s.y; img[4u * i + 2u] = s.z; img[4u * i + 3u] = id;
  atomicAdd(&cnt[u32(id)], 1u);
}

@compute @workgroup_size(1)
fn scan() {
  var run = 0u;
  for (var b = 0u; b < u32(p.c.x); b++) {
    start[b] = run;
    run += atomicExchange(&cnt[b], 0u);
  }
  start[u32(p.c.x)] = run;
}

@compute @workgroup_size(${WG})
fn scatter(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= u32(p.nb.w)) { return; }
  let b = u32(img[4u * i + 3u]);
  sorted[start[b] + atomicAdd(&cnt[b], 1u)] = i;
}

// periodic axis: image index and bin inside the cell; open axis: no image, or bin -1 outside the range
fn wrapBin(bb: i32, nb: i32, pbc: i32) -> vec2<i32> {
  if (pbc != 0) {
    var t = bb / nb;
    if (bb % nb < 0) { t -= 1; }
    return vec2<i32>(t, bb - t * nb);
  }
  if (bb < 0 || bb >= nb) { return vec2<i32>(0, -1); }
  return vec2<i32>(0, bb);
}

@compute @workgroup_size(${WG})
fn pairs(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  let n = u32(p.nb.w);
  if (i >= n) { return; }
  let W = u32(p.rr.w);
  let ri = vec3<f32>(pw[3u * i], pw[3u * i + 1u], pw[3u * i + 2u]);
  let si = vec3<i32>(img[4u * i], img[4u * i + 1u], img[4u * i + 2u]);
  let id = img[4u * i + 3u];
  let bi = vec3<i32>(id % p.nb.x, (id / p.nb.x) % p.nb.y, id / (p.nb.x * p.nb.y));
  let row = u32(mu[i]) * u32(p.pb.w);
  var k = 0u;
  for (var dz = -p.rr.z; dz <= p.rr.z; dz++) {
    let wz = wrapBin(bi.z + dz, p.nb.z, p.pb.z);
    if (wz.y < 0) { continue; }
    for (var dy = -p.rr.y; dy <= p.rr.y; dy++) {
      let wy = wrapBin(bi.y + dy, p.nb.y, p.pb.y);
      if (wy.y < 0) { continue; }
      for (var dx = -p.rr.x; dx <= p.rr.x; dx++) {
        let wx = wrapBin(bi.x + dx, p.nb.x, p.pb.x);
        if (wx.y < 0) { continue; }
        let t = vec3<i32>(wx.x, wy.x, wz.x);
        let sh = f32(t.x) * p.cell[0].xyz + f32(t.y) * p.cell[1].xyz + f32(t.z) * p.cell[2].xyz;
        let bn = u32(wx.y + p.nb.x * (wy.y + p.nb.y * wz.y));
        for (var a = start[bn]; a < start[bn + 1u]; a++) {
          let j = sorted[a];
          if (j == i && all(t == vec3<i32>(0))) { continue; }
          let v = vec3<f32>(pw[3u * j], pw[3u * j + 1u], pw[3u * j + 2u]) + sh - ri;
          let d2 = dot(v, v);
          if (d2 < rc2[row + u32(mu[j])]) {
            if (k < W) {
              let S = t - vec3<i32>(img[4u * j], img[4u * j + 1u], img[4u * j + 2u]) + si;
              let at = 4u + n + (i * W + k) * 5u;
              atomicStore(&rows[at], i32(j));
              atomicStore(&rows[at + 1u], S.x); atomicStore(&rows[at + 2u], S.y); atomicStore(&rows[at + 3u], S.z);
              atomicStore(&rows[at + 4u], -1);
            }
            k++;
            atomicMin(&rows[1], bitcast<i32>(d2));
          }
        }
      }
    }
  }
  atomicStore(&rows[4u + i], i32(k));
  atomicMax(&rows[0], i32(k));
}

// reverse slot of every pair: the entry (i, -shift) in the row of j
@compute @workgroup_size(${WG})
fn reverse(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = u32(p.nb.w);
  let W = u32(p.rr.w);
  let s = g.x;
  let i = s / W;
  let k = s % W;
  if (i >= n || k >= min(u32(atomicLoad(&rows[4u + i])), W)) { return; }
  let at = 4u + n + s * 5u;
  let j = u32(atomicLoad(&rows[at]));
  let S = vec3<i32>(atomicLoad(&rows[at + 1u]), atomicLoad(&rows[at + 2u]), atomicLoad(&rows[at + 3u]));
  for (var m = 0u; m < min(u32(atomicLoad(&rows[4u + j])), W); m++) {
    let b = 4u + n + (j * W + m) * 5u;
    if (u32(atomicLoad(&rows[b])) == i && atomicLoad(&rows[b + 1u]) == -S.x && atomicLoad(&rows[b + 2u]) == -S.y && atomicLoad(&rows[b + 3u]) == -S.z) {
      atomicStore(&rows[at + 4u], i32(j * W + m));
      return;
    }
  }
}

// the list holds every pair within the cutoff while 2 * (largest move from the reference, carried along with
// the cell) + strain * reach stays below the skin; a NaN counts as failed
@compute @workgroup_size(${WG})
fn check(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= q.n.x) { return; }
  let r = vec3<f32>(pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u]);
  let f = vec3<f32>(refp[3u * i], refp[3u * i + 1u], refp[3u * i + 2u]);
  let d = r - (f.x * q.m[0].xyz + f.y * q.m[1].xyz + f.z * q.m[2].xyz);
  if (!(2.0 * sqrt(dot(d, d)) + q.v.x * q.v.z < q.v.y)) { atomicOr(&flag[0], 1u); }
}`;

  const same = (a, b) => {
    if (a.length !== b.length) return false;
    for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return false;
    return true;
  };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return a.map((v) => v / l); };
  const det3 = (m) => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  function inv3(m) {
    const [a, b, c, d, e, f, g, h, i] = m, dt = det3(m);
    return [e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f,
      d * h - e * g, b * g - a * h, a * e - b * d].map((v) => v / dt);
  }
  const mul3 = (a, b) => {
    const o = new Array(9).fill(0);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) o[3 * r + c] += a[3 * r + k] * b[3 * k + c];
    return o;
  };

  // rows without a lattice vector (open axes) get unit vectors perpendicular to the others
  function completeCell(c) {
    const rows = [0, 1, 2].map((k) => Array.from(c.slice(3 * k, 3 * k + 3)));
    const empty = rows.map((r) => Math.hypot(...r) < 1e-12);
    const left = empty.filter(Boolean).length;
    if (left === 3) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    if (left === 2) {
      const a = rows[empty.indexOf(false)];
      const ax = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].sort((x, y) => Math.abs(x[0] * a[0] + x[1] * a[1] + x[2] * a[2]) - Math.abs(y[0] * a[0] + y[1] * a[1] + y[2] * a[2]))[0];
      const u = unit(cross(a, ax)), v = unit(cross(a, u));
      let at = 0;
      rows.forEach((r, k) => { if (empty[k]) rows[k] = at++ ? v : u; });
    } else if (left === 1) {
      const k = empty.indexOf(true), o = [0, 1, 2].filter((m) => m !== k);
      rows[k] = unit(k === 1 ? cross(rows[o[1]], rows[o[0]]) : cross(rows[o[0]], rows[o[1]]));
    }
    return rows.flat();
  }

  class NeighbourList {
    static async create(device) {
      const nl = new NeighbourList();
      nl.dev = device;
      device.addEventListener('uncapturederror', (e) => { nl.error = e.error.message; });
      const module = device.createShaderModule({code: WGSL});
      nl.pipe = {};
      for (const k of ['bin', 'scan', 'scatter', 'pairs', 'reverse', 'check']) {
        nl.pipe[k] = await device.createComputePipelineAsync({layout: 'auto', compute: {module, entryPoint: k}});
      }
      nl.L = null; nl.W = 0; nl.cap = {};
      nl.stats = {rebuilds: 0, retries: 0, reads: 0, bytes: 0};
      return nl;
    }

    buf(name, bytes, usage) {
      const c = this.cap[name];
      if (c && c.size >= bytes) return c;
      if (c) c.destroy();
      return (this.cap[name] = this.dev.createBuffer({size: Math.max(16, Math.ceil(bytes / 4) * 4), usage}));
    }

    destroy() {
      for (const b of Object.values(this.cap)) b.destroy();
      this.cap = {};
      this.L = null;
    }

    // a: {pos Float64 [n][3], mu Int32 [n], nsp, rc Float64 [nsp][nsp] (pair cutoffs), skin, cell Float64 [9], pbc [3]}
    async rebuild(a) {
      const d = this.dev, n = a.pos.length / 3, nsp = a.nsp;
      if (!(n > 0)) throw new Error('neighbour list: no atoms');
      const pbc = a.pbc.map((v) => (v ? 1 : 0));
      const cw = completeCell(a.cell), ic = inv3(cw);
      if (!ic.every(Number.isFinite)) throw new Error('neighbour list: singular cell');
      const rc2 = new Float32Array(nsp * nsp);
      const present = new Set(a.mu);
      let reach = 0;
      for (let s = 0; s < nsp; s++) for (let t = 0; t < nsp; t++) {
        const c = Math.min(a.rc[s * nsp + t], a.rc[t * nsp + s]) + a.skin;
        rc2[s * nsp + t] = c * c;
        if (present.has(s) && present.has(t)) reach = Math.max(reach, c);
      }
      const rch = reach * (1 + 1e-4) + 1e-5;
      // fractional extent of the atoms along open axes; bins span it
      const lo = [0, 0, 0], span = [1, 1, 1], h = [0, 1, 2].map((k) => 1 / Math.hypot(ic[k], ic[3 + k], ic[6 + k]));
      for (let k = 0; k < 3; k++) {
        if (pbc[k]) continue;
        let mn = Infinity, mx = -Infinity;
        for (let i = 0; i < n; i++) {
          const f = a.pos[3 * i] * ic[k] + a.pos[3 * i + 1] * ic[3 + k] + a.pos[3 * i + 2] * ic[6 + k];
          if (f < mn) mn = f;
          if (f > mx) mx = f;
        }
        lo[k] = mn; span[k] = Math.max(mx - mn, 1e-6);
      }
      const ext = [0, 1, 2].map((k) => span[k] * h[k]);
      const nb = ext.map((e) => (n <= ALL_PAIRS ? 1 : Math.min(64, Math.max(1, Math.floor(e / rch)))));
      while (nb[0] * nb[1] * nb[2] > 2 * n) { const k = nb.indexOf(Math.max(...nb)); nb[k] = Math.max(1, nb[k] >> 1); }
      const rr = [0, 1, 2].map((k) => { const r = Math.ceil(rch * nb[k] / ext[k]); return pbc[k] ? r : Math.min(r, nb[k] - 1); });
      const nbins = nb[0] * nb[1] * nb[2];

      const lim = d.limits, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const pos = new Float32Array(a.pos);
      const mk = (name, bytes, usage = st) => this.buf(name, bytes, usage);
      const P = mk('P', 192, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const bufs = {
        pos: mk('pos', 12 * n), pw: mk('pw', 12 * n), img: mk('img', 16 * n), mu: mk('mu', 4 * n), rc2: mk('rc2', 4 * nsp * nsp),
        sorted: mk('sorted', 4 * n), start: mk('start', 4 * (nbins + 1)), cnt: mk('cnt', 4 * nbins), ref: mk('ref', 12 * n),
        flag: mk('flag', 4), Q: mk('Q', 80, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST),
      };
      d.queue.writeBuffer(bufs.pos, 0, pos);
      d.queue.writeBuffer(bufs.ref, 0, pos);
      d.queue.writeBuffer(bufs.mu, 0, a.mu);
      d.queue.writeBuffer(bufs.rc2, 0, rc2);

      let W = Math.max(8, this.W), res = null, maxCount = 0;
      for (let attempt = 0; attempt < 4; attempt++) {
        const bytes = 4 * (4 + n + 5 * n * W);
        if (bytes > Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize) || n * W > 65535 * WG) throw new Error(`neighbour list of ${n} atoms is too large for this adapter`);
        bufs.out = mk('out', bytes);
        const rd = mk('read', bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const u = new ArrayBuffer(192), f = new Float32Array(u), iv = new Int32Array(u);
        for (let k = 0; k < 3; k++) {
          f.set([ic[k], ic[3 + k], ic[6 + k]], 4 * k);
          f.set(cw.slice(3 * k, 3 * k + 3), 12 + 4 * k);
        }
        f.set([...lo, 0], 24); f.set([...span, 0], 28);
        iv.set([...nb, n], 32); iv.set([...rr, W], 36); iv.set([...pbc, nsp], 40); iv.set([nbins, 0, 0, 0], 44);
        d.queue.writeBuffer(P, 0, u);
        d.queue.writeBuffer(bufs.out, 0, new Int32Array([0, 0x7f7fffff, 0, 0]));
        const enc = d.createCommandEncoder();
        enc.clearBuffer(bufs.cnt);
        const run = (k, groups, ids) => {
          const bg = d.createBindGroup({layout: this.pipe[k].getBindGroupLayout(0),
            entries: ids.map((b) => ({binding: b, resource: {buffer: b === 0 ? P : b === 12 ? bufs.Q : bufs[['', 'pos', 'pw', 'img', 'mu', 'rc2', 'sorted', 'start', 'cnt', 'out', 'ref', 'flag'][b]]}}))});
          const c = enc.beginComputePass();
          c.setPipeline(this.pipe[k]); c.setBindGroup(0, bg); c.dispatchWorkgroups(groups);
          c.end();
        };
        const per = Math.ceil(n / WG);
        run('bin', per, [0, 1, 2, 3, 8]);
        run('scan', 1, [0, 7, 8]);
        run('scatter', per, [0, 3, 6, 7, 8]);
        run('pairs', per, [0, 2, 3, 4, 5, 6, 7, 9]);
        run('reverse', Math.ceil(n * W / WG), [0, 9]);
        enc.copyBufferToBuffer(bufs.out, 0, rd, 0, bytes);
        d.queue.submit([enc.finish()]);
        await rd.mapAsync(GPUMapMode.READ, 0, bytes);
        res = new Int32Array(rd.getMappedRange(0, bytes).slice(0));
        rd.unmap();
        this.stats.reads++; this.stats.bytes += bytes;
        if (this.error) throw new Error('WebGPU: ' + this.error);
        maxCount = res[0];
        if (maxCount <= W) break;
        W = Math.ceil(maxCount * 1.25 / 8) * 8;                // overflow: the rows were cut, again with room
        this.stats.retries++;
      }
      if (maxCount > W) throw new Error('neighbour list rows overflow');
      this.W = W;
      this.stats.rebuilds++;
      const dmin = new Float32Array(res.buffer, 4, 1)[0];
      if (maxCount && Math.sqrt(dmin) < 0.1) throw Object.assign(new Error(`two atoms ${Math.sqrt(dmin).toPrecision(3)} A apart`), {close: true});

      // rows -> CSR; a pair without a reverse (borderline in f32) is dropped
      const base = 4 + n, at = (s) => base + 5 * s;
      const slot = new Int32Array(n * W).fill(-1), off = new Float64Array(n + 1);
      let nc = 0;
      for (let i = 0; i < n; i++) {
        const c = Math.min(res[4 + i], W);
        for (let k = 0; k < c; k++) if (res[at(i * W + k) + 4] >= 0) slot[i * W + k] = nc++;
        off[i + 1] = nc;
      }
      const cj = new Int32Array(nc), S = new Int32Array(3 * nc), rev = new Int32Array(nc);
      for (let s = 0; s < n * W; s++) {
        const m = slot[s];
        if (m < 0) continue;
        cj[m] = res[at(s)]; S[3 * m] = res[at(s) + 1]; S[3 * m + 1] = res[at(s) + 2]; S[3 * m + 2] = res[at(s) + 3];
        rev[m] = slot[res[at(s) + 4]];
      }
      this.L = {n, mu: Int32Array.from(a.mu), pbc, rc: Float64Array.from(a.rc), skin: a.skin, reach, cell: Float64Array.from(a.cell),
        cur: null, S, neigh: {off, cj, csh: new Float64Array(3 * nc), rev}};
      this.refresh(a.cell);
      return this.L.neigh;
    }

    // csh = shift @ cell
    refresh(cell) {
      const L = this.L, S = L.S, csh = L.neigh.csh;
      for (let m = 0; m < S.length; m += 3) {
        for (let c = 0; c < 3; c++) csh[m + c] = S[m] * cell[c] + S[m + 1] * cell[3 + c] + S[m + 2] * cell[6 + c];
      }
      L.cur = Float64Array.from(cell);
    }

    // uploads the positions, loads the check; false when the list cannot be used for this input
    prepare(a) {
      const L = this.L;
      if (!L || L.n !== a.pos.length / 3 || L.skin !== a.skin || !same(L.mu, a.mu) || !same(L.rc, a.rc) ||
          !same(L.pbc, a.pbc.map((v) => (v ? 1 : 0)))) return false;
      let M = [1, 0, 0, 0, 1, 0, 0, 0, 1], strain = 0;
      if (!same(L.cell, a.cell)) {
        if (Math.abs(det3(L.cell)) < 1e-12 || Math.abs(det3(a.cell)) < 1e-12) return false;
        M = mul3(inv3(L.cell), a.cell);
        strain = Math.hypot(...M.map((v, k) => v - (k % 4 ? 0 : 1)));
      }
      if (!same(L.cur, a.cell)) this.refresh(a.cell);
      const u = new ArrayBuffer(80), f = new Float32Array(u);
      for (let k = 0; k < 3; k++) f.set(M.slice(3 * k, 3 * k + 3), 4 * k);
      f.set([strain, L.skin, L.reach, 0], 12);
      new Uint32Array(u)[16] = L.n;
      this.dev.queue.writeBuffer(this.cap.Q, 0, u);
      this.dev.queue.writeBuffer(this.cap.pos, 0, Float32Array.from(a.pos));
      return true;
    }

    get neigh() { return this.L.neigh; }

    // records the displacement check; its flag (1 = rebuild) is copied to dst at byte dstOff
    encodeCheck(enc, dst, dstOff) {
      const c = this.cap;
      enc.clearBuffer(c.flag);
      const bg = this.dev.createBindGroup({layout: this.pipe.check.getBindGroupLayout(0), entries: [
        {binding: 1, resource: {buffer: c.pos}}, {binding: 10, resource: {buffer: c.ref}},
        {binding: 11, resource: {buffer: c.flag}}, {binding: 12, resource: {buffer: c.Q}}]});
      const p = enc.beginComputePass();
      p.setPipeline(this.pipe.check); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(this.L.n / WG));
      p.end();
      enc.copyBufferToBuffer(c.flag, 0, dst, dstOff, 4);
    }
  }

  root.IlmlipGpu = root.IlmlipGpu || {};
  root.IlmlipGpu.NeighbourList = NeighbourList;
})(typeof self !== 'undefined' ? self : globalThis);
