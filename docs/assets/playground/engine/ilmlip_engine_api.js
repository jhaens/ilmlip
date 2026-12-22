// IlmlipEngine: wrapper around the WebAssembly build of csrc/cpu_engine.cpp.
//   const engine = await IlmlipEngine.create(modelBytes, {locateFile: f => base + f});
//   const r = engine.compute({positions, numbers | species, neighbors: {off, cj, csh, rev}});
// The arrays are those ilmlip/cpu.py hands to vv_compute (positions in A, csh = Cartesian shifts).
// Returns energy (eV), energyPerAtom, forces (eV/A), virial (9, eV) and nbPairs.
(function (root) {
  'use strict';
  const T = {f32: 'f32', f64: 'f64'};
  const POOL = 8;                       // PTHREAD_POOL_SIZE in build.sh

  function parseModel(bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const hlen = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(u8.subarray(4, 4 + hlen)));
    const base = 4 + hlen;
    const arrays = {};
    for (const a of head.arrays) {
      const n = a.shape.reduce((x, y) => x * y, 1);
      const size = a.dtype === 'float32' || a.dtype === 'int32' ? 4 : 8;
      const at = u8.byteOffset + base + a.offset;
      const src = at % size === 0 ? u8.buffer : u8.slice(base + a.offset, base + a.offset + n * size).buffer;
      const off = at % size === 0 ? at : 0;
      arrays[a.name] = a.dtype === 'float32' ? new Float32Array(src, off, n)
        : a.dtype === 'float64' ? new Float64Array(src, off, n) : new Int32Array(src, off, 2 * n);
    }
    return {head, ints: arrays.ints, floats: arrays.floats};
  }

  class IlmlipEngine {
    static async create(modelBytes, opts = {}) {
      const factory = opts.factory || root.createEngine;
      if (!opts.module && !factory) throw new Error('ilmlip_engine.js is not loaded (no createEngine)');
      const m = opts.module || await factory(opts.locateFile ? {locateFile: opts.locateFile} : {});
      return new IlmlipEngine(m, parseModel(modelBytes), opts.precision);
    }

    constructor(m, model, precision) {
      this.m = m;
      this.header = model.head;
      this.species = model.head.species;
      this.t = T[precision || model.head.precision] || 'f32';
      this.cap = {};
      this.threads = 1;
      this.zIndex = new Map(this.species.map((z, k) => [z, k]));
      this.err = m._malloc(4096);
      const nInts = model.ints.length / 2;                 // int64 as pairs of little-endian words
      const ints = m._malloc(model.ints.length * 4);
      m.HEAP32.set(model.ints, ints >> 2);
      const floats = m._malloc(model.floats.length * 8);
      m.HEAPF64.set(model.floats, floats / 8);
      this.h = m['_vv_create_' + this.t](ints, BigInt(nInts), floats, BigInt(model.floats.length), this.err, 4096);
      m._free(ints);
      m._free(floats);
      if (!this.h) {
        const msg = this._message();
        m._free(this.err);
        throw new Error('engine: ' + msg);
      }
      this.energyPtr = m._malloc(8);
      this.nbPtr = m._malloc(8);
      this.virPtr = m._malloc(72);
    }

    _message() {
      const u = this.m.HEAPU8;
      let e = this.err;
      while (u[e]) e++;
      return new TextDecoder().decode(u.slice(this.err, e));    // a copy: the heap is shared in the threaded build
    }

    _i64(ptr, values) {
      const h = this.m.HEAP32, o = ptr >> 2;
      for (let k = 0; k < values.length; k++) {
        const v = Number(values[k]);
        h[o + 2 * k] = v >>> 0;
        h[o + 2 * k + 1] = v < 0 ? -1 : Math.floor(v / 4294967296);
      }
    }

    _buf(name, bytes) {
      const c = this.cap[name];
      if (!c || c.bytes < bytes) {
        if (c) this.m._free(c.ptr);
        this.cap[name] = {ptr: this.m._malloc(Math.max(bytes, 16) * (c ? 2 : 1)), bytes: Math.max(bytes, 16) * (c ? 2 : 1)};
      }
      return this.cap[name].ptr;
    }

    // thread count for the next calls (ignored by the single-thread build); 0 = automatic
    setThreads(n) { this.threads = Math.max(0, n | 0); }

    // automatic: the cores up to POOL, one thread below 16 atoms
    _nthreads(n) {
      if (typeof SharedArrayBuffer === 'undefined' || !(this.m.HEAPU8.buffer instanceof SharedArrayBuffer)) return 1;
      return this.threads > 0 ? Math.min(this.threads, POOL) : n < 16 ? 1 : Math.min(POOL, (root.navigator && root.navigator.hardwareConcurrency) || 4);
    }

    indices(numbers) {
      const mu = new Int32Array(numbers.length);
      for (let k = 0; k < numbers.length; k++) {
        const j = this.zIndex.get(numbers[k]);
        if (j === undefined) throw new Error('element ' + numbers[k] + ' is not in this model');
        mu[k] = j;
      }
      return mu;
    }

    get nfeat() { return this.m['_vv_nfeat_' + this.t](this.h); }

    // copies the neighbour arrays into the heap, where they stay for the calls that name their nbKey
    setNeighbors(nb, n, key) {
      const m = this.m, nc = nb.cj.length;
      if (nb.off.length !== n + 1 || Number(nb.off[n]) !== nc || nb.rev.length !== nc || nb.csh.length !== 3 * nc)
        throw new Error('engine: inconsistent array sizes');
      const off = this._buf('off', 8 * (n + 1)), cj = this._buf('cj', 4 * nc), csh = this._buf('csh', 24 * nc),
        rev = this._buf('rev', 4 * nc);
      this._i64(off, nb.off);
      m.HEAP32.set(nb.cj, cj >> 2);
      m.HEAPF64.set(nb.csh, csh / 8);
      m.HEAP32.set(nb.rev, rev >> 2);
      this.nbN = n;
      this.nbC = nc;
      this.nbKey = key == null ? null : key;
    }

    // new Cartesian shifts for the same pairs (a changed cell)
    setShifts(csh, key) {
      if (!this.cap.csh || csh.length !== 3 * this.nbC || csh.length * 8 > this.cap.csh.bytes) throw new Error('engine: inconsistent array sizes');
      this.m.HEAPF64.set(csh, this.cap.csh.ptr / 8);
      this.nbKey = key;
    }

    // copies the inputs into the heap; returns the pointers and the atom count. Without inp.neighbors the
    // arrays of the earlier call with the same inp.nbKey are used.
    _load(inp) {
      if (!this.h) throw new Error('engine destroyed');
      const m = this.m, pos = inp.positions, nb = inp.neighbors;
      const n = pos.length / 3;
      const mu = inp.species || this.indices(inp.numbers);
      if (mu.length !== n) throw new Error('engine: inconsistent array sizes');
      if (nb) this.setNeighbors(nb, n, inp.nbKey);
      else if (inp.nbKey == null || inp.nbKey !== this.nbKey || this.nbN !== n) throw new Error('engine: neighbour list not loaded');
      const c = this.cap;
      const p = {
        n, mu,
        pos: this._buf('pos', 24 * n), mu_: this._buf('mu', 4 * n), off: c.off.ptr, cj: c.cj.ptr, csh: c.csh.ptr, rev: c.rev.ptr,
        ea: this._buf('ea', 8 * n), f: this._buf('f', 24 * n),
      };
      m.HEAPF64.set(pos, p.pos / 8);
      m.HEAP32.set(mu, p.mu_ >> 2);
      return p;
    }

    _result(p) {
      const m = this.m, H = m.HEAPF64, n = p.n;
      return {
        energy: H[this.energyPtr / 8],
        energyPerAtom: H.slice(p.ea / 8, p.ea / 8 + n),
        forces: H.slice(p.f / 8, p.f / 8 + 3 * n),
        virial: H.slice(this.virPtr / 8, this.virPtr / 8 + 9),
        nbPairs: m.HEAP32[this.nbPtr >> 2],
      };
    }

    compute(inp) {
      const m = this.m, p = this._load(inp), n = p.n;
      const rc = m['_vv_compute_' + this.t](this.h, n, p.pos, p.mu_, p.off, p.cj, p.csh, p.rev, this.energyPtr,
        p.ea, p.f, this.virPtr, this.nbPtr, this._nthreads(n), this.err, 4096);
      if (rc) throw new Error('engine: ' + this._message());
      return this._result(p);
    }

    // Split call for an external readout. features() runs the engine up to the readout input and returns
    // {x, species, n, nfeat}: x is a Float32Array [n][nfeat] of whitened features, a view on the engine's
    // memory that is valid until the next engine call (copy or upload it first). finish(hs, gx) takes the
    // readout's per-atom head sums hs[n] and gx[n][nfeat] = scale * dE/dx (f32, as ilmlip/gpu.js returns them)
    // and returns what compute() returns. The inputs are the ones of the preceding features() call.
    features(inp) {
      const m = this.m, p = this._load(inp), n = p.n;
      const nf = this.nfeat;
      const xp = this._buf('x', 4 * n * nf);
      const rc = m['_vv_features_' + this.t](this.h, n, p.pos, p.mu_, p.off, p.cj, p.csh, p.rev, xp, this._nthreads(n),
        this.err, 4096);
      if (rc) throw new Error('engine: ' + this._message());
      this.pending = {p, nf, threads: this._nthreads(n)};
      return {x: new Float32Array(m.HEAPU8.buffer, xp, n * nf), species: p.mu, n, nfeat: nf};
    }

    // Like features(), but for when x is computed elsewhere (e.g. on the GPU) and only needed as
    // input to finish(): it does the same engine-side setup (filter/geometry/message passing) without
    // also computing x and the last layer's forward a first time, since finish() recomputes the last
    // layer's forward anyway (see cpu_engine.cpp's split<T>, mode 3). Returns {species, n}; call
    // finish(hs, gx) next, same as after features().
    prepare(inp) {
      const m = this.m, p = this._load(inp), n = p.n;
      const rc = m['_vv_prepare_' + this.t](this.h, n, p.pos, p.mu_, p.off, p.cj, p.csh, p.rev, this._nthreads(n),
        this.err, 4096);
      if (rc) throw new Error('engine: ' + this._message());
      this.pending = {p, nf: this.nfeat, threads: this._nthreads(n)};
      return {species: p.mu, n};
    }

    finish(hs, gx) {
      const pd = this.pending, m = this.m;
      if (!pd) throw new Error('engine: finish() without features()');
      const {p, nf} = pd, n = p.n;
      if (hs.length < n || gx.length < n * nf) throw new Error('engine: readout output too short');
      const hp = this._buf('hs', 4 * n), gp = this._buf('gx', 4 * n * nf);
      m.HEAPF32.set(hs.subarray(0, n), hp >> 2);
      m.HEAPF32.set(gx.subarray(0, n * nf), gp >> 2);
      this.pending = null;
      const rc = m['_vv_finish_' + this.t](this.h, n, p.pos, p.mu_, p.off, p.cj, p.csh, p.rev, hp, gp, this.energyPtr,
        p.ea, p.f, this.virPtr, this.nbPtr, pd.threads, this.err, 4096);
      if (rc) throw new Error('engine: ' + this._message());
      return this._result(p);
    }

    // frees the model; an opts.module stays alive
    // cumulative seconds per stage: filter+pre, mid, last, back, force; the sixth is the readout inside last
    timers() {
      const q = this.m._malloc(48);
      this.m['_vv_timers_' + this.t](this.h, q);
      const r = Array.from(this.m.HEAPF64.subarray(q / 8, q / 8 + 6));
      this.m._free(q);
      return r;
    }

    destroy() {
      if (!this.h) return;
      this.m['_vv_free_' + this.t](this.h);
      for (const c of Object.values(this.cap)) this.m._free(c.ptr);
      for (const p of [this.err, this.energyPtr, this.nbPtr, this.virPtr]) this.m._free(p);
      this.h = 0;
      this.cap = {};
    }
  }

  root.IlmlipEngine = IlmlipEngine;
  if (typeof module !== 'undefined' && module.exports) module.exports = IlmlipEngine;
})(typeof self !== 'undefined' ? self : globalThis);
