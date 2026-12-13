// IlmlipNl: wrapper around the WebAssembly build of docs/wasm/neighbours.cpp.
//   const nl = await IlmlipNl.create({locateFile});
//   const n = nl.build({positions, cell, pbc, species, rc, nsp, reach, skin});   // pair count
//   nl.views()  // {off, cj, rev, csh}: views on this module's memory, valid until the next call
(function (root) {
  'use strict';

  class IlmlipNl {
    static async create(opts = {}) {
      const factory = opts.factory || root.createNl;
      if (!factory) throw new Error('ilmlip_nl.js is not loaded (no createNl)');
      return new IlmlipNl(await factory(opts.locateFile ? {locateFile: opts.locateFile} : {}));
    }

    constructor(m) {
      this.m = m;
      this.cap = {};
      this.n = 0;
      this.nc = 0;
    }

    _buf(name, bytes) {
      const c = this.cap[name];
      if (!c || c.bytes < bytes) {
        if (c) this.m._free(c.ptr);
        this.cap[name] = {ptr: this.m._malloc(Math.max(bytes, 16)), bytes: Math.max(bytes, 16)};
      }
      return this.cap[name].ptr;
    }

    // rc: nsp x nsp pair cutoffs or null. Returns the number of pairs.
    build({positions, cell, pbc, species, rc, nsp, reach, skin}) {
      const m = this.m, n = positions.length / 3;
      const pp = this._buf('pos', 8 * positions.length), cp = this._buf('cell', 72), bp = this._buf('pbc', 12),
        mp = this._buf('mu', 4 * n), rp = rc ? this._buf('rc', 8 * rc.length) : 0;
      m.HEAPF64.set(positions, pp / 8);
      m.HEAPF64.set(cell, cp / 8);
      m.HEAP32.set(pbc, bp >> 2);
      m.HEAP32.set(species, mp >> 2);
      if (rc) m.HEAPF64.set(rc, rp / 8);
      const nc = m._nl_build(n, pp, cp, bp, reach, mp, rp, nsp, skin);
      if (nc < 0) throw new Error('neighbour list failed (' + nc + ')');
      this.n = n;
      this.nc = nc;
      return nc;
    }

    setCell(cell) {
      const cp = this._buf('cell', 72);
      this.m.HEAPF64.set(cell, cp / 8);
      this.m._nl_set_cell(cp);
    }

    get minDistance() { return this.m._nl_min_distance(); }

    views() {
      const m = this.m, {n, nc} = this;
      return {
        off: new Int32Array(m.HEAP32.buffer, m._nl_off(), n + 1),
        cj: new Int32Array(m.HEAP32.buffer, m._nl_cj(), nc),
        rev: new Int32Array(m.HEAP32.buffer, m._nl_rev(), nc),
        csh: new Float64Array(m.HEAPF64.buffer, m._nl_csh(), 3 * nc),
      };
    }
  }

  root.IlmlipNl = IlmlipNl;
  if (typeof module !== 'undefined' && module.exports) module.exports = IlmlipNl;
})(typeof self !== 'undefined' ? self : globalThis);
