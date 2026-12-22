// Model packer for the GPU feature pipeline: parses a model .bin's int/float streams (the same
// format gpu.js's parseReadout() reads the readout section of) into flat typed arrays for the
// forward-only radial/angular/message-passing/Gram feature computation (engine.features(inp) on
// the CPU side, csrc/cpu_engine.cpp's Engine<T>::load() + mode==1 of compute()). No WGSL here,
// no backward pass: this is the buffer-layout contract other kernels are written against.
//
// Buffer-layout contract (array name: shape - meaning):
//   S, L, lmax, lmaxFeat, nb, chebP, rcut, scale: model scalars (S species, L message layers,
//     nb Chebyshev radial channels, chebP envelope polynomial degree -- see geometry_lanes()).
//   nLm = (lmax+1)^2, nLmFeat = (lmaxFeat+1)^2, degLm: Int32Array[nLm] - the degree l of each lm
//     index (l,m) in the fixed (l, m=-l..l) ordering cpu_engine.cpp uses throughout.
//   Harmonics (derived purely from lmax at parse time, NOT stored in the file -- ported from
//     build_harmonics()/Monomials in cpu_engine.cpp): nMono, monoParent/monoAxis: Int32Array[nMono]
//     (monomial DAG: m[i] = m[monoParent[i]] * u[monoAxis[i]], m[0] = 1, root has parent/axis -1);
//     shOff: Int32Array[nLm+1], shIdx/shCoef: Int32Array/Float32Array[shOff[nLm]] (CSR: solid
//     harmonic Y_lm = sum_{t in [shOff[lm],shOff[lm+1])} shCoef[t] * m[shIdx[t]]).
//   Candidate filter / radial envelope (FILTER + geometry_lanes, run once per structure before any
//     layer): vc (bool, volume-cutoff tables present), vcRc2/vcScale: Float32Array[S*S] (species-pair
//     extra cutoff r^2 and bond-vector prescale -- a bond is kept only if r^2 < rcut^2 AND, if vc,
//     r^2 < vcRc2[mu_i*S+mu_j]; its vector is then scaled by vcScale[mu_i*S+mu_j] before geometry/
//     radial/angular; this is IN ADDITION to whatever (looser) radius the neighbour list itself used).
//   Per-structure, per-ordered-species-pair radial FiLM table (build_pair(), run once per structure,
//     not per model): chan/chanOff: Int32Array[lmax+1] (channels per degree l, offset in a film row),
//     pW/pWb: Float32Array[sum_l nb*chan[l]] with pWOff: Int32Array[lmax+2] (per-degree radial
//     weights, same shape, read with the same offsets), pchem0: Float32Array[S*chan[0]], pfilm:
//     Float32Array[S*S*2*tot] (tot = chanOff[lmax]+chan[lmax]; gamma = pfilm[(a*S+b)*2*tot+chanOff[l]+c],
//     beta = same + tot). Build per present ordered pair (a,b): Fl[l][q,c] = (pW[l][q,c]*(1+gamma) +
//     pWb[l][q,c]*beta) * pchem0[b*chan[0]+c]. Scatter Fl into a per-pair table `tab` of psz elements:
//     tab[pC + (l*nb+q)*C + c] = Fl[l][q,c], at each block's own pC (layer0BlockPC[k] for layer 0's
//     k-th block, msgPC shared by every message layer t=1..L-1) and at the back-flow's bC (see below).
//     psz is the per-pair table size; a GPU pass needs this table only for ordered pairs actually
//     present in the structure (S^2 in the worst case, like ptabs in cpu_engine.cpp).
//   Back-flow (layer 1 always has it active in every model -- read_pairs() sets lay[1].bf = true
//     unconditionally): nbf (back-flow degrees, 0..nbf-1), Cm (= layer 1's block C), pM: Float32Array
//     [sum_{l<nbf} chan[l]*Cm] with pMOff: Int32Array[nbf+1] (per-degree projection chan[l] x Cm),
//     bC (offset of the back-flow part of `tab`, shape [nbf][nb][Cm], via v = sum_c Fl[l][q,c]*pM[l][c,n]).
//     Forward use (backflow_fwd): on bond (i,j) of layer 1, Q[l] = sum_q g_q(b) * tab(mu_j,mu_i)[bC+(l*nb+q)*Cm+:]
//     (species order REVERSED: table of neighbour j as centre, i as neighbour); Ie[r] = I_j[r] +
//     f_j * ((degLm[r]&1) ? Y_r(u) : -Y_r(u)) * Q[degLm[r]], f_j = neighbour j's layer-0 gate factor
//     (1 if gate is off), r ranges over nbf*nbf (= layer 1's nI).
//   Layers 0..L-1, each a list of "blocks" (layer 0: 1+ per channel-group; layers 1..L-1: exactly 1).
//     Packed as parallel arrays indexed by a flat block id (iterate layer 0's blocks first, then one
//     block per later layer, in file order == layer order): blockLayer/blockC/blockCp/blockNbase/
//     blockNrows/blockNl/blockLo/blockFoff: Int32Array[nBlocks] (Cp = C rounded up to 8, a CPU SIMD
//     artefact kept only so Cp-shaped arrays below line up with cpu_engine.cpp; a WGSL kernel is free
//     to use C directly). Per block, products_forward's sparse CG term list as a row-CSR over its
//     product rows [nbase, nrows): termRowOff: Int32Array[nrows-nbase+1] (own array per block, offset
//     blockTermOff[k]/blockTermCount via blockTermRowOff running array -- see blockTermRowOffOff
//     below), termA/termB/termCg: Float32Array/Int32Array, sorted and grouped by output row o:
//     P[o] = sum_{t in [termRowOff[o-nbase], termRowOff[o-nbase+1])} termCg[t] * P[termA[t]] * P[termB[t]].
//     frows: Int32Array[sum of nfrows] (own array per block via blockFrowsOff) -- rows of P copied
//     into the feature vector x at columns [blockFoff[k], blockFoff[k]+C) per listed row, in order.
//     (All per-block variable-length arrays are concatenated across blocks with an Int32Array offset
//     array blockTermRowOffOff[nBlocks+1] / blockFrowsOff[nBlocks+1] into termRowOff / frows; indexing
//     block k's own termRowOff is termRowOff.subarray(blockTermRowOffOff[k], blockTermRowOffOff[k+1]).)
//   Layer 0 density (layer0_density, fully local per atom): for block k with degrees deg 0..nl-1,
//     nbase = nl*nl rows (one per lm with deg[lm]<nl): A[lm][c] = sum over neighbour species s present
//     of sum_q G_s[lm][q] * tab(mu_i,s)[layer0BlockPC[k] + (deg[lm]*nb+q)*C + c], G_s[lm][q] = sum over
//     bonds to species s of Y_lm(bond)*g_q(bond).
//   Messages, one entry per layer t=1..L-1 (own index mt = t-1): msgNI: Int32Array[L-1] (message
//     vector count nI); reduction rows (Ly.reduce_*, dense weight GEMV per row, NOT the CPU's weight-
//     dedup row-grouping -- that was an AVX-batching convenience, dropped here since a GPU thread per
//     row needs no such grouping): reduceBlk/reduceFrom/reduceTo: Int32Array[nred] (reduceBlk indexes
//     the previous layer's block list -- for t=1 that's one of layer 0's several blocks, for t>1 the
//     single block of layer t-1; reduceFrom/reduceTo are row indices in that block / in this layer's I);
//     reduceW: Float32Array[sum nred of PvC*C] (PvC = that source block's C, C = this layer's block C;
//     UNPADDED, i.e. not Cp-rounded, unlike the CPU's redW) with reduceWOff: Int32Array[nred+1] -- row f's
//     dense [PvC][C] matrix is reduceW.subarray(reduceWOff[f], reduceWOff[f+1]); I[reduceTo[f]][:] +=
//     sum_c Pprev[reduceFrom[f]][c] * W[f][c][:]. Message gather (sparse YTerm list, CSR by output row
//     o in [0, nbase) of this layer's block): ytermRowOff: Int32Array[nbase+1] (own per-message-layer
//     array, offsets ytermRowOffOff[L]); ytermLm/ytermR/ytermDeg/ytermCg (ytermDeg = degLm[ytermLm],
//     kept explicit to avoid an indirection): A[o][:] += sum_t ytermCg[t] * Y_lm[t](bond) * R[ytermDeg[t]][:]
//     * Ie[ytermR[t]][:], Ie = the neighbour's incoming message (layer 1: through back-flow, see above;
//     later layers: Ib unmodified), R[l][:] = sum_q g_q(bond) * tab(mu_i,mu_j)[msgPC + (l*nb+q)*C + :].
//   Gate (B1, applied to every layer's bond-sum A straight after density(), before products_forward):
//     gate (bool). If set: gateC/gateS2: Float32Array[L] (a0/sigma, (sigma*kappa)^2), gateN: Float64Array[L]
//     (UNPADDED element count sum_block nbase*C, NOT nbase*Cp -- matters for an exact numeric match).
//     f = gateC[t] / sqrt(1 + mean(A.^2)/gateN[t]/gateS2[t]) (mean over all of layer t's A, Cp-padding
//     included -- the padding is zero so it does not bias the mean numerator, only gateN as the
//     denominator must stay unpadded); A *= f.
//   Gram + bispectrum (LAST layer only, gram_forward()): gramR/gramRb/gramRp (rp = r rounded up to 8,
//     a harmless artefact kept for parity -- see above), gramNpair = r*(r+1)/2, gramFoff (feature column
//     where the Gram matrices start). Per degree l=0..lmaxFeat: gramNf: Int32Array[lmaxFeat+1] (rows per
//     projection function), gramRows: Int32Array[sum nf*(2l+1)] via gramRowsOff[lmaxFeat+2] (CSR; row
//     index into the LAST layer's block's A, layout [f][mm], mm=0..2l; "step" when reading one mm's
//     column is 2l+1); gramG: Float32Array[sum nf*C*rp] via gramGOff[lmaxFeat+2] (C = LAST block's C;
//     projection weights [f][c][k]); gramBm: Float32Array[sum nf*C*bisCp] via gramBmOff[lmaxFeat+2]
//     (bisCp = the bispectrum block's Cp, projection weights for the low-rank bispectrum input).
//     Per degree l, per mm in [0,2l+1): P[mm][k] = sum_f sum_c A[gramRows[f*(2l+1)+mm]][c] * gramG[f][c][k]
//     (k in [0,rp)), likewise into Pb[l*l+mm][:] using gramBm (k in [0,bisCp)). Gram output: for i in
//     [0,r), j in [i,r): x[gramFoff + l*gramNpair + pairIndex(i,j)] = sum_mm P[mm][i]*P[mm][j] (i<=j,
//     row-major upper triangle, pairIndex increasing j fastest). Bispectrum: run products_forward on Pb
//     with the gramBis* block (same Term/frows contract as above, prefixed gramBis), using Pb as both the
//     base rows (0..n_lm_feat-1, already filled) and the product rows; then copy gramBis's frows into x
//     at gramBis block's own foff, exactly like any other block's copy_features.
//   Scalars also useful to a caller assembling the final x row: F (total feature count, matches
//     vv_nfeat_f32/f64 and gpu.js's Readout.ro.F), squash (bool; both shipped models have it false --
//     if true, fmean/fstd: Float32Array[F] whiten+soft-clip x the same way cpu_engine.cpp's LAST stage
//     does, after the Gram/bispectrum pass, before readout; not packed here when squash is false).
//
// Scope note: this is the FORWARD feature path only (engine.features(inp) / mode==1). ZBL energy
// (zbl_z/zbl_rcov/zbl_apair/zbl_factor), the `core` ZBL-switch and squash's backward branch are the
// readout/energy path and are out of scope -- only rcut, vc (volume-cutoff) and gate are needed here,
// since they change the geometry/features themselves, not just the energy on top of them.
'use strict';
(function (root) {
  const LMAX_SH = 6;
  const NMONO = ((LMAX_SH + 1) * (LMAX_SH + 2) * (LMAX_SH + 3)) / 6; // 84

  // Monomials of (x, y, z) up to degree L: a DAG m[i] = m[parent[i]] * u[axis[i]] (axis 0/1/2), one
  // power fewer of the first variable with a nonzero exponent -- ports cpu_engine.cpp's Monomials.
  function buildMonomials(L) {
    const a = [], b = [], c = [], parent = [], axis = [];
    const index = [];
    for (let i = 0; i <= L; i++) { index.push([]); for (let j = 0; j <= L; j++) index[i].push(new Array(L + 1).fill(-1)); }
    let n = 0;
    for (let d = 0; d <= L; d++)
      for (let i = d; i >= 0; i--)
        for (let j = d - i; j >= 0; j--) {
          const k = d - i - j;
          a.push(i); b.push(j); c.push(k);
          index[i][j][k] = n;
          if (d === 0) { parent.push(-1); axis.push(-1); }
          else if (i > 0) { parent.push(index[i - 1][j][k]); axis.push(0); }
          else if (j > 0) { parent.push(index[i][j - 1][k]); axis.push(1); }
          else { parent.push(index[i][j][k - 1]); axis.push(2); }
          n++;
        }
    return {n, a, b, c, parent, axis, index};
  }

  // Polynomials over Mfull's monomials (degree <= LMAX_SH), dense coefficient arrays: ports Poly.
  const Mfull = buildMonomials(LMAX_SH);
  const polyZero = () => new Float64Array(NMONO);
  const polyConst = (v) => { const p = polyZero(); p[0] = v; return p; };
  const polyScale = (s, x) => { const r = polyZero(); for (let i = 0; i < NMONO; i++) r[i] = s * x[i]; return r; };
  const polyAdd = (x, y) => { const r = polyZero(); for (let i = 0; i < NMONO; i++) r[i] = x[i] + y[i]; return r; };
  const polySub = (x, y) => { const r = polyZero(); for (let i = 0; i < NMONO; i++) r[i] = x[i] - y[i]; return r; };
  function polyMul(x, y) {
    const r = polyZero();
    for (let i = 0; i < Mfull.n; i++) {
      if (x[i] === 0) continue;
      for (let j = 0; j < Mfull.n; j++) {
        if (y[j] === 0) continue;
        const A = Mfull.a[i] + Mfull.a[j], B = Mfull.b[i] + Mfull.b[j], C = Mfull.c[i] + Mfull.c[j];
        if (A + B + C > LMAX_SH) throw new Error('harmonics: degree beyond the table');
        r[Mfull.index[A][B][C]] += x[i] * y[j];
      }
    }
    return r;
  }

  // The real solid harmonics of (X, Yc, Z) up to degree L, as polynomials: ports harmonics<Poly>.
  function harmonicsPoly(L, X, Yc, Z) {
    const re = [polyConst(1)], im = [polyZero()];
    for (let k = 1; k <= L; k++) {
      re.push(polySub(polyMul(X, re[k - 1]), polyMul(Yc, im[k - 1])));
      im.push(polyAdd(polyMul(Yc, re[k - 1]), polyMul(X, im[k - 1])));
    }
    const d = [];
    for (let l = 0; l <= L; l++) d.push(new Array(L + 1));
    let odd = 1.0;
    for (let k = 0; k <= L; k++) {
      if (k > 0) odd *= 2.0 * k - 1.0;
      d[k][k] = polyConst(odd);
      if (k < L) d[k + 1][k] = polyScale(2.0 * k + 1.0, polyMul(Z, d[k][k]));
      for (let l = k + 2; l <= L; l++)
        d[l][k] = polyScale(1.0 / (l - k), polySub(polyScale(2.0 * l - 1.0, polyMul(Z, d[l - 1][k])), polyScale(l + k - 1.0, d[l - 2][k])));
    }
    const out = [];
    let lm = 0;
    for (let l = 0; l <= L; l++)
      for (let m = -l; m <= l; m++, lm++) {
        const k = m < 0 ? -m : m;
        let f = (2.0 * l + 1.0) * (m === 0 ? 1.0 : 2.0);
        for (let j = l - k + 1; j <= l + k; j++) f /= j;
        out.push(polyScale(Math.sqrt(f), polyMul(d[l][k], m < 0 ? im[k] : re[k])));
      }
    return out;
  }

  // Derives the monomial DAG and the CSR solid-harmonic recipe for degree <= lmax: ports build_harmonics()
  // (the forward sh_off/sh_idx/sh_c only -- dsh_* is the derivative, backward-only, not packed here).
  function buildHarmonics(lmax) {
    const X = polyZero(), Yp = polyZero(), Z = polyZero();
    X[Mfull.index[1][0][0]] = 1; Yp[Mfull.index[0][1][0]] = 1; Z[Mfull.index[0][0][1]] = 1;
    const out = harmonicsPoly(lmax, X, Yp, Z);
    const M = buildMonomials(lmax);
    const nLm = (lmax + 1) * (lmax + 1);
    const shOff = [0], shIdx = [], shCoef = [];
    for (let lm = 0; lm < nLm; lm++) {
      const poly = out[lm];
      let big = 0;
      for (let i = 0; i < Mfull.n; i++) big = Math.max(big, Math.abs(poly[i]));
      for (let i = 0; i < Mfull.n; i++) {
        const cf = poly[i];
        if (Math.abs(cf) <= 1e-14 * big) continue;
        if (Mfull.a[i] + Mfull.b[i] + Mfull.c[i] > lmax) throw new Error('harmonics: degree beyond lmax');
        shIdx.push(M.index[Mfull.a[i]][Mfull.b[i]][Mfull.c[i]]);
        shCoef.push(cf);
      }
      shOff.push(shIdx.length);
    }
    return {
      nMono: M.n, monoParent: Int32Array.from(M.parent), monoAxis: Int32Array.from(M.axis),
      shOff: Int32Array.from(shOff), shIdx: Int32Array.from(shIdx), shCoef: Float32Array.from(shCoef),
    };
  }

  const MAGIC = 0x67686370, VERSION = 5;

  // a model .bin's int64/float64 streams, as in gpu.js's parseReadout and ilmlip_engine_api.js's parseModel
  function readStreams(buf) {
    const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(u8.subarray(4, 4 + hl)));
    const base = 4 + hl, arrays = {};
    for (const a of head.arrays) {
      const n = a.shape.reduce((x, y) => x * y, 1);
      const size = a.dtype === 'float32' || a.dtype === 'int32' ? 4 : 8;
      const at = u8.byteOffset + base + a.offset;
      const src = at % size === 0 ? u8.buffer : u8.slice(base + a.offset, base + a.offset + n * size).buffer;
      const off = at % size === 0 ? at : 0;
      arrays[a.name] = a.dtype === 'float32' ? new Float32Array(src, off, n)
        : a.dtype === 'float64' ? new Float64Array(src, off, n) : new Int32Array(src, off, 2 * n);
    }
    const i32 = arrays.ints, nI = i32.length / 2, I = new Array(nI);
    for (let k = 0; k < nI; k++) I[k] = (i32[2 * k + 1] | 0) * 4294967296 + (i32[2 * k] >>> 0);
    return {head, I, D: arrays.floats};
  }

  // a reader over the int/float streams, in the exact order Engine<T>::load() consumes them
  function makeReader(I, D) {
    let pi = 0, pd = 0;
    const r = {
      i: () => { if (pi >= I.length) throw new Error('model: integer stream too short'); return I[pi++]; },
      d: () => { if (pd >= D.length) throw new Error('model: float stream too short'); return D[pd++]; },
      tag: (t) => { const v = r.i(); if (v !== t) throw new Error(`model: integer stream out of step at tag ${t} (got ${v})`); },
      pos: () => ({pi, pd}),
    };
    Object.defineProperty(r, 'pi', {get: () => pi});
    Object.defineProperty(r, 'pd', {get: () => pd});
    return r;
  }

  const roundUp = (n, m) => Math.ceil(n / m) * m;
  const PAD = 8; // the CPU's AVX lane width: Cp/rp padding kept only so offsets below match cpu_engine.cpp

  // one Block (layer 0's per-channel-group blocks; a message layer's single block; the bispectrum
  // block): product CG terms as a row-CSR over [nbase, nrows), plus the feature-copy row list
  function readBlock(rd) {
    const C = rd.i(), lo = rd.i(), nbase = rd.i(), nrows = rd.i(), nl = rd.i();
    const nterms = rd.i(), nfrows = rd.i();
    const Cp = roundUp(C, PAD);
    const terms = [];
    for (let k = 0; k < nterms; k++) terms.push({a: rd.i(), b: rd.i(), o: rd.i(), cg: rd.d()});
    terms.sort((x, y) => x.o - y.o); // stable: V8's Array#sort is stable
    const termRowOff = new Int32Array(nrows - nbase + 1);
    for (const t of terms) termRowOff[t.o - nbase + 1]++;
    for (let k = 0; k < nrows - nbase; k++) termRowOff[k + 1] += termRowOff[k];
    const termA = new Int32Array(nterms), termB = new Int32Array(nterms), termCg = new Float32Array(nterms);
    terms.forEach((t, k) => { termA[k] = t.a; termB[k] = t.b; termCg[k] = t.cg; });
    const frows = new Int32Array(nfrows);
    for (let k = 0; k < nfrows; k++) frows[k] = rd.i();
    return {C, Cp, lo, nbase, nrows, nl, termRowOff, termA, termB, termCg, frows, foff: 0};
  }

  // a message layer's reduction rows and sparse YTerm gather list: ports read_messages()
  function readMessages(rd, prevBlocks, K) {
    const nI = rd.i();
    const nred = rd.i(), nyt = rd.i();
    const reduceBlk = new Int32Array(nred), reduceFrom = new Int32Array(nred), reduceTo = new Int32Array(nred);
    const reduceWOff = new Int32Array(nred + 1);
    const wchunks = [];
    for (let f = 0; f < nred; f++) {
      const b = rd.i(); reduceBlk[f] = b;
      reduceFrom[f] = rd.i();
      reduceTo[f] = rd.i();
      const pvC = prevBlocks[b].C, n = pvC * K.C;
      reduceWOff[f + 1] = reduceWOff[f] + n;
      const w = new Float32Array(n);
      for (let k = 0; k < n; k++) w[k] = rd.d();
      wchunks.push(w);
    }
    const reduceW = new Float32Array(reduceWOff[nred]);
    wchunks.forEach((w, f) => reduceW.set(w, reduceWOff[f]));
    const yraw = [];
    for (let k = 0; k < nyt; k++) yraw.push({lm: rd.i(), r: rd.i(), o: rd.i(), cg: rd.d()});
    yraw.sort((x, y) => x.o - y.o);
    const ytermRowOff = new Int32Array(K.nbase + 1);
    for (const y of yraw) ytermRowOff[y.o + 1]++;
    for (let k = 0; k < K.nbase; k++) ytermRowOff[k + 1] += ytermRowOff[k];
    const ytermLm = new Int32Array(nyt), ytermR = new Int32Array(nyt), ytermCg = new Float32Array(nyt);
    yraw.forEach((y, k) => { ytermLm[k] = y.lm; ytermR[k] = y.r; ytermCg[k] = y.cg; });
    return {nI, reduceBlk, reduceFrom, reduceTo, reduceWOff, reduceW, ytermRowOff, ytermLm, ytermR, ytermCg};
  }

  // concatenates per-block variable-length Int32Arrays with a running offset array
  function concatCSR(arrs) {
    const off = new Int32Array(arrs.length + 1);
    for (let k = 0; k < arrs.length; k++) off[k + 1] = off[k] + arrs[k].length;
    const flat = new Int32Array(off[arrs.length]);
    arrs.forEach((a, k) => flat.set(a, off[k]));
    return {flat, off};
  }
  function concatCSRf(arrs) {
    const off = new Int32Array(arrs.length + 1);
    for (let k = 0; k < arrs.length; k++) off[k + 1] = off[k] + arrs[k].length;
    const flat = new Float32Array(off[arrs.length]);
    arrs.forEach((a, k) => flat.set(a, off[k]));
    return {flat, off};
  }

  // parses a model .bin into the flat typed-array buffers the forward feature pipeline needs,
  // mirroring Engine<T>::load() in csrc/cpu_engine.cpp field for field (see the header comment
  // above for what every returned array means).
  function parseFeatureModel(bytes) {
    const {head, I, D} = readStreams(bytes);
    const rd = makeReader(I, D);
    rd.tag(MAGIC);
    if (rd.i() !== VERSION) throw new Error('model: stream version mismatch');
    const S = rd.i(), L = rd.i(), lmax = rd.i(), lmaxFeat = rd.i(), nb = rd.i(), chebP = rd.i();
    const zbl = rd.i() !== 0;
    const nHidden = rd.i();
    const nLm = (lmax + 1) * (lmax + 1), nLmFeat = (lmaxFeat + 1) * (lmaxFeat + 1);
    const degLm = new Int32Array(nLm);
    { let lm = 0; for (let l = 0; l <= lmax; l++) for (let m = -l; m <= l; m++, lm++) degLm[lm] = l; }
    const rcut = rd.d(), zblFactor = rd.d(), scale = rd.d();
    const harm = buildHarmonics(lmax);

    const layers = [];
    for (let t = 0; t < L; t++) {
      rd.tag(1000 + t);
      const nblk = rd.i();
      const blocks = [];
      for (let b = 0; b < nblk; b++) blocks.push(readBlock(rd));
      let msg = null;
      if (t > 0) msg = readMessages(rd, layers[t - 1].blocks, blocks[0]);
      layers.push({blocks, msg});
    }

    // Gram + bispectrum readout (LAST layer): read_gram()
    rd.tag(1400);
    const gramR = rd.i(), gramRb = rd.i();
    const gramRp = roundUp(gramR, PAD);
    const K_last = layers[L - 1].blocks[0];
    const gramNf = [], gramRowsPer = [], gramGPer = [], gramBmPer = [];
    for (let l = 0; l <= lmaxFeat; l++) {
      const nf = rd.i(), nm = 2 * l + 1;
      gramNf.push(nf);
      const rows = new Int32Array(nf * nm);
      for (let k = 0; k < rows.length; k++) rows[k] = rd.i();
      gramRowsPer.push(rows);
      const G = new Float32Array(nf * K_last.C * gramRp);
      for (let f = 0; f < nf; f++) for (let c = 0; c < K_last.C; c++) for (let k = 0; k < gramR; k++)
        G[(f * K_last.C + c) * gramRp + k] = rd.d();
      gramGPer.push(G);
      const Bm = new Float32Array(nf * K_last.C * roundUp(gramRb, PAD));
      const bisCpTmp = roundUp(gramRb, PAD);
      for (let f = 0; f < nf; f++) for (let c = 0; c < K_last.C; c++) for (let k = 0; k < gramRb; k++)
        Bm[(f * K_last.C + c) * bisCpTmp + k] = rd.d();
      gramBmPer.push(Bm);
    }
    const gramBis = readBlock(rd);
    if (gramBis.C !== gramRb || gramBis.nbase !== nLmFeat || gramBis.nl !== 0)
      throw new Error('model: bad bispectrum block');
    const gramRows = concatCSR(gramRowsPer);
    const gramG = concatCSRf(gramGPer);
    const gramBm = concatCSRf(gramBmPer);
    const gramNpair = (gramR * (gramR + 1)) / 2;

    // Per-structure radial FiLM tables: read_pairs()
    rd.tag(1500);
    const nbf = rd.i();
    const Cm = layers[1].blocks[0].C;
    const chan = [], chanOff = [];
    let tot = 0;
    for (let l = 0; l <= lmax; l++) { const c = rd.i(); chan.push(c); chanOff.push(tot); tot += c; }
    const pWPer = [], pWbPer = [];
    for (let l = 0; l <= lmax; l++) { const a = new Float32Array(nb * chan[l]); for (let k = 0; k < a.length; k++) a[k] = rd.d(); pWPer.push(a); }
    const pchem0 = new Float32Array(S * chan[0]);
    for (let k = 0; k < pchem0.length; k++) pchem0[k] = rd.d();
    for (let l = 0; l <= lmax; l++) { const a = new Float32Array(nb * chan[l]); for (let k = 0; k < a.length; k++) a[k] = rd.d(); pWbPer.push(a); }
    const pfilm = new Float32Array(S * S * 2 * tot);
    for (let k = 0; k < pfilm.length; k++) pfilm[k] = rd.d();
    const pMPer = [];
    for (let l = 0; l < nbf; l++) { const a = new Float32Array(chan[l] * Cm); for (let k = 0; k < a.length; k++) a[k] = rd.d(); pMPer.push(a); }
    const pW = concatCSRf(pWPer), pWb = concatCSRf(pWbPer), pM = concatCSRf(pMPer);

    // the parts of a per-species-pair table `tab`, offsets only (the table itself is per-structure,
    // built on the GPU at runtime like cpu_engine.cpp's build_pair(), not stored here)
    let psz = 0;
    const layer0BlockPC = new Int32Array(layers[0].blocks.length);
    layers[0].blocks.forEach((K, k) => { layer0BlockPC[k] = psz; psz += K.nl * nb * K.Cp; });
    let msgPC = -1;
    for (let t = 1; t < L; t++) {
      const K = layers[t].blocks[0];
      if (msgPC < 0) { msgPC = psz; psz += K.nl * nb * K.Cp; }
    }
    const bC = psz;
    psz += nbf * nb * layers[1].blocks[0].Cp;

    // readout header: feature column offsets (foff) per block, F
    rd.tag(2000);
    const F = rd.i();
    let at = 0;
    for (let t = 0; t < L; t++) for (const K of layers[t].blocks) { K.foff = at; at += K.frows.length * K.C; }
    const gramFoff = at;
    at += (lmaxFeat + 1) * gramNpair;
    gramBis.foff = at;
    at += gramBis.frows.length * gramBis.C;
    if (at !== F) throw new Error(`model: feature count mismatch (${at} vs ${F})`);

    // the readout MLP + ZBL/e0 section: skip (parseReadout in gpu.js already owns this), but the
    // stream must still be advanced in lock-step to reach the gate/squash/volume-cutoff tail
    const mlpDims = [];
    for (let h = 0; h < nHidden; h++) {
      const nin = rd.i(), nout = rd.i();
      for (let k = 0; k < nout * nin; k++) rd.d();
      const nbRows = h === 0 ? S : 1;
      for (let k = 0; k < nbRows * nout; k++) rd.d();
      mlpDims.push([nin, nout]);
    }
    const Hlast = mlpDims[mlpDims.length - 1][1];
    for (let k = 0; k < S * Hlast; k++) rd.d(); // head
    for (let k = 0; k < S; k++) rd.d();         // e0
    for (let k = 0; k < S; k++) rd.d();         // zbl_z
    for (let k = 0; k < S; k++) rd.d();         // zbl_rcov
    rd.tag(2500);
    const gate = rd.i() !== 0, squash = rd.i() !== 0, core = rd.i() !== 0;
    const a0 = rd.d(), kappa = rd.d(), tau = rd.d(), zc = rd.d();
    const gateC = new Float32Array(gate ? L : 0), gateS2 = new Float32Array(gate ? L : 0), gateN = new Float64Array(gate ? L : 0);
    for (let t = 0; gate && t < L; t++) {
      const sigma = rd.d();
      let n = 0;
      for (const K of layers[t].blocks) n += K.nbase * K.C;
      gateC[t] = a0 / sigma;
      gateS2[t] = sigma * kappa * sigma * kappa;
      gateN[t] = n;
    }
    const fmean = new Float32Array(squash ? F : 0), fstd = new Float32Array(squash ? F : 0);
    for (let c = 0; squash && c < F; c++) fmean[c] = rd.d();
    for (let c = 0; squash && c < F; c++) fstd[c] = rd.d();
    let vc = false, vcScale = new Float32Array(0), vcRc2 = new Float32Array(0);
    if (rd.pi < I.length && I[rd.pi] === 3000) {
      vc = true;
      rd.tag(3000);
      vcScale = new Float32Array(S * S);
      for (let k = 0; k < S * S; k++) vcScale[k] = rd.d();
      vcRc2 = new Float32Array(S * S);
      for (let k = 0; k < S * S; k++) vcRc2[k] = rd.d();
    }
    rd.tag(MAGIC);
    if (rd.pi !== I.length || rd.pd !== D.length) throw new Error('model: streams longer than the model');

    // flatten the per-block arrays (layer 0's blocks, then one block per later layer) into the
    // parallel arrays the header comment documents
    const allBlocks = [];
    for (const Ly of layers) for (const K of Ly.blocks) allBlocks.push(K);
    const blockLayer = new Int32Array(allBlocks.length);
    { let bi = 0; layers.forEach((Ly, t) => Ly.blocks.forEach(() => { blockLayer[bi++] = t; })); }
    const blockC = Int32Array.from(allBlocks.map((K) => K.C));
    const blockCp = Int32Array.from(allBlocks.map((K) => K.Cp));
    const blockNbase = Int32Array.from(allBlocks.map((K) => K.nbase));
    const blockNrows = Int32Array.from(allBlocks.map((K) => K.nrows));
    const blockNl = Int32Array.from(allBlocks.map((K) => K.nl));
    const blockLo = Int32Array.from(allBlocks.map((K) => K.lo));
    const blockFoff = Int32Array.from(allBlocks.map((K) => K.foff));
    const termAll = concatCSR(allBlocks.map((K) => K.termA));
    const termBAll = concatCSR(allBlocks.map((K) => K.termB));
    const termCgAll = concatCSRf(allBlocks.map((K) => K.termCg));
    const termRowOffAll = concatCSR(allBlocks.map((K) => K.termRowOff));
    const frowsAll = concatCSR(allBlocks.map((K) => K.frows));

    const msgLayers = layers.slice(1).map((Ly) => Ly.msg);
    const msgNI = Int32Array.from(msgLayers.map((m) => m.nI));
    const reduceBlkAll = concatCSR(msgLayers.map((m) => m.reduceBlk));
    const reduceFromAll = concatCSR(msgLayers.map((m) => m.reduceFrom));
    const reduceToAll = concatCSR(msgLayers.map((m) => m.reduceTo));
    const reduceWOffAll = concatCSR(msgLayers.map((m) => m.reduceWOff));
    const reduceWAll = concatCSRf(msgLayers.map((m) => m.reduceW));
    const ytermRowOffAll = concatCSR(msgLayers.map((m) => m.ytermRowOff));
    const ytermLmAll = concatCSR(msgLayers.map((m) => m.ytermLm));
    const ytermRAll = concatCSR(msgLayers.map((m) => m.ytermR));
    const ytermCgAll = concatCSRf(msgLayers.map((m) => m.ytermCg));
    const ytermDegAll = Int32Array.from(Array.from(ytermLmAll.flat, (lm) => degLm[lm]));

    return {
      name: head.name, species: head.species,
      S, L, lmax, lmaxFeat, nb, chebP, zbl, rcut, zblFactor, scale, nLm, nLmFeat, degLm,
      nMono: harm.nMono, monoParent: harm.monoParent, monoAxis: harm.monoAxis,
      shOff: harm.shOff, shIdx: harm.shIdx, shCoef: harm.shCoef,
      vc, vcScale, vcRc2,
      chan: Int32Array.from(chan), chanOff: Int32Array.from(chanOff), tot,
      pW: pW.flat, pWOff: pW.off, pWb: pWb.flat, pWbOff: pWb.off, pchem0, pfilm,
      nbf, Cm, pM: pM.flat, pMOff: pM.off, bC, psz, layer0BlockPC, msgPC,
      nBlocks: allBlocks.length, blockLayer, blockC, blockCp, blockNbase, blockNrows, blockNl, blockLo, blockFoff,
      termA: termAll.flat, termB: termBAll.flat, termCg: termCgAll.flat,
      blockTermOff: termAll.off, termRowOff: termRowOffAll.flat, blockTermRowOffOff: termRowOffAll.off,
      frows: frowsAll.flat, blockFrowsOff: frowsAll.off,
      msgNI, reduceBlk: reduceBlkAll.flat, reduceFrom: reduceFromAll.flat, reduceTo: reduceToAll.flat,
      msgReduceOff: reduceBlkAll.off, reduceW: reduceWAll.flat, reduceWOff: reduceWOffAll.flat,
      msgReduceWOffOff: reduceWOffAll.off,
      ytermLm: ytermLmAll.flat, ytermR: ytermRAll.flat, ytermDeg: ytermDegAll, ytermCg: ytermCgAll.flat,
      msgYtermOff: ytermLmAll.off, ytermRowOff: ytermRowOffAll.flat, msgYtermRowOffOff: ytermRowOffAll.off,
      gramR, gramRb, gramRp, gramNpair, gramFoff,
      gramNf: Int32Array.from(gramNf), gramRows: gramRows.flat, gramRowsOff: gramRows.off,
      gramG: gramG.flat, gramGOff: gramG.off, gramBm: gramBm.flat, gramBmOff: gramBm.off,
      gramBis,
      F, squash, fmean, fstd,
      gate, gateC, gateS2, gateN, gateK2: a0 * a0 * kappa * kappa, a0, kappa, tau, zc, core,
    };
  }

  root.IlmlipGpu = root.IlmlipGpu || {};
  root.IlmlipGpu.parseFeatureModel = parseFeatureModel;
  root.IlmlipGpu.buildHarmonics = buildHarmonics; // exposed for tests/debugging only
})(typeof self !== 'undefined' ? self : globalThis);
