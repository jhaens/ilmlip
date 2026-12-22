// WebGPU compute kernels for the forward feature pipeline's layer-0 half: per-bond geometry, the
// per-structure radial FiLM table (build_pair, incl. the always-on back-flow projection), and
// layer-0 density (layer0_G + layer0_block). Ports csrc/cpu_engine.cpp's geometry_lanes/bond_block
// (~1142-1242), build_pair (~923-960) and layer0_G/layer0_block (~1296-1351). Consumes the flat
// arrays IlmlipGpu.parseFeatureModel() produces (docs/assets/playground/gpu_features.js) -- read
// that file's header comment for what every field means; this file does not repeat it.
//
// Does NOT touch worker.js/gpu.js (another agent wires the full pipeline together) and does not
// implement message passing, products, gate, Gram/bispectrum or readout (owned by a different
// agent, layer 1 onward). This file only produces the two buffers that are this module's contract
// with that other work:
//
//   1. Per-bond geometry (`computeBondGeometry`): one row per CSR candidate, AoS (easiest for a
//      GPU thread-per-bond to write, unlike the CPU's column-major SIMD-lane blocks), row stride
//      `geoStride = 4 + nb + nLm` f32 values:
//        [0]      r     -- the TRUE (unscaled) bond length, never the volume-cutoff-rescaled one
//        [1..3]   ux,uy,uz  -- unit bond vector (scale-invariant: a positive rescale changes only
//                   length, never direction, so this is identical with or without volume cutoff)
//        [4..4+nb)        g_1..g_nb  -- Chebyshev radial channels (envelope included), evaluated at
//                   the volume-cutoff-RESCALED r when vc is active (CPU: bond_vectors() prescales
//                   the bond vector by vcScale before geometry_lanes(), then divides the stored r
//                   back down by the same factor afterwards -- direction is unaffected by a positive
//                   scalar rescale, so this is equivalent to computing g at r*vcScale directly, which
//                   is what this kernel does, without ever materialising a rescaled vector)
//        [4+nb..4+nb+nLm)  Y_0..Y_{nLm-1} -- real solid harmonics of the (unscaled-direction) bond
//      Candidates that fail the filter (r^2 >= rcut^2, or, if vc, r^2 >= vcRc2[mu_i*S+mu_j] -- note
//      this is an ADDITIONAL, tighter, species-pair-specific cutoff on top of rcut, not a replacement
//      for it, and both checks use the TRUE unscaled r) get `keep[c] = 0` and an untouched (caller
//      must zero-init, or ignore) geometry row; consumers must check `keep` before reading a row.
//      Buffers: `geoOut: array<f32>` size nCand*geoStride, `keepOut: array<u32>` size nCand.
//
//   2. Per-structure radial table (`buildPairTables`): `tab: array<f32>` size S*S*psz (row-major
//      over ordered species pairs (a,b), a*S+b), each pair's own psz-sized block holding, at the
//      SAME offsets gpu_features.js documents (layer0BlockPC[k] for layer 0's k-th block, msgPC for
//      the one message-layer block, bC for back-flow): R[l][:] = sum_q g_q(bond) * tab[pairBase +
//      pC + (l*nb+q)*Cp + :] (layer 0 / message radial weights) and the back-flow's own Q[l][:] =
//      sum_q g_q(bond) * tab[pairBase + bC + (l*nb+q)*Cp1 + :] (Cp1 = layers[1].blocks[0].Cp, same
//      Cp as the message block). This is the FORWARD-ONLY half of the CPU's `tab` (gpu_features.js's
//      psz already excludes the CPU's backward-only "pQ"/"bQ" transposed halves -- see its header
//      comment -- so this kernel never computes or stores them). Built once per structure (species
//      composition changes rarely relative to MD steps), S*S threads, one per ordered pair,
//      independent of which pairs are actually realised by a bond in this particular structure
//      (computing every pair unconditionally is simpler and cheap: S<=36 in both shipped models).
//
//   3. Layer-0 density (`computeLayer0Density`): one thread per atom i, atom-parallel (no cross-atom
//      dependency), producing `A: array<f32>` size n*aTotal (aTotal = sum over layer-0 blocks k of
//      nlm_k*C_k, nlm_k = nl_k^2 -- NOTE this is UNPADDED: unlike the CPU's Cp-padded A (laid out
//      with Cp columns per row, padding zero), this kernel packs C_k (not Cp_k) columns per row,
//      concatenated block by block in block order, since nothing downstream on the GPU needs SIMD
//      lane padding. Per block k, row lm in [0,nlm_k): A[aOff[k] + lm*C_k + c] = sum over species s
//      of sum_q G_s[lm][q] * tab[pairBase(mu_i,s) + layer0BlockPC[k] + (deg[lm]*nb+q)*Cp_k + c],
//      G_s[lm][q] = sum over i's bonds to species s (that passed the geometry filter) of
//      Y_lm(bond)*g_q(bond). `aOff` (own cumulative offsets, NOT the CPU's Cp-padded `blockFoff`-like
//      `aoff`) is returned alongside `aTotal` by `create()` for a caller to slice per block.
//
// Also covers the rest of the forward feature pipeline (layer 1 onward): gate, products (generic,
// reused for layer 0's blocks and for the bispectrum's own block), the single message-passing layer
// (density + back-flow, L=2 in both shipped models so this is layer t=1, also the LAST layer), and
// the final Gram + bispectrum feature assembly into `x`. Ports csrc/cpu_engine.cpp's gate_apply
// (~1444-1450), products_forward (~964-980), the message-layer body of density() (~1497-1540, incl.
// back-flow) and gram_forward (~1985-2008).
//
// Scope/assumption, stated once here instead of at every call site: L=2 (one message layer, which
// is also the last layer) for both shipped models (OAM-XS-omat.bin, OAM-S-omat.bin). `msgLayerIndex`
// below is therefore hardcoded to 0 (gpu_features.js's msgNI/msgReduceOff/msgYtermRowOffOff/
// msgYtermOff all have exactly one message-layer slice in this case). A model with L>2 would need a
// loop over message layers re-running most of this file per layer -- not implemented, out of scope.
//
// Extra buffer-layout conventions used only by the layer-1-onward kernels (the geometry/tab/A0
// layout above is shared with everything below):
//   1. gateApply: one scalar gate factor per atom, `fgate: array<f32>` size n, alongside scaling
//      the given buffer (A0 or A1) in place by that factor. gate_c[t]/gate_n[t]/gate_s2[t] are
//      baked as WGSL consts per pipeline (one pipeline per layer, built on first use and cached).
//   2. computeLayer0Products: runs products_forward for EVERY layer-0 block in one dispatch (one
//      thread per atom, blocks processed in a host-unrolled loop inside the kernel -- same
//      binding-count reason as layer0WGSL's own multi-block loop above: binding one storage buffer
//      per block would blow past the default maxStorageBuffersPerShaderStage limit (8)). Output
//      `P0: array<f32>` size n*p0Total, UNPADDED, each block k's own nrows_k*C_k-sized slice at a
//      cumulative offset `poOff[k]` (analogous to `aOff`/`aTotal` for A0, but over PRODUCT rows
//      [0,nrows_k) rather than density rows [0,nbase_k) -- the first nbase_k rows of each slice are
//      a copy of that block's A0 density rows, verbatim, before the product rows are written on top
//      in place). This same per-block term-list codegen (`productRows()` below) is reused a second
//      time, inline, inside computeGramBispectrum for gram.bis's block, operating on a
//      thread-private array instead of a global buffer.
//   3. computeMessageLayer: one thread per atom (same atom-parallel, per-bond CSR traversal style
//      as computeLayer0Density). Reduce-add and the sparse YTerm message gather are both fully
//      host-unrolled into straight-line WGSL, the same tradeoff buildPairWGSL/layer0WGSL already
//      make for their own small per-model sparse tables. Back-flow is unconditional here (layer 1
//      always has bf=true in every model) so every bond always builds the back-flow-corrected Ie
//      and only Ie is ever used by the message gather. Needs atom j's own stored layer-0 gate factor
//      fgate0[j] (from gateApply on A0) -- if the model has no gate, fgate0 is a constant-1 buffer so
//      the same shader text works either way. Output `A1: array<f32>` size n*(nbase1*C1), UNPADDED.
//      To stay within maxStorageBuffersPerShaderStage=8, worker.js requests a higher limit at device
//      creation; if the adapter cannot grant it this kernel's pipeline creation throws and the
//      caller falls back to the CPU feature path (see worker.js's gpuFeaturesSetup).
//   4. computeGramBispectrum: one thread per atom, pure post-processing of A1 against the model's
//      learned Gram/bispectrum projection matrices. Per degree l=0..lmaxFeat (host-unrolled, tiny: 0
//      or 1 in both shipped models), builds thread-private P[mm][k] and Pb[l*l+mm][k] by the
//      gram_project sum documented in gpu_features.js's header, then the upper-triangular Gram-pair
//      products straight into `x` at gramFoff. Pb's base rows feed gram.bis's own products_forward
//      (this file's `productRows()`, reused inline on the thread-private `Pb` array), whose frows
//      are then copied into `x` at gram.bis.foff. Layer 0's frows are copied from the P0 buffer
//      (item 2); the LAST layer's (=layer 1's) own frows are copied DIRECTLY from A1, per
//      cpu_engine.cpp's gram_forward calling copy_features(K,A,x) as its first line for the last
//      layer -- no extra products_forward needed for those rows.
//   Final `x: array<f32>` size n*F, assembled by column-offset blocks exactly as gpu_features.js's
//   blockFoff/gramFoff/gramBis.foff lay them out; F must equal model.F (== self.engine.nfeat).
//
// House style: one dedicated WGSL module per loaded model (every S/nb/nLm/block-shape/CSR-offset
// value below is a model constant, so the shader text is generated per model like gpu_nl.js bakes
// its workgroup size, not read from a uniform at dispatch time).
'use strict';
(function (root) {
  const WG = 64;

  // the CSR offsets a bond thread needs to recover its own atom index i (off[i] <= c < off[i+1]):
  // built host-side once per neighbour-list rebuild, same tradeoff gpu_nl.js's rebuild() makes.
  function bondOwners(off, nCand) {
    const owner = new Int32Array(nCand);
    for (let i = 0; i + 1 < off.length; i++) for (let c = off[i]; c < off[i + 1]; c++) owner[c] = i;
    return owner;
  }

  // WGSL for the envelope + nb-channel Chebyshev radial expansion at parameter `u` (already r/rcut,
  // clamped to [0,1]), writing g[0..nb) into `g`: ports geometry_lanes()'s envelope/g_q loop.
  function wgslEnvelope(nb, chebP) {
    let qvInit = `${(0.5 * chebP * (chebP + 1)).toFixed(10)}`;
    let lines = `  var qv = ${qvInit};\n`;
    for (let c = chebP - 2; c >= 0; c--) {
      lines += `  qv = qv * u + ${(0.5 * (c + 1) * (c + 2)).toFixed(10)};\n`;
    }
    lines += `  let wv = 1.0 - u; let f = wv * wv * wv * qv;\n`;
    lines += `  var t0 = 1.0; var t1 = xi;\n`;
    for (let q = 0; q < nb; q++) {
      lines += `  g[${q}] = t1 * f; { let t2 = 2.0 * xi * t1 - t0; t0 = t1; t1 = t2; }\n`;
    }
    return lines;
  }

  // WGSL for the monomial DAG (m[0]=1, m[i]=m[parent[i]]*u[axis[i]]) and the CSR solid-harmonic
  // contraction Y[lm] = sum shCoef[t]*m[shIdx[t]]: baked fully unrolled (both are small, fixed by
  // lmax<=2 in both shipped models: nMono<=10, nLm<=9) -- no buffers needed for these at dispatch
  // time, unlike the per-structure tables below.
  function wgslHarmonics(harm, nLm) {
    const {monoParent, monoAxis, shOff, shIdx, shCoef} = harm;
    let lines = `  var m: array<f32, ${monoParent.length}>;\n  m[0] = 1.0;\n`;
    for (let i = 1; i < monoParent.length; i++) {
      const comp = monoAxis[i] === 0 ? 'ux' : monoAxis[i] === 1 ? 'uy' : 'uz';
      lines += `  m[${i}] = m[${monoParent[i]}] * ${comp};\n`;
    }
    for (let lm = 0; lm < nLm; lm++) {
      let terms = [];
      for (let t = shOff[lm]; t < shOff[lm + 1]; t++) terms.push(`${shCoef[t].toPrecision(9)} * m[${shIdx[t]}]`);
      lines += `  Y[${lm}] = ${terms.length ? terms.join(' + ') : '0.0'};\n`;
    }
    return lines;
  }

  function bondGeometryWGSL(model) {
    const {S, nb, chebP, nLm, rcut, vc} = model;
    const geoStride = 4 + nb + nLm;
    return `
struct Params { n: u32, nCand: u32, S: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read> mu: array<i32>;
@group(0) @binding(3) var<storage, read> cj: array<i32>;
@group(0) @binding(4) var<storage, read> csh: array<f32>;
@group(0) @binding(5) var<storage, read> owner: array<i32>;
@group(0) @binding(6) var<storage, read> vcScale: array<f32>;
@group(0) @binding(7) var<storage, read> vcRc2: array<f32>;
@group(0) @binding(8) var<storage, read_write> geoOut: array<f32>;
@group(0) @binding(9) var<storage, read_write> keepOut: array<u32>;

const RCUT: f32 = ${rcut.toFixed(10)};
const RC2: f32 = ${(rcut * rcut).toFixed(10)};
const GEO_STRIDE: u32 = ${geoStride}u;
const NB: u32 = ${nb}u;
const VC: u32 = ${vc ? 1 : 0}u;

@compute @workgroup_size(${WG})
fn bondGeometry(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.nCand) { return; }
  let i = u32(owner[c]);
  let j = u32(cj[c]);
  let pi = vec3<f32>(pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u]);
  let pj = vec3<f32>(pos[3u * j], pos[3u * j + 1u], pos[3u * j + 2u]);
  let sh = vec3<f32>(csh[3u * c], csh[3u * c + 1u], csh[3u * c + 2u]);
  let v = pj - pi + sh;
  let r2 = dot(v, v);
  var keep = r2 < RC2;
  var scale = 1.0;
  if (VC != 0u) {
    let pairIdx = u32(mu[i]) * p.S + u32(mu[j]);
    scale = vcScale[pairIdx];
    if (keep) { keep = r2 < vcRc2[pairIdx]; }
  }
  keepOut[c] = select(0u, 1u, keep);
  if (!keep) { return; }
  let r = max(sqrt(r2), 1e-8);
  let ux = v.x / r; let uy = v.y / r; let uz = v.z / r;
  let rEnv = r * scale;
  let uu = min(rEnv / RCUT, 1.0);
  let xi = 2.0 * uu - 1.0;
  let u = uu;
  var g: array<f32, ${nb}>;
${wgslEnvelope(nb, chebP)}
  var Y: array<f32, ${nLm}>;
${wgslHarmonics(model, nLm)}
  let row = c * GEO_STRIDE;
  geoOut[row] = r;
  geoOut[row + 1u] = ux; geoOut[row + 2u] = uy; geoOut[row + 3u] = uz;
  for (var q = 0u; q < NB; q++) { geoOut[row + 4u + q] = g[q]; }
  for (var lm = 0u; lm < ${nLm}u; lm++) { geoOut[row + 4u + NB + lm] = Y[lm]; }
}
`;
  }

  // WGSL for build_pair: one thread per ordered species pair (a, b); Fl[l][q,c] kept as a flat
  // per-thread scratch (tot*nb f32, tot = chanOff[lmax]+chan[lmax], small: <= a few hundred in both
  // shipped models) indexed flOff[l] + q*chan[l] + c, flOff[l] = chanOff[l]*nb (own layout, internal
  // to this kernel only -- `tab`'s layout is the cross-agent contract, not this scratch's).
  function buildPairWGSL(model) {
    const {S, nb, lmax, chan, chanOff, tot, nbf, Cm, psz, layer0BlockPC, msgPC, bC} = model;
    const flOff = []; { let o = 0; for (let l = 0; l <= lmax; l++) { flOff.push(o); o += nb * chan[l]; } }
    const flTotal = flOff[lmax] + nb * chan[lmax];
    const C0 = chan[0];

    let fill = '';
    for (let l = 0; l <= lmax; l++) {
      const ch = chan[l], base = chanOff[l], flb = flOff[l];
      fill += `  // degree ${l}: chan=${ch}\n`;
      fill += `  for (var c = 0u; c < ${ch}u; c++) {\n`;
      fill += `    let gamma = pfilm[pairFilm + ${base}u + c];\n`;
      fill += `    let beta = pfilm[pairFilm + TOT + ${base}u + c];\n`;
      fill += `    let chem = pchem0[b * ${C0}u + c];\n`;
      fill += `    for (var q = 0u; q < ${nb}u; q++) {\n`;
      fill += `      let w = pW[pWOff${l} + q * ${ch}u + c] * (1.0 + gamma) + pWb[pWbOff${l} + q * ${ch}u + c] * beta;\n`;
      fill += `      Fl[${flb}u + q * ${ch}u + c] = w * chem;\n`;
      fill += `    }\n  }\n`;
    }

    // layer-0 blocks and the message block share the same "put" pattern: scatter Fl into tab's pC
    // slot of a block with (nl, C, Cp, lo, pC); spec: tab[pC + (l*nb+q)*Cp + c] = Fl[l][q, lo+c]
    function put(blocks) {
      let s = '';
      for (const K of blocks) {
        s += `  // block nl=${K.nl} C=${K.C} Cp=${K.Cp} lo=${K.lo} pC=${K.pC}\n`;
        for (let l = 0; l < K.nl; l++) {
          const ch = chan[l], flb = flOff[l];
          s += `  for (var q = 0u; q < ${nb}u; q++) { for (var c = 0u; c < ${K.C}u; c++) {\n`;
          s += `    tab[pairBase + ${K.pC}u + (${l}u * ${nb}u + q) * ${K.Cp}u + c] = Fl[${flb}u + q * ${ch}u + ${K.lo}u + c];\n`;
          s += `  } }\n`;
        }
      }
      return s;
    }
    const layer0Blocks = model.blocksForPut.layer0;
    const msgBlock = model.blocksForPut.msg;

    let bf = '';
    const Cp1 = msgBlock ? msgBlock.Cp : Cm;
    for (let l = 0; l < nbf; l++) {
      const ch = chan[l], flb = flOff[l];
      bf += `  // back-flow degree ${l}: chan=${ch} -> Cm=${Cm}\n`;
      bf += `  for (var q = 0u; q < ${nb}u; q++) {\n`;
      bf += `    for (var nn = 0u; nn < ${Cm}u; nn++) {\n`;
      bf += `      var v = 0.0;\n`;
      bf += `      for (var c = 0u; c < ${ch}u; c++) { v += Fl[${flb}u + q * ${ch}u + c] * pM[pMOff${l} + c * ${Cm}u + nn]; }\n`;
      bf += `      tab[pairBase + ${bC}u + (${l}u * ${nb}u + q) * ${Cp1}u + nn] = v;\n`;
      bf += `    }\n  }\n`;
    }

    // chanOff/chan are typed arrays: .map would coerce each string line back to a number through
    // the result Int32Array, so go through a plain Array first.
    const pWOffDecls = Array.from(chanOff).map((_, l) => `const pWOff${l}: u32 = ${model.pWOff[l]}u;`).join('\n');
    const pWbOffDecls = Array.from(chanOff).map((_, l) => `const pWbOff${l}: u32 = ${model.pWbOff[l]}u;`).join('\n');
    const pMOffDecls = Array.from({length: nbf}, (_, l) => `const pMOff${l}: u32 = ${model.pMOff[l]}u;`).join('\n');

    return `
struct Params { S: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pW: array<f32>;
@group(0) @binding(2) var<storage, read> pWb: array<f32>;
@group(0) @binding(3) var<storage, read> pchem0: array<f32>;
@group(0) @binding(4) var<storage, read> pfilm: array<f32>;
@group(0) @binding(5) var<storage, read> pM: array<f32>;
@group(0) @binding(6) var<storage, read_write> tab: array<f32>;

const TOT: u32 = ${tot}u;
const PSZ: u32 = ${psz}u;
${pWOffDecls}
${pWbOffDecls}
${pMOffDecls}

@compute @workgroup_size(${WG})
fn buildPair(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.S * p.S) { return; }
  let a = idx / p.S;
  let b = idx % p.S;
  let pairFilm = (a * p.S + b) * 2u * TOT;
  let pairBase = idx * PSZ;
  var Fl: array<f32, ${flTotal}>;
${fill}
${put(layer0Blocks)}
${msgBlock ? put([msgBlock]) : ''}
${bf}
}
`;
  }

  // WGSL for layer0_G + layer0_block: one thread per atom. G (per-neighbour-species density, summed
  // over ALL S species rather than just the ones actually present as a neighbour -- bonds to an
  // absent species simply never add to its slot, leaving it zero, which is numerically identical to
  // the CPU's compacted w.slist and lets a GPU thread skip building that per-atom compacted list)
  // lives in private (thread-local) memory: S*nLm*nb f32, fine for a correctness-first kernel, the
  // obvious place to shrink if this needs to get fast later (e.g. a species-presence bitmask skip).
  function layer0WGSL(model) {
    const {S, nb, nLm, geoStride, psz, layer0BlockPC, blocksForPut, aOff, aTotal, degLm} = model;
    const layer0Blocks = blocksForPut.layer0;
    const degDecl = `const DEG: array<u32, ${nLm}> = array<u32, ${nLm}>(${Array.from(degLm).join('u, ')}u);`;

    let blockCode = '';
    layer0Blocks.forEach((K, k) => {
      const nlmK = K.nl * K.nl;
      blockCode += `  // block ${k}: nl=${K.nl} C=${K.C} Cp=${K.Cp} pC=${K.pC} aOff=${aOff[k]}\n`;
      blockCode += `  for (var lm = 0u; lm < ${nlmK}u; lm++) {\n`;
      blockCode += `    let deg = DEG[lm];\n`;
      blockCode += `    var acc: array<f32, ${K.C}>;\n`;
      blockCode += `    for (var c = 0u; c < ${K.C}u; c++) { acc[c] = 0.0; }\n`;
      blockCode += `    for (var s = 0u; s < ${S}u; s++) {\n`;
      blockCode += `      let pairBase = (mu_i * ${S}u + s) * PSZ + ${K.pC}u + deg * ${nb}u * ${K.Cp}u;\n`;
      blockCode += `      for (var q = 0u; q < ${nb}u; q++) {\n`;
      blockCode += `        let gq = G[(s * ${nLm}u + lm) * ${nb}u + q];\n`;
      blockCode += `        if (gq != 0.0) {\n`;
      blockCode += `          for (var c = 0u; c < ${K.C}u; c++) { acc[c] += gq * tab[pairBase + q * ${K.Cp}u + c]; }\n`;
      blockCode += `        }\n      }\n    }\n`;
      blockCode += `    for (var c = 0u; c < ${K.C}u; c++) { A[aAtomOff + ${aOff[k]}u + lm * ${K.C}u + c] = acc[c]; }\n`;
      blockCode += `  }\n`;
    });

    return `
struct Params { n: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> mu: array<i32>;
@group(0) @binding(2) var<storage, read> off: array<u32>;
@group(0) @binding(3) var<storage, read> geoIn: array<f32>;
@group(0) @binding(4) var<storage, read> keepIn: array<u32>;
@group(0) @binding(5) var<storage, read> csrCj: array<i32>;
@group(0) @binding(6) var<storage, read> tab: array<f32>;
@group(0) @binding(7) var<storage, read_write> A: array<f32>;

const GEO_STRIDE: u32 = ${geoStride}u;
const PSZ: u32 = ${psz}u;
const A_TOTAL: u32 = ${aTotal}u;
${degDecl}

@compute @workgroup_size(${WG})
fn layer0Density(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  var G: array<f32, ${S * nLm * nb}>;
  for (var k = 0u; k < ${S * nLm * nb}u; k++) { G[k] = 0.0; }
  let o0 = off[i]; let o1 = off[i + 1u];
  for (var c = o0; c < o1; c++) {
    if (keepIn[c] == 0u) { continue; }
    let s = u32(mu[u32(csrCj[c])]);
    let row = c * GEO_STRIDE;
    for (var lm = 0u; lm < ${nLm}u; lm++) {
      let y = geoIn[row + 4u + ${nb}u + lm];
      for (var q = 0u; q < ${nb}u; q++) {
        G[(s * ${nLm}u + lm) * ${nb}u + q] += y * geoIn[row + 4u + q];
      }
    }
  }
  let mu_i = u32(mu[i]);
  let aAtomOff = i * A_TOTAL;
${blockCode}
}
`;
  }

  // layer-0 and message-layer block metadata this file's kernels need (nl, C, Cp, lo, pC), pulled
  // out of the flat parallel arrays parseFeatureModel() returns (blockLayer[k]==0 => layer 0).
  function extractBlocks(model) {
    const layer0 = [], out = [];
    for (let k = 0; k < model.nBlocks; k++) {
      if (model.blockLayer[k] !== 0) continue;
      out.push({nl: model.blockNl[k], C: model.blockC[k], Cp: model.blockCp[k], lo: model.blockLo[k], pC: model.layer0BlockPC[layer0.length]});
      layer0.push(k);
    }
    // the one message-layer block (t=1): same (nl, C, Cp) as layers[1].blocks[0] in cpu_engine.cpp,
    // pC = msgPC. parseFeatureModel() does not expose layers[1].blocks[0] directly by this name, but
    // it is exactly the block immediately after layer 0's own blocks in the flat arrays (blockLayer[k]==1).
    let msg = null;
    for (let k = 0; k < model.nBlocks; k++) {
      if (model.blockLayer[k] === 1) { msg = {nl: model.blockNl[k], C: model.blockC[k], Cp: model.blockCp[k], lo: 0, pC: model.msgPC}; break; }
    }
    return {layer0: out, msg};
  }

  class FeatureKernels {
    static async create(device, model) {
      const fk = new FeatureKernels();
      fk.dev = device;
      fk.model = model;
      device.addEventListener('uncapturederror', (e) => { fk.error = e.error.message; });
      const blocksForPut = extractBlocks(model);
      const geoStride = 4 + model.nb + model.nLm;
      const aOff = []; { let o = 0; for (const K of blocksForPut.layer0) { aOff.push(o); o += K.nl * K.nl * K.C; } }
      const aTotal = aOff.length ? aOff[aOff.length - 1] + (() => { const K = blocksForPut.layer0[blocksForPut.layer0.length - 1]; return K.nl * K.nl * K.C; })() : 0;
      const m = Object.assign({}, model, {blocksForPut, geoStride, aOff, aTotal});

      fk.geoStride = geoStride; fk.aOff = aOff; fk.aTotal = aTotal; fk.blocksForPut = blocksForPut;
      const geoMod = device.createShaderModule({code: bondGeometryWGSL(m)});
      const pairMod = device.createShaderModule({code: buildPairWGSL(m)});
      const l0Mod = device.createShaderModule({code: layer0WGSL(m)});
      fk.pipeGeo = await device.createComputePipelineAsync({layout: 'auto', compute: {module: geoMod, entryPoint: 'bondGeometry'}});
      fk.pipePair = await device.createComputePipelineAsync({layout: 'auto', compute: {module: pairMod, entryPoint: 'buildPair'}});
      fk.pipeL0 = await device.createComputePipelineAsync({layout: 'auto', compute: {module: l0Mod, entryPoint: 'layer0Density'}});
      fk.cap = {};
      return fk;
    }

    buf(name, bytes, usage) {
      const c = this.cap[name];
      if (c && c.size >= bytes) return c;
      if (c) c.destroy();
      return (this.cap[name] = this.dev.createBuffer({size: Math.max(16, Math.ceil(bytes / 4) * 4), usage}));
    }

    // a: {pos Float64[3n], mu Int32[n], off Float64|BigInt64[n+1], cj Int32[nCand], csh Float64[3*nCand]}
    async computeBondGeometry(a) {
      const d = this.dev, m = this.model, n = a.mu.length, nCand = a.cj.length;
      const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const owner = bondOwners(Array.from(a.off, Number), nCand);
      const P = this.buf('geoP', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      d.queue.writeBuffer(P, 0, new Uint32Array([n, nCand, m.S, 0]));
      const pos = this.buf('pos', 12 * n, st); d.queue.writeBuffer(pos, 0, Float32Array.from(a.pos));
      const mu = this.buf('mu', 4 * n, st); d.queue.writeBuffer(mu, 0, Int32Array.from(a.mu));
      const cj = this.buf('cj', 4 * nCand, st); d.queue.writeBuffer(cj, 0, Int32Array.from(a.cj));
      const csh = this.buf('csh', 12 * nCand, st); d.queue.writeBuffer(csh, 0, Float32Array.from(a.csh));
      const own = this.buf('owner', 4 * nCand, st); d.queue.writeBuffer(own, 0, owner);
      const vcScale = this.buf('vcScale', Math.max(4, 4 * m.vcScale.length), st);
      if (m.vc) d.queue.writeBuffer(vcScale, 0, m.vcScale);
      const vcRc2 = this.buf('vcRc2', Math.max(4, 4 * m.vcRc2.length), st);
      if (m.vc) d.queue.writeBuffer(vcRc2, 0, m.vcRc2);
      const geoOut = this.buf('geoOut', Math.max(4, 4 * nCand * this.geoStride), st);
      const keepOut = this.buf('keepOut', Math.max(4, 4 * nCand), st);
      const bg = d.createBindGroup({
        layout: this.pipeGeo.getBindGroupLayout(0),
        entries: [P, pos, mu, cj, csh, own, vcScale, vcRc2, geoOut, keepOut].map((buffer, binding) => ({binding, resource: {buffer}})),
      });
      const enc = d.createCommandEncoder();
      const c = enc.beginComputePass();
      c.setPipeline(this.pipeGeo); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil(nCand / WG));
      c.end();
      d.queue.submit([enc.finish()]);
      if (this.error) throw new Error('WebGPU: ' + this.error);
      return {geoOut, keepOut, nCand, owner, muBuf: mu, cjBuf: cj};
    }

    async buildPairTables() {
      const d = this.dev, m = this.model, S = m.S;
      const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const P = this.buf('pairP', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      d.queue.writeBuffer(P, 0, new Uint32Array([S, 0, 0, 0]));
      const pW = this.buf('pW', 4 * m.pW.length, st); d.queue.writeBuffer(pW, 0, m.pW);
      const pWb = this.buf('pWb', 4 * m.pWb.length, st); d.queue.writeBuffer(pWb, 0, m.pWb);
      const pchem0 = this.buf('pchem0', 4 * m.pchem0.length, st); d.queue.writeBuffer(pchem0, 0, m.pchem0);
      const pfilm = this.buf('pfilm', 4 * m.pfilm.length, st); d.queue.writeBuffer(pfilm, 0, m.pfilm);
      const pM = this.buf('pM', Math.max(4, 4 * m.pM.length), st);
      if (m.pM.length) d.queue.writeBuffer(pM, 0, m.pM);
      const tab = this.buf('tab', 4 * S * S * m.psz, st);
      const bg = d.createBindGroup({
        layout: this.pipePair.getBindGroupLayout(0),
        entries: [P, pW, pWb, pchem0, pfilm, pM, tab].map((buffer, binding) => ({binding, resource: {buffer}})),
      });
      const enc = d.createCommandEncoder();
      const c = enc.beginComputePass();
      c.setPipeline(this.pipePair); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil((S * S) / WG));
      c.end();
      d.queue.submit([enc.finish()]);
      if (this.error) throw new Error('WebGPU: ' + this.error);
      return {tab};
    }

    // off: Float64|BigInt64[n+1] (candidate offsets, same CSR as computeBondGeometry's `a`); geo:
    // the {geoOut, keepOut} from computeBondGeometry; tab: from buildPairTables(); cjBuf/muBuf: the
    // same cj/mu GPU buffers already written by computeBondGeometry (reused, not re-uploaded).
    async computeLayer0Density(n, offArr, geo, tab, cjBuf, muBuf) {
      const d = this.dev, m = this.model;
      const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const P = this.buf('l0P', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      d.queue.writeBuffer(P, 0, new Uint32Array([n, 0, 0, 0]));
      const off = this.buf('off', 4 * offArr.length, st);
      d.queue.writeBuffer(off, 0, Uint32Array.from(offArr, Number));
      const A = this.buf('A', Math.max(4, 4 * n * this.aTotal), st);
      const bg = d.createBindGroup({
        layout: this.pipeL0.getBindGroupLayout(0),
        entries: [P, muBuf, off, geo.geoOut, geo.keepOut, cjBuf, tab.tab, A].map((buffer, binding) => ({binding, resource: {buffer}})),
      });
      const enc = d.createCommandEncoder();
      const c = enc.beginComputePass();
      c.setPipeline(this.pipeL0); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil(n / WG));
      c.end();
      d.queue.submit([enc.finish()]);
      if (this.error) throw new Error('WebGPU: ' + this.error);
      return {A, aTotal: this.aTotal, aOff: this.aOff};
    }

    async readBuffer(buf, bytes) {
      const d = this.dev;
      const rd = this.buf('readback', bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(buf, 0, rd, 0, bytes);
      d.queue.submit([enc.finish()]);
      await rd.mapAsync(GPUMapMode.READ, 0, bytes);
      const out = new Float32Array(rd.getMappedRange(0, bytes).slice(0));
      rd.unmap();
      return out;
    }
  }

  // layer-0 blocks (file order, blockLayer[k]==0) and the one later-layer block (blockLayer[k]==1,
  // guaranteed unique for t=1..L-1 by gpu_features.js's header: "layers 1..L-1: exactly 1" block).
  function blockInfo(model) {
    const layer0 = [];
    for (let k = 0; k < model.nBlocks; k++) {
      if (model.blockLayer[k] !== 0) continue;
      layer0.push({
        k, C: model.blockC[k], Cp: model.blockCp[k], lo: model.blockLo[k],
        nbase: model.blockNbase[k], nrows: model.blockNrows[k], nl: model.blockNl[k], foff: model.blockFoff[k],
        pC: model.layer0BlockPC[layer0.length],
        termOff: [model.blockTermOff[k], model.blockTermOff[k + 1]],
        termRowOffOff: [model.blockTermRowOffOff[k], model.blockTermRowOffOff[k + 1]],
        frowsOff: [model.blockFrowsOff[k], model.blockFrowsOff[k + 1]],
      });
    }
    let msg = null;
    for (let k = 0; k < model.nBlocks; k++) {
      if (model.blockLayer[k] !== 1) continue;
      msg = {
        k, C: model.blockC[k], Cp: model.blockCp[k], lo: model.blockLo[k],
        nbase: model.blockNbase[k], nrows: model.blockNrows[k], nl: model.blockNl[k], foff: model.blockFoff[k],
        pC: model.msgPC,
        termOff: [model.blockTermOff[k], model.blockTermOff[k + 1]],
        termRowOffOff: [model.blockTermRowOffOff[k], model.blockTermRowOffOff[k + 1]],
        frowsOff: [model.blockFrowsOff[k], model.blockFrowsOff[k + 1]],
      };
      break;
    }
    return {layer0, msg};
  }

  // host-unrolled products_forward for one block (own term table slice), as WGSL statements.
  // `at(rowExpr)` returns the WGSL lvalue text for channel `c` of product row `rowExpr` -- lets the
  // caller target either a global buffer at some per-atom offset (item 2 above) or a thread-private
  // array (item 4's gram.bis reuse), same codegen either way. `copyBase(rowExpr)` returns the WGSL
  // rvalue text for the density row `rowExpr` feeding rows [0,nbase); pass null to skip the copy
  // (caller already filled the base rows itself, as computeGramBispectrum does for Pb).
  // `termA/termB/termCg/termRowOff` are this block's OWN term arrays (zero-based) -- for a layer-0
  // or message block that means a `.subarray()` slice of gpu_features.js's concatenated
  // model.termA/.../model.termRowOff (see blockInfo()'s termOff/termRowOffOff); for gram.bis it is
  // literally model.gramBis.termA/.../.termRowOff (gram.bis is parsed on its own, never flattened
  // into model.blockLayer et al.), so no slicing is needed there -- passing the wrong (concatenated,
  // block-less) arrays for gram.bis would silently read another block's terms, which is why this
  // function takes the four arrays explicitly rather than reaching into `model` itself.
  function productRows(block, C, at, copyBase, termA, termB, termCg, termRowOff) {
    let s = '';
    if (copyBase) {
      s += `  for (var r = 0u; r < ${block.nbase}u; r++) { for (var c = 0u; c < ${C}u; c++) { ${at('r')} = ${copyBase('r')}; } }\n`;
    }
    if (block.nrows > block.nbase) {
      s += `  var acc: array<f32, ${C}>;\n`;
      for (let o = block.nbase; o < block.nrows; o++) {
        const r0 = termRowOff[o - block.nbase], r1 = termRowOff[o - block.nbase + 1];
        s += `  for (var c = 0u; c < ${C}u; c++) { acc[c] = 0.0; }\n`;
        for (let t = r0; t < r1; t++) {
          const a = termA[t], b = termB[t], cg = termCg[t];
          s += `  for (var c = 0u; c < ${C}u; c++) { acc[c] += ${cg.toPrecision(9)} * (${at(String(a))}) * (${at(String(b))}); }\n`;
        }
        s += `  for (var c = 0u; c < ${C}u; c++) { ${at(String(o))} = acc[c]; }\n`;
      }
    }
    return s;
  }

  // -------------------- 1. gate --------------------
  function gateWGSL(total, gateC, gateN, gateS2) {
    return `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> fg: array<f32>;
var<workgroup> red: array<f32, ${WG}>;
const TOTAL: u32 = ${total}u;
const GATEC: f32 = ${gateC.toPrecision(9)};
const GATEN: f32 = ${gateN.toPrecision(9)};
const GATES2: f32 = ${gateS2.toPrecision(9)};
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let i = w.x;
  if (i >= p.n) { return; }
  let base = i * TOTAL;
  var acc = 0.0;
  for (var k = l.x; k < TOTAL; k += ${WG}u) { let v = buf[base + k]; acc += v * v; }
  red[l.x] = acc;
  workgroupBarrier();
  for (var st = ${WG / 2}u; st > 0u; st >>= 1u) { if (l.x < st) { red[l.x] += red[l.x + st]; } workgroupBarrier(); }
  let f = GATEC / sqrt(1.0 + (red[0] / GATEN) / GATES2);
  if (l.x == 0u) { fg[i] = f; }
  for (var k = l.x; k < TOTAL; k += ${WG}u) { buf[base + k] *= f; }
}
`;
  }

  // -------------------- 2. layer-0 products (all blocks in one dispatch) --------------------
  function layer0ProductsWGSL(model, layer0, aOff, aTotal, poOff, p0Total) {
    let body = '';
    layer0.forEach((blk, k) => {
      body += `  { // block ${k}: nbase=${blk.nbase} nrows=${blk.nrows} C=${blk.C}\n`;
      const at = (r) => `P0[p0base + ${poOff[k]}u + (${r}) * ${blk.C}u + c]`;
      const base = (r) => `A0[a0base + ${aOff[k]}u + (${r}) * ${blk.C}u + c]`;
      const termA = model.termA.subarray(blk.termOff[0], blk.termOff[1]);
      const termB = model.termB.subarray(blk.termOff[0], blk.termOff[1]);
      const termCg = model.termCg.subarray(blk.termOff[0], blk.termOff[1]);
      const termRowOff = model.termRowOff.subarray(blk.termRowOffOff[0], blk.termRowOffOff[1]);
      body += productRows(blk, blk.C, at, base, termA, termB, termCg, termRowOff);
      body += `  }\n`;
    });
    return `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A0: array<f32>;
@group(0) @binding(2) var<storage, read_write> P0: array<f32>;
const A0_TOTAL: u32 = ${aTotal}u;
const P0_TOTAL: u32 = ${p0Total}u;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let a0base = i * A0_TOTAL;
  let p0base = i * P0_TOTAL;
${body}
}
`;
  }

  // -------------------- 3. message layer (density + back-flow) for the one message layer --------------------
  function messageLayerWGSL(model, layer0, poOff, p0Total, msg) {
    const {S, nb, nLm, psz, bC, nbf} = model;
    // geoStride is computeBondGeometry's own derived constant (4 + nb + nLm), not stored on the
    // parsed model itself -- recompute it the same way that kernel's own WGSL does.
    const geoStride = 4 + nb + nLm;
    const nI = model.msgNI[0];
    const C1 = msg.C, CpMsg = msg.Cp, nlMsg = msg.nl, nbase1 = msg.nbase;

    // reduce-add: I[to] += sum_c Pprev[from][c] * W[c][:], Pprev = layer0 block `b`'s P0 slice
    const redOff0 = model.msgReduceOff[0], redOff1 = model.msgReduceOff[1];
    const wOffBase = model.msgReduceWOffOff[0];
    let reduceCode = '';
    for (let f = redOff0; f < redOff1; f++) {
      const b = model.reduceBlk[f], from = model.reduceFrom[f], to = model.reduceTo[f];
      const PvC = layer0[b].C;
      const wOff = model.reduceWOff[wOffBase + (f - redOff0)];
      reduceCode += `  for (var c = 0u; c < ${PvC}u; c++) {\n`;
      reduceCode += `    let s = P0[p0base + ${poOff[b]}u + ${from}u * ${PvC}u + c];\n`;
      reduceCode += `    for (var n2 = 0u; n2 < ${C1}u; n2++) { I[${to}u * ${C1}u + n2] += s * reduceW[${wOff}u + c * ${C1}u + n2]; }\n`;
      reduceCode += `  }\n`;
    }

    // yterm gather groups, by output row o in [0, nbase1)
    const ytRowOff = model.ytermRowOff.subarray(model.msgYtermRowOffOff[0], model.msgYtermRowOffOff[0] + nbase1 + 1);
    const ytBase = model.msgYtermOff[0];
    let gatherCode = '';
    for (let o = 0; o < nbase1; o++) {
      const t0 = ytRowOff[o], t1 = ytRowOff[o + 1];
      gatherCode += `    for (var c = 0u; c < ${C1}u; c++) { acc[c] = 0.0; }\n`;
      for (let t = t0; t < t1; t++) {
        const lm = model.ytermLm[ytBase + t], r = model.ytermR[ytBase + t], deg = model.ytermDeg[ytBase + t], cg = model.ytermCg[ytBase + t];
        gatherCode += `    { let sv = ${cg.toPrecision(9)} * Y[${lm}]; for (var c = 0u; c < ${C1}u; c++) { acc[c] += sv * R[${deg}][c] * Ie[${r}u * ${C1}u + c]; } }\n`;
      }
      gatherCode += `    for (var c = 0u; c < ${C1}u; c++) { A1[a1base + ${o}u * ${C1}u + c] += acc[c]; }\n`;
    }

    const degDecl = `const DEG: array<u32, ${nLm}> = array<u32, ${nLm}>(${Array.from(model.degLm).join('u, ')}u);`;

    return `
struct P { n: u32, S: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> mu: array<i32>;
@group(0) @binding(2) var<storage, read> off: array<u32>;
@group(0) @binding(3) var<storage, read> geoIn: array<f32>;
@group(0) @binding(4) var<storage, read> keepIn: array<u32>;
@group(0) @binding(5) var<storage, read> csrCj: array<i32>;
@group(0) @binding(6) var<storage, read> tab: array<f32>;
@group(0) @binding(7) var<storage, read> P0: array<f32>;
@group(0) @binding(8) var<storage, read> fgate0: array<f32>;
@group(0) @binding(9) var<storage, read> reduceW: array<f32>;
@group(0) @binding(10) var<storage, read_write> A1: array<f32>;

const GEO_STRIDE: u32 = ${geoStride}u;
const PSZ: u32 = ${psz}u;
const P0_TOTAL: u32 = ${p0Total}u;
const A1_TOTAL: u32 = ${nbase1 * C1}u;
const MSGPC: u32 = ${msg.pC}u;
const BC: u32 = ${bC}u;
${degDecl}

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let mu_i = u32(mu[i]);
  let p0base = i * P0_TOTAL;
  let a1base = i * A1_TOTAL;

  var I: array<f32, ${nI * C1}>;
  for (var k = 0u; k < ${nI * C1}u; k++) { I[k] = 0.0; }
${reduceCode}
  for (var k = 0u; k < ${nbase1 * C1}u; k++) { A1[a1base + k] = 0.0; }

  let o0 = off[i]; let o1 = off[i + 1u];
  for (var cnd = o0; cnd < o1; cnd++) {
    if (keepIn[cnd] == 0u) { continue; }
    let j = u32(csrCj[cnd]);
    let mu_j = u32(mu[j]);
    let row = cnd * GEO_STRIDE;
    var Y: array<f32, ${nLm}>;
    for (var k = 0u; k < ${nLm}u; k++) { Y[k] = geoIn[row + 4u + ${nb}u + k]; }

    // forward radial weight R[l][:], species order (mu_i, mu_j), msg block's own pC
    var R: array<array<f32, ${C1}>, ${nlMsg}>;
    for (var l = 0u; l < ${nlMsg}u; l++) {
      for (var c = 0u; c < ${C1}u; c++) { R[l][c] = 0.0; }
      let pairBase = (mu_i * ${S}u + mu_j) * PSZ + MSGPC + l * ${nb}u * ${CpMsg}u;
      for (var q = 0u; q < ${nb}u; q++) {
        let gq = geoIn[row + 4u + q];
        for (var c = 0u; c < ${C1}u; c++) { R[l][c] += gq * tab[pairBase + q * ${CpMsg}u + c]; }
      }
    }

    // back-flow Q[l][:], REVERSED species order (mu_j, mu_i), the back-flow's own bC slot
    var Q: array<array<f32, ${C1}>, ${nbf}>;
    for (var l = 0u; l < ${nbf}u; l++) {
      for (var c = 0u; c < ${C1}u; c++) { Q[l][c] = 0.0; }
      let pairBaseB = (mu_j * ${S}u + mu_i) * PSZ + BC + l * ${nb}u * ${CpMsg}u;
      for (var q = 0u; q < ${nb}u; q++) {
        let gq = geoIn[row + 4u + q];
        for (var c = 0u; c < ${C1}u; c++) { Q[l][c] += gq * tab[pairBaseB + q * ${CpMsg}u + c]; }
      }
    }

    let fj = fgate0[j];
    var Ie: array<f32, ${nI * C1}>;
    for (var r = 0u; r < ${nI}u; r++) {
      let deg = DEG[r];
      let sgn = select(-1.0, 1.0, (deg & 1u) == 1u);
      let s = fj * sgn * Y[r];
      for (var c = 0u; c < ${C1}u; c++) { Ie[r * ${C1}u + c] = I[r * ${C1}u + c] + s * Q[deg][c]; }
    }

    var acc: array<f32, ${C1}>;
${gatherCode}
  }
}
`;
  }

  // -------------------- 4. Gram + bispectrum feature assembly --------------------
  function gramBispectrumWGSL(model, layer0, poOff, p0Total, msg) {
    const {lmaxFeat, gramR, gramRp, gramNpair, gramFoff, F} = model;
    const nbase1 = msg.nbase, C1 = msg.C;
    const gramBis = model.gramBis, Cb = gramBis.C;

    let layer0Copy = '';
    layer0.forEach((blk, k) => {
      const f0 = blk.frowsOff[0], f1 = blk.frowsOff[1];
      for (let f = f0; f < f1; f++) {
        const row = model.frows[f];
        layer0Copy += `  for (var c = 0u; c < ${blk.C}u; c++) { x[xbase + ${blk.foff}u + ${f - f0}u * ${blk.C}u + c] = P0[p0base + ${poOff[k]}u + ${row}u * ${blk.C}u + c]; }\n`;
      }
    });
    let msgCopy = '';
    { const f0 = msg.frowsOff[0], f1 = msg.frowsOff[1];
      for (let f = f0; f < f1; f++) {
        const row = model.frows[f];
        msgCopy += `  for (var c = 0u; c < ${C1}u; c++) { x[xbase + ${msg.foff}u + ${f - f0}u * ${C1}u + c] = A1[a1base + ${row}u * ${C1}u + c]; }\n`;
      }
    }

    let gramCode = '';
    for (let l = 0; l <= lmaxFeat; l++) {
      const nf = model.gramNf[l], nm = 2 * l + 1;
      const rowsBase = model.gramRowsOff[l];
      const gBase = model.gramGOff[l], bmBase = model.gramBmOff[l];
      gramCode += `  { // degree ${l}: nf=${nf} nm=${nm}\n`;
      gramCode += `  var Pg: array<array<f32, ${gramR}>, ${nm}>;\n`;
      gramCode += `  var Pb_${l}: array<array<f32, ${Cb}>, ${nm}>;\n`;
      for (let mm = 0; mm < nm; mm++) {
        gramCode += `  for (var k = 0u; k < ${gramR}u; k++) { var acc = 0.0;\n`;
        for (let f = 0; f < nf; f++) {
          const rowIdx = model.gramRows[rowsBase + f * nm + mm];
          gramCode += `    for (var c = 0u; c < ${C1}u; c++) { acc += A1[a1base + ${rowIdx}u * ${C1}u + c] * gramG[${gBase}u + (${f}u * ${C1}u + c) * ${gramRp}u + k]; }\n`;
        }
        gramCode += `    Pg[${mm}][k] = acc; }\n`;
        gramCode += `  for (var k = 0u; k < ${Cb}u; k++) { var acc = 0.0;\n`;
        for (let f = 0; f < nf; f++) {
          const rowIdx = model.gramRows[rowsBase + f * nm + mm];
          gramCode += `    for (var c = 0u; c < ${C1}u; c++) { acc += A1[a1base + ${rowIdx}u * ${C1}u + c] * gramBm[${bmBase}u + (${f}u * ${C1}u + c) * ${gramBis.Cp}u + k]; }\n`;
        }
        gramCode += `    Pb_${l}[${mm}][k] = acc; }\n`;
      }
      let pair = 0;
      for (let a = 0; a < gramR; a++) {
        for (let b = a; b < gramR; b++) {
          gramCode += `  { var acc = 0.0; for (var mm = 0u; mm < ${nm}u; mm++) { acc += Pg[mm][${a}] * Pg[mm][${b}]; } x[xbase + ${gramFoff}u + ${l}u * ${gramNpair}u + ${pair}u] = acc; }\n`;
          pair++;
        }
      }
      gramCode += `  for (var mm = 0u; mm < ${nm}u; mm++) { for (var c = 0u; c < ${Cb}u; c++) { Pb[${l * l}u * ${Cb}u + mm * ${Cb}u + c] = Pb_${l}[mm][c]; } }\n`;
      gramCode += `  }\n`;
    }

    const at = (r) => `Pb[(${r}) * ${Cb}u + c]`;
    // gram.bis's term arrays are its own (un-concatenated) arrays, not slices of model.termA/etc.
    const bisTerms = productRows(gramBis, Cb, at, null, gramBis.termA, gramBis.termB, gramBis.termCg, gramBis.termRowOff);
    // Pb's base rows (0..nLmFeat-1) are already filled by gramCode above, hence `copyBase=null`.
    let bisCopy = '';
    for (let f = 0; f < gramBis.frows.length; f++) {
      const row = gramBis.frows[f];
      bisCopy += `  for (var c = 0u; c < ${Cb}u; c++) { x[xbase + ${gramBis.foff}u + ${f}u * ${Cb}u + c] = Pb[${row}u * ${Cb}u + c]; }\n`;
    }

    return `
struct P { n: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> A1: array<f32>;
@group(0) @binding(2) var<storage, read> P0: array<f32>;
@group(0) @binding(3) var<storage, read> gramG: array<f32>;
@group(0) @binding(4) var<storage, read> gramBm: array<f32>;
@group(0) @binding(5) var<storage, read_write> x: array<f32>;

const P0_TOTAL: u32 = ${p0Total}u;
const A1_TOTAL: u32 = ${nbase1 * C1}u;
const F: u32 = ${F}u;

@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let p0base = i * P0_TOTAL;
  let a1base = i * A1_TOTAL;
  let xbase = i * F;
  // sized for ALL of gram.bis's rows (nrows, not just its nbase=(lmaxFeat+1)^2 base rows): the
  // product rows productRows() below writes land past nbase in this same array.
  var Pb: array<f32, ${gramBis.nrows * Cb}>;

${layer0Copy}
${msgCopy}
${gramCode}
${bisTerms}
${bisCopy}
}
`;
  }

  // model.gramRows is an Int32Array of model-fixed row indices, baked into gramCode above as WGSL
  // literals at generation time -- never uploaded to or read from the GPU.

  FeatureKernels.prototype._gatePipe = function (t) {
    this._gateCache = this._gateCache || {};
    if (this._gateCache[t]) return this._gateCache[t];
    const m = this.model;
    const total = t === 0 ? this.aTotal : (() => { const msg = blockInfo(m).msg; return msg.nbase * msg.C; })();
    const code = gateWGSL(total, m.gateC[t], m.gateN[t], m.gateS2[t]);
    const mod = this.dev.createShaderModule({code});
    const p = this.dev.createComputePipelineAsync({layout: 'auto', compute: {module: mod, entryPoint: 'main'}});
    return (this._gateCache[t] = p);
  };

  // scales `buf` (n atoms, `total` scalars per atom) in place by this layer's gate factor and
  // returns the per-atom factor buffer `fgate` (also needed by computeMessageLayer's back-flow).
  // If the model has no gate (model.gate===false), `buf` is left untouched and `fgate` reads back
  // as all-ones (a tiny buffer written once and cached), so callers never need a gate/no-gate branch.
  FeatureKernels.prototype.gateApply = async function (buf, total, n, t) {
    const d = this.dev, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const fgate = this.buf('fgate' + t, 4 * n, st);
    if (!this.model.gate) {
      d.queue.writeBuffer(fgate, 0, new Float32Array(n).fill(1));
      return {fgate};
    }
    const pipe = await this._gatePipe(t);
    const P = this.buf('gateP' + t, 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(P, 0, new Uint32Array([n, 0, 0, 0]));
    const bg = d.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [P, buf, fgate].map((buffer, binding) => ({binding, resource: {buffer}}))});
    const enc = d.createCommandEncoder();
    const c = enc.beginComputePass();
    c.setPipeline(pipe); c.setBindGroup(0, bg); c.dispatchWorkgroups(n);
    c.end();
    d.queue.submit([enc.finish()]);
    if (this.error) throw new Error('WebGPU: ' + this.error);
    return {fgate};
  };

  FeatureKernels.prototype._stage2Pipes = async function () {
    if (this._s2) return this._s2;
    const m = this.model, bi = blockInfo(m);
    const poOff = []; { let o = 0; for (const blk of bi.layer0) { poOff.push(o); o += blk.nrows * blk.C; } }
    const p0Total = poOff.length ? poOff[poOff.length - 1] + bi.layer0[bi.layer0.length - 1].nrows * bi.layer0[bi.layer0.length - 1].C : 0;
    const l0Mod = this.dev.createShaderModule({code: layer0ProductsWGSL(m, bi.layer0, this.aOff, this.aTotal, poOff, p0Total)});
    const msgMod = this.dev.createShaderModule({code: messageLayerWGSL(m, bi.layer0, poOff, p0Total, bi.msg)});
    const gramMod = this.dev.createShaderModule({code: gramBispectrumWGSL(m, bi.layer0, poOff, p0Total, bi.msg)});
    const pipeL0Prod = await this.dev.createComputePipelineAsync({layout: 'auto', compute: {module: l0Mod, entryPoint: 'main'}});
    const pipeMsg = await this.dev.createComputePipelineAsync({layout: 'auto', compute: {module: msgMod, entryPoint: 'main'}});
    const pipeGram = await this.dev.createComputePipelineAsync({layout: 'auto', compute: {module: gramMod, entryPoint: 'main'}});
    return (this._s2 = {bi, poOff, p0Total, pipeL0Prod, pipeMsg, pipeGram});
  };

  // runs products_forward for every layer-0 block in one dispatch; A0 is computeLayer0Density's
  // output. Returns {P0, poOff, p0Total} (see the header comment for the layout).
  FeatureKernels.prototype.computeLayer0Products = async function (n, A0) {
    const {poOff, p0Total, pipeL0Prod} = await this._stage2Pipes();
    const d = this.dev, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const P = this.buf('l0pP', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(P, 0, new Uint32Array([n, 0, 0, 0]));
    const P0 = this.buf('P0', Math.max(4, 4 * n * p0Total), st);
    const bg = d.createBindGroup({layout: pipeL0Prod.getBindGroupLayout(0), entries: [P, A0, P0].map((buffer, binding) => ({binding, resource: {buffer}}))});
    const enc = d.createCommandEncoder();
    const c = enc.beginComputePass();
    c.setPipeline(pipeL0Prod); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil(n / WG));
    c.end();
    d.queue.submit([enc.finish()]);
    if (this.error) throw new Error('WebGPU: ' + this.error);
    return {P0, poOff, p0Total};
  };

  // the message layer's density (+ back-flow): needs computeLayer0Products' P0 (post products,
  // consumed by reduce-add) and layer 0's stored gate factor fgate0 (from gateApply(A0, ..., 0)).
  // geo/off/cjBuf/muBuf: the same CSR/geometry buffers computeLayer0Density takes. Returns
  // {A1, nbase: msg.nbase, C: msg.C}.
  FeatureKernels.prototype.computeMessageLayer = async function (n, offArr, geo, tab, cjBuf, muBuf, P0info, fgate0) {
    const {bi, p0Total, pipeMsg} = await this._stage2Pipes();
    const msg = bi.msg, d = this.dev, m = this.model;
    const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const P = this.buf('msgP', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(P, 0, new Uint32Array([n, m.S, 0, 0]));
    const off = this.buf('msgOff', 4 * offArr.length, st);
    d.queue.writeBuffer(off, 0, Uint32Array.from(offArr, Number));
    const A1 = this.buf('A1', Math.max(4, 4 * n * msg.nbase * msg.C), st);
    const entries = [P, muBuf, off, geo.geoOut, geo.keepOut, cjBuf, tab.tab, P0info.P0, fgate0, this.buf('reduceW', Math.max(4, 4 * m.reduceW.length), st), A1];
    if (m.reduceW.length) d.queue.writeBuffer(entries[9], 0, m.reduceW);
    const bg = d.createBindGroup({layout: pipeMsg.getBindGroupLayout(0), entries: entries.map((buffer, binding) => ({binding, resource: {buffer}}))});
    const enc = d.createCommandEncoder();
    const c = enc.beginComputePass();
    c.setPipeline(pipeMsg); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil(n / WG));
    c.end();
    d.queue.submit([enc.finish()]);
    if (this.error) throw new Error('WebGPU: ' + this.error);
    return {A1, nbase: msg.nbase, C: msg.C};
  };

  // final feature assembly: layer-0 frows (from P0), layer-1/last-layer frows (from A1 directly),
  // Gram invariants and the bispectrum's own products+frows. Returns {x} sized n*model.F.
  FeatureKernels.prototype.computeGramBispectrum = async function (n, A1info, P0info) {
    const {pipeGram} = await this._stage2Pipes();
    const d = this.dev, m = this.model, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const P = this.buf('gramP', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    d.queue.writeBuffer(P, 0, new Uint32Array([n, 0, 0, 0]));
    const gramG = this.buf('gramG', 4 * m.gramG.length, st); d.queue.writeBuffer(gramG, 0, m.gramG);
    const gramBm = this.buf('gramBm', 4 * m.gramBm.length, st); d.queue.writeBuffer(gramBm, 0, m.gramBm);
    const x = this.buf('x', Math.max(4, 4 * n * m.F), st);
    const entries = [P, A1info.A1, P0info.P0, gramG, gramBm, x];
    const bg = d.createBindGroup({layout: pipeGram.getBindGroupLayout(0), entries: entries.map((buffer, binding) => ({binding, resource: {buffer}}))});
    const enc = d.createCommandEncoder();
    const c = enc.beginComputePass();
    c.setPipeline(pipeGram); c.setBindGroup(0, bg); c.dispatchWorkgroups(Math.ceil(n / WG));
    c.end();
    d.queue.submit([enc.finish()]);
    if (this.error) throw new Error('WebGPU: ' + this.error);
    return {x, F: m.F};
  };

  // end-to-end: geometry -> pair tables -> layer-0 density -> gate -> layer-0 products -> message
  // layer (+back-flow) -> gate -> Gram/bispectrum assembly -> x. `a`: the same input shape
  // computeBondGeometry takes (pos/mu/off/cj/csh); returns {x, species, n} (x: GPU buffer, F wide
  // per atom, matching self.engine.features(inp)'s x/species/n contract so a caller can pass x
  // straight to Readout.run after reading it back, or keep it on the device -- see worker.js).
  FeatureKernels.prototype.computeFeatures = async function (a) {
    const n = a.mu.length;
    const geo = await this.computeBondGeometry(a);
    const tab = await this.buildPairTables();
    const dens = await this.computeLayer0Density(n, a.off, geo, tab, geo.cjBuf, geo.muBuf);
    const g0 = await this.gateApply(dens.A, dens.aTotal, n, 0);
    const p0 = await this.computeLayer0Products(n, dens.A);
    const msgA = await this.computeMessageLayer(n, a.off, geo, tab, geo.cjBuf, geo.muBuf, p0, g0.fgate);
    await this.gateApply(msgA.A1, msgA.nbase * msgA.C, n, 1);
    const out = await this.computeGramBispectrum(n, msgA, p0);
    return {x: out.x, n, F: out.F};
  };

  root.IlmlipGpu = root.IlmlipGpu || {};
  root.IlmlipGpu.FeatureKernels = FeatureKernels;
  root.IlmlipGpu._bondOwners = bondOwners; // exposed for tests only
})(typeof self !== 'undefined' ? self : globalThis);
