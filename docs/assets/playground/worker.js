// Worker: Pyodide and ASE run the tasks, the WASM engine computes energies and forces.
// Without the engine files it runs in demo mode (ASE EMT).
'use strict';

// the threaded engine starts its pool workers from this script: they only run the engine's code
const pool = self.name === 'em-pthread';
// relaxed SIMD (fused multiply-add, ~25 % faster) where the browser validates a module using it
const RS = (() => {
  const v = [0xfd, 0x0c, ...new Array(16).fill(0)];
  const body = [0, ...v, ...v, ...v, 0xfd, 0x85, 0x02, 0x1a, 0x0b];
  const m = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 1, 4, 1, 0x60, 0, 0, 3, 2, 1, 0, 0x0a, body.length + 2, 1, body.length, ...body];
  try { return WebAssembly.validate(new Uint8Array(m)) ? '_rs' : ''; } catch (e) { return ''; }
})();
if (pool) importScripts(new URL('engine/ilmlip_engine_mt' + RS + '.js', self.location.href).href);

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/';
const ASE = 'ase==3.30.0';
const PY_FILES = ['ilmlip_web.py', 'io.py', 'vibes.py', 'eosfit.py', 'phonons.py', 'elastic.py', 'runner.py', 'tasks.py', 'ptconvert.py'];

let base = '', py = null, R = null, manifest = null, advanced = {}, demo = true, engineApi = false;
let busy = false, threads = 0, mtOk = false;
self.nl = null;
let gpuInfo = {ok: false, reason: 'not probed'}, wantGpu = false;
const modules = {};      // engine WebAssembly modules by variant ('st', 'mt'), created once
const modelCache = new Map();

// GPU readout. The calculator (Python) asks pgGpuOn() and then awaits pgCompute(inputs) through pyodide's
// run_sync (JSPI). Per step: engine.features -> Readout.run (mapAsync) -> engine.finish. The first MD steps per
// model and atom count time both paths for real and keep the faster one; any error or a lost device switches the
// run to the CPU engine for good, with a note. See docs/wasm/WEBGPU.md.
// The neighbour list can also be built on the device (gpu_nl.js) when the readout runs there and the list
// wins the timing: gpu.nl.use. Then the CPU arrays are cached between rebuilds and read back only on a rebuild.
// GPU features (gpu_features.js/gpu_features_kernels.js): an optional
// replacement for self.engine.features(inp) that runs the whole forward feature pipeline (geometry,
// radial tables, layer-0 density, products, the one message-passing layer with back-flow, gate,
// Gram + bispectrum) on the device instead of WASM. Built alongside gpu.ro in gpuSetup() from the
// same model bytes; gpu.feat.ok is false (and gpuStep() falls back to self.engine.features(inp))
// whenever the model's feature pipeline cannot be parsed/built, or the chain's feature width does
// not match self.engine.nfeat, or a GPU feature kernel throws at runtime (device lost, adapter
// limits too low, etc. -- disabled for good until the next model/device setup, same policy as a
// gpu.ro failure). See gpu_features_kernels.js's header for what the chain computes and why it
// needs a higher maxStorageBuffersPerShaderStage than the default (requested below).
const gpu = {force: false, want: false, on: false, dev: null, ro: null, roFor: null, key: '', use: false, timeoutMs: 20000,
  nlOn: true, nl: {obj: null, use: false, rebuilds: 0}, feat: {ok: false, fk: null, reason: 'not set up'}};

// ?test=1 on the worker URL (the GPU tests) switches on the debug message and exposes the state
const TEST = /[?&]test=1/.test(self.location.search);
if (TEST) {
  self.pgGpu = gpu;
  self.pgModules = modules;
  self.pgUnhandled = [];
  self.addEventListener('unhandledrejection', (e) => self.pgUnhandled.push(String(e.reason && e.reason.message || e.reason)));
}

function gpuDropReadout() {
  const ro = gpu.ro;
  gpu.ro = null; gpu.roFor = null; gpu.key = ''; gpu.use = false; gpu.cal = null;
  try { if (ro) ro.destroy(); } catch (e) { /* device already gone */ }
  try { if (gpu.nl.obj) gpu.nl.obj.destroy(); } catch (e) { /* device already gone */ }
  gpu.nl.obj = null; gpu.nl.use = false;
  // FeatureKernels has no destroy() (gpu_features_kernels.js) -- its buffers are reclaimed when
  // gpu.dev itself is destroyed/lost (gpuReset()/the device's `lost` handler below); dropping the
  // reference here only stops it from being reused across models/devices.
  gpu.feat = {ok: false, fk: null, reason: 'dropped'};
}
function gpuReset() {
  gpuDropReadout();
  const dev = gpu.dev;
  gpu.dev = null;
  try { if (dev) dev.destroy(); } catch (e) { /* device already gone */ }
  Object.assign(gpu, {force: false, want: false, on: false});
}
function gpuNote(text, off) {
  if (off) gpu.on = false;
  postMessage({type: 'compute', mode: gpu.on && gpu.use ? 'gpu' : 'cpu', note: text});
}
self.pgGpuOn = () => gpu.on;
const NO_JSPI = 'This browser cannot wait for the GPU here (no JSPI)';
self.pgGpuOff = (why) => { if (gpu.on) gpuNote(why + ', using the CPU', true); };

async function gpuSetup() {
  if (!gpu.dev) {
    const info = await self.IlmlipGpu.detect();
    if (!info.ok) throw new Error(info.reason);
    // the feature pipeline's message-passing kernel binds more storage buffers per stage than the
    // default limit (8) guarantees (gpu_features_kernels.js's header explains why); ask for the
    // adapter's own maximum so that kernel's pipeline creation does not fail on capable hardware,
    // but fall back to the plain (default-limits) device if the adapter or browser rejects that --
    // the readout alone never needed it, so this must never break the existing GPU readout path.
    const a = info.adapter;
    try {
      gpu.dev = await a.requestDevice({requiredLimits: {maxStorageBuffersPerShaderStage: a.limits.maxStorageBuffersPerShaderStage}});
    } catch (e) {
      gpu.dev = await a.requestDevice();
    }
    const dev = gpu.dev;
    dev.lost.then((i) => { if (gpu.dev === dev) { gpu.dev = null; gpu.ro = null; gpu.roFor = null; gpu.key = ''; gpu.nl.obj = null; gpu.nl.use = false; gpu.feat = {ok: false, fk: null, reason: 'GPU lost'}; gpuNote('GPU lost (' + (i.message || i.reason) + '), using the CPU', true); } });
  }
  const ro = self.IlmlipGpu.parseReadout(self.engineBytes);
  const lim = gpu.dev.limits;
  if (ro.F !== self.engine.nfeat) throw new Error('readout does not match the engine');
  for (const l of ro.layers) if (l.W.byteLength > lim.maxStorageBufferBindingSize) throw new Error('model readout too large for this adapter');
  gpuDropReadout();
  gpu.ro = await self.IlmlipGpu.Readout.create(gpu.dev, ro);
  gpu.roFor = self.engineBytes;
  await gpuFeaturesSetup();
}

// builds the on-device forward feature pipeline for the current model; on any failure leaves
// gpu.feat.ok false (with a reason) so gpuStep() falls back to self.engine.features(inp) -- never
// throws, mirroring how a GPU neighbour-list failure falls back to the CPU list rather than failing
// the whole GPU readout path.
async function gpuFeaturesSetup() {
  gpu.feat = {ok: false, fk: null, reason: 'not probed'};
  try {
    const model = self.IlmlipGpu.parseFeatureModel(self.engineBytes);
    if (model.F !== self.engine.nfeat) throw new Error('feature pipeline does not match the engine');
    const fk = await self.IlmlipGpu.FeatureKernels.create(gpu.dev, model);
    gpu.feat = {ok: true, fk, reason: ''};
  } catch (e) {
    gpu.feat = {ok: false, fk: null, reason: String(e && e.message || e)};
  }
}

// settles with p, or fails after gpu.timeoutMs (a hung device never settles)
async function guarded(p, what) {
  let timer;
  const stuck = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error(what + ' timed out')), gpu.timeoutMs); });
  try { return await Promise.race([p, stuck]); } finally { clearTimeout(timer); }
}

// features on the GPU when available (see gpuFeaturesSetup()), else self.engine.features(inp)'s own
// x. self.engine.prepare(inp) (vv_prepare_*, cpu_engine.cpp's split<T> mode 3) does the same
// filter/geometry/message-passing setup finish() needs without also computing x and the last layer's
// forward a first time -- finish() (mode 2) recomputes the last layer's forward anyway to get the
// activations its backward pass needs, so that work does not need doing twice. This is the real
// saving: prepare()+finish() is faster than features()+finish() (see docs/wasm/test_parity.mjs-style
// bench_handoff numbers in commit history), independent of whether x itself came from the GPU.
// Falls back to the CPU's own x via the full features() call when the GPU feature pipeline is
// unavailable or fails, same as before. Using the GPU-computed x in place of the CPU one is still
// correct forces-wise to the same precision-mismatch tolerance calibrate() already accepts for
// GPU-vs-CPU energies/forces (relDiff <= 1e-3): finish()'s backward Jacobian is evaluated at
// finish()'s own freshly-recomputed (CPU) x, so feeding the readout a slightly different (GPU) x
// only shifts the linearisation point by that same small amount, and calibrate()'s existing check
// disables the whole GPU path for good if that ever pushes the mismatch past tolerance.
async function gpuFeatures(inp) {
  if (gpu.feat.ok) {
    try {
      const mu = inp.species || self.engine.indices(inp.numbers);
      const nb = inp.neighbors;
      const a = {pos: inp.positions, mu, off: nb.off, cj: nb.cj, csh: nb.csh};
      const r = await gpu.feat.fk.computeFeatures(a);
      const x = await gpu.feat.fk.readBuffer(r.x, r.n * r.F * 4);
      const p = self.engine.prepare({...inp, species: mu});
      return {x, species: p.species, n: p.n};
    } catch (e) {
      gpu.feat = {ok: false, fk: gpu.feat.fk, reason: 'GPU features failed (' + String(e && e.message || e).split('\n')[0] + '), using the CPU features'};
    }
  }
  const f = self.engine.features(inp);
  return {x: f.x.slice(), species: f.species, n: f.n};
}

// post: records the list's displacement check next to the readout; null when it asks for a rebuild
async function gpuStep(inp, post) {
  const f = await gpuFeatures(inp);
  const x = f.x;
  const r = await guarded(gpu.ro.run(x, f.species, f.n, post), 'GPU step');
  if (post && r.flag) return null;
  const out = self.engine.finish(r.hs, r.gx);
  if (!Number.isFinite(out.energy) || !out.forces.every(Number.isFinite)) throw new Error('GPU returned non-finite values');
  return out;
}

const relDiff = (a, b) => {
  let d = 0, m = 0;
  for (let k = 0; k < a.length; k++) { d = Math.max(d, Math.abs(a[k] - b[k])); m = Math.max(m, Math.abs(b[k])); }
  return d / Math.max(m, 0.05);                         // forces of a relaxed structure are rounding noise
};

// resolution of performance.now (Firefox rounds to 1 ms, strict privacy settings to 100 ms)
function timerTick() {
  const now = () => performance.now(), stop = Date.now() + 400;
  const edge = () => { const a = now(); let b = a; while (b === a && Date.now() < stop) b = now(); return b === a ? Infinity : b; };
  const e1 = edge(), e2 = edge();
  return e2 - e1;
}

const MAX_TICK = 5;                                     // ms; a coarser timer cannot rank two steps
// steady-state ms per call of fn: two untimed warm-ups (pipelines, buffers, first read-back), then the median of up to
// 7 samples, each at least 20 ticks long; stops after ~0.7 s once it has 3 samples
async function timed(fn, tick) {
  const want = Math.max(10, 20 * tick), t0 = performance.now();
  let r = await fn();
  if (performance.now() - t0 < 300) r = await fn();
  const stop = performance.now() + 700, s = [];
  for (let reps = 1; s.length < 7 && (s.length < 3 || performance.now() < stop);) {
    const a = performance.now();
    for (let k = 0; k < reps; k++) r = await fn();
    const dt = performance.now() - a;
    if (dt < want && reps < 64) reps *= 2; else s.push(dt / reps);
  }
  s.sort((x, y) => x - y);
  return {ms: s[s.length >> 1], r};
}

// median ms of an empty submit plus mapAsync of 4 bytes: what every GPU step pays at least
async function readbackFloor() {
  const d = gpu.dev, src = d.createBuffer({size: 4, usage: GPUBufferUsage.COPY_SRC}), dst = d.createBuffer({size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
  try {
    const s = [];
    for (let k = 0; k < 4; k++) {
      const t = performance.now(), enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, dst, 0, 4);
      d.queue.submit([enc.finish()]);
      await guarded(dst.mapAsync(GPUMapMode.READ), 'GPU read-back');
      dst.unmap();
      s.push(performance.now() - t);
    }
    s.sort((x, y) => x - y);
    return s[s.length >> 1];
  } finally { src.destroy(); dst.destroy(); }
}
const MAX_FLOOR = 30;                                   // ms; above this (Firefox: 100 ms) a per-step read-back cannot win

const fmtMs = (v) => v.toFixed(v < 10 ? 1 : 0) + ' ms';

// the device list against the Python one (its last build time comes with the input) and against the CPU result
async function calibrateNl(inp, ref, tick) {
  const nl = gpu.nl;
  if (!gpu.nlOn || !inp.nl) return '';
  try {
    nl.obj = nl.obj || await self.IlmlipGpu.NeighbourList.create(gpu.dev);
    const a = nlInput(inp);
    await guarded(nl.obj.rebuild(a), 'GPU neighbour list');
    const g = await timed(() => guarded(nl.obj.rebuild(a), 'GPU neighbour list'), Math.min(tick, MAX_TICK));
    const r = self.engine.compute({positions: inp.positions, species: inp.species, neighbors: nl.obj.neigh});
    if (relDiff(r.forces, ref.forces) > 1e-3 || Math.abs(r.energy - ref.energy) > 1e-4 * (Math.abs(ref.energy) + 1)) throw new Error('GPU list differs from the CPU list');
    nl.use = gpu.force || (tick <= MAX_TICK && g.ms < inp.nl.buildMs);
    return `; neighbour list on the ${nl.use ? 'GPU' : 'CPU'} (${fmtMs(g.ms)} per rebuild against ${fmtMs(inp.nl.buildMs)} on the CPU)`;
  } catch (e) {
    nl.use = false;
    return e.close ? '' : `; GPU neighbour list failed (${String(e && e.message || e).split('\n')[0]}), using the CPU list`;
  }
}

// Auto mode times real MD steps, not a micro-benchmark: wall time from one step's end to the next, so the list,
// Python and the integrator count on both paths. The preferred path runs PROBE_WARM + PROBE_K steps, then the other
// one; the GPU must be more than 10 % faster to win. Runs shorter than MIN_RUN steps (and anything but MD) take a
// prior: the GPU only for a large model on many atoms. The outcome is kept per model and atom-count bucket.
const PROBE_WARM = 2, PROBE_K = 10, MIN_RUN = 60, GAIN = 0.9, WATCH = 50, SLACK = 1.3;
const planned = new Map();
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const priorGpu = (n) => n >= 2000 && /-(M|L|XL|XXL)(-|$)/.test(lastModel && lastModel.name || '');

async function calibrate(inp) {
  gpu.nl.use = false;
  gpu.cal = null;
  gpu.lastEnd = null;
  if (!(gpu.tick > 0)) gpu.tick = timerTick();
  const tick = gpu.tick, n = inp.positions.length / 3, id = (lastModel && lastModel.name) + ':' + Math.round(2 * Math.log2(n));
  const fine = tick <= MAX_TICK, hit = planned.get(id);
  const steps = gpu.runSteps || 0, probe = !gpu.force && fine && !hit && steps >= MIN_RUN;
  const prior = gpu.force || (hit ? hit.use : fine && priorGpu(n));
  if (!probe && !prior) {
    gpu.use = false;
    gpuNote(hit ? hit.note : fine ? 'Using the CPU (short run or small system)' : 'The browser timer is too coarse to compare the GPU with the CPU, using the CPU');
    return;
  }
  if (!gpu.force && fine) {
    const fl = await readbackFloor();
    if (fl > MAX_FLOOR) { gpu.use = false; gpuNote(`GPU slower here (reading back takes ${fmtMs(fl)} per step), using the CPU`); return; }
  }
  await gpuStep(inp);                                    // first call allocates buffers
  const rc = self.engine.compute(inp), rg = await gpuStep(inp);
  const okF = relDiff(rg.forces, rc.forces) <= 1e-3, okE = Math.abs(rg.energy - rc.energy) <= 1e-4 * (Math.abs(rc.energy) + 1);
  if (!(okF && okE)) throw new Error('GPU result differs from the CPU');
  const t = await calibrateNl(inp, rc, tick);
  if (!probe) {
    gpu.use = true;
    gpuNote(gpu.force ? 'GPU readout (forced)' + t : 'GPU readout: ' + (hit ? 'faster in the earlier timing' : 'large model and system') + t);
    return;
  }
  const first = priorGpu(n);
  gpu.use = first;
  gpu.cal = {id, order: [first, !first], ph: 0, k: 0, t: [[], []], nlText: t};
  gpuNote('GPU readout: timing both paths over the first steps');
}

const nlInput = (inp) => ({pos: inp.positions, mu: inp.species, ...inp.nl});

// called after every step: probes, then watches the chosen path once (50 steps against the other path's probe time)
function trackStep(onGpu) {
  const now = performance.now(), prev = gpu.lastEnd, c = gpu.cal;
  gpu.lastEnd = now;
  if (!c || gpu.force || prev == null || onGpu !== gpu.use) return;
  const dt = now - prev;
  if (c.ph < 2) {
    if (++c.k > PROBE_WARM) c.t[c.ph].push(dt);
    if (c.k < PROBE_WARM + PROBE_K) return;
    c.k = 0;
    if (++c.ph < 2) { gpu.use = c.order[1]; return; }
    const tg = median(c.t[c.order[0] ? 0 : 1]), tc = median(c.t[c.order[0] ? 1 : 0]);
    gpu.use = tg < GAIN * tc;
    planned.set(c.id, {use: gpu.use, note: `Using the CPU: ${fmtMs(tc)} per step against ${fmtMs(tg)} on the GPU`});
    c.base = {g: tg, c: tc};
    c.w = [];
    gpuNote(gpu.use ? `GPU readout: ${fmtMs(tg)} per step against ${fmtMs(tc)} on the CPU${c.nlText}` : planned.get(c.id).note);
    return;
  }
  c.w.push(dt);
  if (c.w.length < WATCH) return;
  gpu.cal = null;
  const mean = median(c.w), other = onGpu ? c.base.c : c.base.g;
  if (mean <= SLACK * other) return;
  gpu.use = !onGpu;
  planned.delete(c.id);
  gpuNote(onGpu ? `GPU slower while running (${fmtMs(mean)} against ${fmtMs(other)}), using the CPU` : `GPU readout: faster while running (${fmtMs(other)} against ${fmtMs(mean)} on the CPU)`);
}

self.pgGpuNl = (n) => gpu.on && gpu.use && gpu.nl.use && gpu.key === n + ':' + self.engineBytes.length;
self.pgComputeNl = async (inp) => {
  const nl = gpu.nl;
  if (!self.pgGpuNl(inp.positions.length / 3)) return;
  const a = nlInput(inp), post = (enc, dst, off) => nl.obj.encodeCheck(enc, dst, off);
  try {
    let fresh = false;
    for (;;) {
      if (!nl.obj.prepare(a)) {
        try {
          if (gpu.nlWidth) nl.obj.W = gpu.nlWidth;
          await guarded(nl.obj.rebuild(a), 'GPU neighbour list');
        } catch (e) {
          if (!e.close) { nl.use = false; gpuNote(`GPU neighbour list failed (${String(e && e.message || e).split('\n')[0]}), using the CPU list`); }
          return;
        }
        nl.rebuilds++;
        fresh = true;
        if (!nl.obj.prepare(a)) throw new Error('GPU neighbour list does not fit its input');
      }
      const out = await gpuStep({positions: inp.positions, species: inp.species, neighbors: nl.obj.neigh}, post);
      if (out) { trackStep(true); return out; }
      if (fresh) throw new Error('GPU neighbour list check failed after a rebuild');
      nl.obj.L = null;
    }
  } catch (e) {
    gpuDropReadout();
    gpuNote('GPU failed (' + String(e && e.message || e).split('\n')[0] + '), using the CPU', true);
    return;
  }
};

self.pgCompute = async (inp) => {
  if (!gpu.on) return self.engine.compute(inp);
  try {
    if (!gpu.ro || gpu.roFor !== self.engineBytes) { gpu.key = ''; await gpuSetup(); }
    const key = (inp.positions.length / 3) + ':' + self.engineBytes.length;
    if (gpu.key !== key) { gpu.use = false; await calibrate(inp); gpu.key = key; }
    const onGpu = gpu.use;
    const out = onGpu ? await gpuStep(inp) : self.engine.compute(inp);
    trackStep(onGpu);
    return out;
  } catch (e) {
    gpuDropReadout();
    gpuNote('GPU failed (' + String(e && e.message || e).split('\n')[0] + '), using the CPU', true);
    return self.engine.compute(inp);
  }
};

// the neighbour list module (docs/wasm/neighbours.cpp): the list goes straight into the engine's memory
self.pgNl = () => !!(self.nl && self.engine);
self.pgNlBuild = (inp) => {
  self.nl.build(inp);
  self.engine.setNeighbors(self.nl.views(), inp.positions.length / 3, inp.key);
  return self.nl.minDistance;
};
self.pgNlCell = (cell, key) => {
  self.nl.setCell(cell);
  self.engine.setShifts(self.nl.views().csh, key);
};

function status(stage, text, progress) { postMessage({type: 'status', stage, text, progress, demo}); }
function logMsg(text, level) { postMessage({type: 'log', text, level: level || 'info'}); }

self.pgPost = (msg) => {
  const transfer = [];
  const grab = (o) => {
    for (const k of Object.keys(o)) {
      const v = o[k];
      if (ArrayBuffer.isView(v)) { o[k] = v.byteOffset === 0 && v.byteLength === v.buffer.byteLength ? v : v.slice(); transfer.push(o[k].buffer); }
    }
  };
  if (msg.frame) grab(msg.frame);
  postMessage(msg, transfer);
};

const chan = new MessageChannel();
let yieldResolve = null;
chan.port1.onmessage = () => { const r = yieldResolve; yieldResolve = null; if (r) r(); };
self.pgYield = () => new Promise((r) => { yieldResolve = r; chan.port2.postMessage(0); });

// the threaded engine needs shared memory, which the page has under cross-origin isolation
function variant() { return mtOk && threads !== 1 ? 'mt' : 'st'; }

async function engineModule(v) {
  if (!modules[v]) {
    const dir = base + 'engine/';
    if (v === 'mt') {
      importScripts(dir + 'ilmlip_engine_mt' + RS + '.js');
      modules.mt = await createEngineMt({locateFile: (f) => dir + f});
    } else modules.st = await createEngine({locateFile: (f) => dir + f});
  }
  return modules[v];
}

async function makeEngine(bytes) {
  const v = variant();
  const next = await IlmlipEngine.create(bytes, {module: await engineModule(v)});
  next.setThreads(threads);
  const old = self.engine;
  self.engine = next;
  if (gpu.ro && gpu.roFor !== bytes) gpuDropReadout();
  if (old) old.destroy();
  if (typeof R !== 'undefined' && R && R.release) R.release();
  self.engineBytes = bytes;
  self.engineVariant = v;
  return next.header;
}

async function exists(url) {
  try { const r = await fetch(url, {method: 'HEAD'}); return r.ok; } catch (e) { return false; }
}

// None of this needs Python, so it starts immediately and overlaps with Pyodide/ASE loading
// below instead of running after it: on a cold load this used to be 9+ PY_FILES round trips,
// up to 4 engine/model existence checks and a WebGPU adapter negotiation, all strictly serial
// after Pyodide and ASE were already fully installed. They have no dependency on that chain, so
// nothing but wall-clock habit put them after it.
function startIndependentLoads(base) {
  const pyFiles = Promise.all(PY_FILES.map((f) => fetch(base + 'py/' + f).then((r) => {
    if (!r.ok) throw new Error('cannot fetch py/' + f);
    return r.text();
  })));
  const manifest = fetch(base + 'models/manifest.json').then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const nlWasm = exists(base + 'engine/ilmlip_nl.wasm');
  importScripts(base + 'gpu.js', base + 'gpu_nl.js', base + 'gpu_features.js', base + 'gpu_features_kernels.js');
  const gpu = self.IlmlipGpu.detect().catch((e) => ({ok: false, reason: String(e && e.message || e)}));
  const engine = (async () => {
    const [apiOk, wasmOk] = await Promise.all([
      exists(base + 'engine/ilmlip_engine_api.js'), exists(base + 'engine/ilmlip_engine' + RS + '.wasm')]);
    if (!(apiOk && wasmOk)) return {ok: false};
    importScripts(base + 'engine/ilmlip_engine' + RS + '.js', base + 'engine/ilmlip_engine_api.js');
    const mt = typeof SharedArrayBuffer !== 'undefined' && self.crossOriginIsolated === true &&
      await exists(base + 'engine/ilmlip_engine_mt' + RS + '.wasm');
    return {ok: true, mtOk: mt};
  })();
  return {pyFiles, manifest, nlWasm, gpu, engine};
}

async function init(msg) {
  base = msg.base.endsWith('/') ? msg.base : msg.base + '/';
  const t0 = performance.now();
  const indep = startIndependentLoads(base);
  status('pyodide', 'Loading Pyodide', 0.05);
  importScripts(PYODIDE + 'pyodide.js');
  py = await loadPyodide({indexURL: PYODIDE});
  if (TEST) self.pgPy = py;
  py.setStdout({batched: (s) => logMsg(s)});
  py.setStderr({batched: (s) => logMsg(s, 'error')});
  status('packages', 'Loading numpy and scipy', 0.3);
  await py.loadPackage(['numpy', 'scipy', 'micropip']);
  status('packages', 'Installing ASE', 0.6);
  await py.runPythonAsync(`import micropip\nawait micropip.install('${ASE}', deps=False)`);
  status('packages', 'Loading the Python modules', 0.8);
  py.FS.mkdirTree('/pg/playground');
  py.FS.writeFile('/pg/playground/__init__.py', '');
  const pyTexts = await indep.pyFiles;
  PY_FILES.forEach((f, i) => py.FS.writeFile('/pg/playground/' + f, pyTexts[i]));
  py.runPython("import sys; sys.path.insert(0, '/pg')");
  R = py.pyimport('playground.runner');
  R.attach(py.pyimport('js'));
  const eng = await indep.engine;
  engineApi = eng.ok;
  if (engineApi) {
    status('engine', 'Loading the engine', 0.9);
    mtOk = !!eng.mtOk;
    const j = await indep.manifest;
    manifest = j && j.models;
    advanced = (j && j.advanced) || {};
  }
  demo = !manifest;
  if (engineApi && await indep.nlWasm) {
    try {
      importScripts(base + 'engine/ilmlip_nl.js', base + 'engine/ilmlip_nl_api.js');
      self.nl = await IlmlipNl.create({locateFile: (f) => base + 'engine/' + f});
    } catch (e) { self.nl = null; }
  }
  gpuInfo = await indep.gpu;
  status('ready', demo ? 'Ready (demo mode: EMT calculator, the ILMlip engine is not installed)' : 'Ready',
         1);
  return {demo, seconds: (performance.now() - t0) / 1000, ase: ASE, threads: mtOk && !demo,
    gpu: gpuInfo.ok && !demo ? {name: gpuInfo.name, vendor: gpuInfo.vendor, maxStorageBufferBindingSize: gpuInfo.maxStorageBufferBindingSize,
      maxBufferSize: gpuInfo.maxBufferSize} : null};
}

function models() {
  if (demo) return {demo: true, models: [{name: 'EMT', file: null, elements: ['H', 'C', 'N', 'O', 'Al', 'Ni', 'Cu', 'Pd', 'Ag', 'Pt', 'Au'],
    size: 'demo', family: 'ASE EMT (demo mode)', stress: true, notes: 'Effective medium theory stand-in; not an ILMlip model.'}]};
  return {demo: false, models: manifest, advanced};
}

const plain = (p) => { const v = p.toJs({dict_converter: Object.fromEntries}); p.destroy(); return v; };

let lastModel = null;
async function setModel(msg) {
  lastModel = msg;
  status('model', 'Loading model ' + msg.name, 0.5);
  let meta = null;
  if (!demo) {
    let bytes = msg.bytes, file = null;
    if (!bytes) {
      const entry = manifest.find((m) => m.name === msg.name);
      if (!entry) throw new Error('unknown model ' + msg.name);
      const variant = (entry.variants || []).find((v) => v.charge === msg.charge && v.spin === msg.spin);
      file = variant ? variant.file : entry.file;
      bytes = modelCache.get(file);
      if (!bytes) {
        const r = await fetch(base + 'models/' + file);
        if (!r.ok) throw new Error('cannot fetch model ' + file);
        bytes = new Uint8Array(await r.arrayBuffer());
      }
      modelCache.delete(file);
      modelCache.set(file, bytes);
      while (modelCache.size > 2) modelCache.delete(modelCache.keys().next().value);
    }
    meta = await makeEngine(bytes);
  }
  const avail = ((advanced[msg.name] || {}).variants || []).map((v) => [v.charge, v.spin]).concat([[0, 1]]);
  const mp = meta ? py.toPy(meta) : undefined, av = py.toPy(avail);
  let out;
  try { out = plain(R.set_model(mp, av)); } finally { if (mp) mp.destroy(); av.destroy(); }
  if (msg.charge != null) R.set_charge_spin(msg.charge, msg.spin == null ? 1 : msg.spin);
  if (meta) out.head = {stress: !!meta.stress, rcut: meta.rcut, n_params: meta.n_params, charge_spin: meta.charge_spin ?? null};
  status('ready', 'Model ' + msg.name, 1);
  return out;
}

function toBytes(spec) {
  if (spec.bytes) return spec.bytes instanceof Uint8Array ? spec.bytes : new Uint8Array(spec.bytes);
  return new TextEncoder().encode(spec.text);
}

const handlers = {
  init,
  models: async () => models(),
  // n = 0 automatic, 1 the single-thread engine, else that many; reports whether a threaded engine exists
  set_threads: async (msg) => {
    threads = Math.max(0, msg.n | 0);
    if (self.engine && variant() !== self.engineVariant) await setModel(lastModel);
    else if (self.engine) self.engine.setThreads(threads);
    return mtOk;
  },
  // GPU readout behind the selector; pgGpuOn and pgCompute are what the Python calculator calls
  set_compute: async (msg) => {
    gpuReset();
    planned.clear();
    gpu.want = msg.mode === 'gpu' && gpuInfo.ok && !demo;
    gpu.force = !!msg.force;                             // g=2 in the link: keep the GPU path whatever the timing (tests)
    if (!gpu.want) return {mode: 'cpu', note: ''};
    if (typeof WebAssembly.Suspending !== 'function') return {mode: 'cpu', note: NO_JSPI + ', using the CPU'};
    gpu.on = true;
    return {mode: 'gpu', note: 'GPU readout: the speed is checked during the first steps'};
  },
  set_model: setModel,
  // a PyTorch checkpoint to the engine file, in numpy
  convert_pt: async (msg) => {
    py.FS.writeFile('/tmp/own.pt', msg.bytes);
    const proxy = py.runPython("from playground import ptconvert\nptconvert.convert(open('/tmp/own.pt', 'rb').read())");
    const out = proxy.toJs();
    proxy.destroy();
    py.FS.unlink('/tmp/own.pt');
    return out;
  },
  structure: async (msg) => {
    let payload = msg.spec || {};
    if (msg.source === 'file') payload = {name: msg.name, bytes: toBytes(msg)};
    const pp = py.toPy(payload);
    try { return plain(R.structure(msg.source, pp, msg.role || 'main')); } finally { pp.destroy(); }
  },
  template: async (msg) => {
    const pp = py.toPy(msg.params || {});
    try { return R.template(msg.task, pp); } finally { pp.destroy(); }
  },
  export_script: async (msg) => R.export_script(msg.fmt, msg.code, msg.model ?? undefined, msg.charge ?? undefined, msg.spin ?? undefined, msg.start, msg.title, msg.image ?? undefined, msg.page ?? undefined),
  call: async (msg) => R.call(msg.fn, msg.args || []),
  run: async (msg) => {
    R.set_stop(false);
    gpu.runSteps = +(/\bdyn\.(?:irun|run)\(\s*(\d+)/.exec(msg.code) || [])[1] || 0;
    gpu.lastEnd = null;
    if (/ase\.vibrations|ase\.spectrum|matplotlib/.test(msg.code)) {
      status('packages', 'Loading matplotlib (needed by ase.vibrations, about 9 MB)', null);
      await py.loadPackage('matplotlib', {messageCallback: () => {}});
    }
    await py.loadPackagesFromImports(msg.code, {messageCallback: () => {}});
    status('run', 'Running', null);
    const v = plain(await R.run(msg.code));
    status('ready', 'Ready', 1);
    if (!v.ok) throw Object.assign(new Error(v.error), {missing: v.missing});
    return v;
  },
  export: async (msg) => {
    const proxy = R.export(msg.format);
    const bytes = proxy.toJs();
    proxy.destroy();
    return bytes;
  },
};

if (!pool) onmessage = async (ev) => {
  const msg = ev.data, id = msg.id;
  if (msg.type === 'stop') {
    if (R) R.set_stop(true);
    postMessage({type: 'result', id, ok: true});
    return;
  }
  if (msg.type === 'debug' && TEST) {
    try { postMessage({type: 'result', id, ok: true, value: JSON.stringify(await (0, eval)(msg.code))}); }
    catch (e) { postMessage({type: 'result', id, ok: false, error: String(e && e.message || e)}); }
    return;
  }
  const fn = handlers[msg.type];
  if (!fn) { postMessage({type: 'result', id, ok: false, error: 'unknown message type ' + msg.type}); return; }
  if (busy) { postMessage({type: 'result', id, ok: false, error: 'busy: a task is running'}); return; }
  busy = true;
  try {
    const value = await fn(msg);
    postMessage({type: 'result', id, ok: true, value}, value instanceof Uint8Array ? [value.buffer] : []);
  } catch (e) {
    const text = String(e && e.message || e).trim();
    if (text.includes('\n')) logMsg(text, 'error');
    postMessage({type: 'result', id, ok: false, error: text.split('\n').pop(), missing: e && e.missing});
  } finally { busy = false; }
};
