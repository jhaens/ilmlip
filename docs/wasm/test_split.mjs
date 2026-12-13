// The split call (features, external readout, finish) against compute() of the same engine.
//   python docs/wasm/dump_cases.py DIR
//   node docs/wasm/test_split.mjs DIR [BASE_ENGINE_DIR]
// The readout here is the float64 JS reference of gpu.js (the same MLP the WebGPU kernel runs). With
// BASE_ENGINE_DIR (an engine build from before the split) compute() must also match it bit for bit.
// ENGINE=mt tests the threaded build, THREADS=n sets its thread count (default 4).
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const assets = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'playground');
const mt = process.env.ENGINE === 'mt';
const file = (mt ? 'ilmlip_engine_mt' : 'ilmlip_engine') + '.js';
const IlmlipEngine = require(path.join(assets, 'engine', 'ilmlip_engine_api.js'));
require(path.join(assets, 'gpu.js'));
const {parseReadout, referenceJs} = globalThis.IlmlipGpu;

const dir = process.argv[2], baseDir = process.argv[3];
const cases = JSON.parse(fs.readFileSync(path.join(dir, 'cases.json')));
const read = (c, k, T) => { const b = fs.readFileSync(path.join(dir, `${c.name}.${k}.bin`)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const rel = (a, b) => { let d = 0, m = 0; for (let k = 0; k < a.length; k++) { d = Math.max(d, Math.abs(a[k] - b[k])); m = Math.max(m, Math.abs(b[k])); } return d / (m || 1); };
const same = (a, b) => a.length === b.length && a.every((v, k) => Object.is(v, b[k]));

const engines = {};
async function load(model, from) {
  const key = model + (from || '');
  if (!engines[key]) {
    const factory = require(path.join(from || path.join(assets, 'engine'), file));
    const bytes = fs.readFileSync(path.join(assets, 'models', `${model}.bin`));
    engines[key] = await IlmlipEngine.create(bytes, {factory});
    engines[key].setThreads(Number(process.env.THREADS || 4));
    engines[key].bytes = bytes;
  }
  return engines[key];
}

let worst = 0, bad = false;
console.log('case      n   bit-identical   energy rel   force rel   virial rel   hs rel');
for (const c of cases) {
  const eng = await load(c.model);
  const inp = {positions: read(c, 'pos', Float64Array), numbers: c.numbers,
    neighbors: {off: read(c, 'off', BigInt64Array), cj: read(c, 'cj', Int32Array), csh: read(c, 'csh', Float64Array), rev: read(c, 'rev', Int32Array)}};
  const ref = eng.compute(inp);
  let ident = 'n/a';
  if (baseDir) {
    const b = (await load(c.model, baseDir)).compute(inp);
    // the threaded virial is summed in a varying order, so it only has to agree to rounding there
    const vir = mt ? rel(b.virial, ref.virial) < 1e-12 : same(b.virial, ref.virial);
    ident = same(b.forces, ref.forces) && same(b.energyPerAtom, ref.energyPerAtom) && vir && b.energy === ref.energy ? 'yes' : 'NO';
    if (ident !== 'yes') bad = true;
  }
  const f = eng.features(inp);
  const ro = parseReadout(eng.bytes);
  const r = referenceJs(ro, f.x.slice(), f.species, f.n);
  const out = eng.finish(r.hs, r.gx);
  const dE = Math.abs(out.energy - ref.energy) / Math.abs(ref.energy), dF = rel(out.forces, ref.forces), dV = rel(out.virial, ref.virial);
  const dH = rel(out.energyPerAtom, ref.energyPerAtom);
  worst = Math.max(worst, dE, dF, dV);
  console.log(`${c.name.padEnd(9)} ${String(c.n).padStart(4)}   ${ident.padEnd(13)}   ${dE.toExponential(1)}   ${dF.toExponential(1)}   ${dV.toExponential(1)}   ${dH.toExponential(1)}`);
  // a second compute() after the split must not be disturbed by it
  if (!same(eng.compute(inp).forces, ref.forces)) { console.log('compute() changed after a split call'); bad = true; }
}
console.log(`worst relative deviation of the split path: ${worst.toExponential(2)}`);
process.exitCode = bad || worst > 1e-4 ? 1 : 0;
