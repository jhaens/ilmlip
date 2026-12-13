// Parity of the WebAssembly engine with the native C++ engine.
//   python docs/wasm/dump_reference.py REF_DIR      (native results and neighbour arrays)
//   node docs/wasm/test_parity.mjs REF_DIR
// ENGINE=mt tests the threaded build, THREADS=n sets its thread count (default 4).
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
const here = path.dirname(new URL(import.meta.url).pathname);
const assets = path.join(here, '..', 'assets', 'playground');
const mt = process.env.ENGINE === 'mt';
const rs = process.env.RS ? '_rs' : '';   // RS=1: the relaxed-SIMD build (needs Node >= 22)
const createEngine = require(path.join(assets, 'engine', (mt ? 'ilmlip_engine_mt' : 'ilmlip_engine') + rs + '.js'));
const IlmlipEngine = require(path.join(assets, 'engine', 'ilmlip_engine_api.js'));

export function readRef(dir, c) {
  const f = (k, T) => { const b = fs.readFileSync(path.join(dir, `${c.name}.${k}.bin`)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
  return {
    positions: f('pos', Float64Array), numbers: c.numbers, cell: c.cell.flat(), pbc: c.pbc,
    neighbors: {off: f('off', BigInt64Array), cj: f('cj', Int32Array), csh: f('csh', Float64Array), rev: f('rev', Int32Array)},
    ref: {forces: f('ref_forces', Float64Array), eAtom: f('ref_e_atom', Float64Array), virial: f('ref_virial', Float64Array)},
  };
}

export async function loadEngine(model, precision) {
  const bytes = fs.readFileSync(path.join(assets, 'models', `${model}.bin`));
  const engine = await IlmlipEngine.create(bytes, {factory: createEngine, precision});
  engine.setThreads(Number(process.env.THREADS || 4));
  return engine;
}

const maxabs = (a, b) => a.reduce((m, x, k) => Math.max(m, Math.abs(x - b[k])), 0);

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const dir = process.argv[2];
  const cases = JSON.parse(fs.readFileSync(path.join(dir, 'cases.json')));
  const engines = {};
  let worst = 0;
  console.log('case        n   pairs  |dE|/atom(eV)  max|dF| (eV/A)  max|F| (eV/A)  max|dVir| (eV)  max|Vir|');
  for (const c of cases.filter((c) => !c.name.startsWith('cu') || c.n === 32)) {
    engines[c.model] ??= await loadEngine(c.model);
    const r = readRef(dir, c);
    const o = engines[c.model].compute(r);
    const dE = Math.abs(o.energy - c.energy) / c.n;
    const dF = maxabs(o.forces, r.ref.forces), F = r.ref.forces.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
    const dV = maxabs(o.virial, r.ref.virial), V = r.ref.virial.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
    const pairs = o.nbPairs === c.nbonds ? '' : ` NBONDS ${o.nbPairs} != ${c.nbonds}`;
    console.log(`${c.name.padEnd(10)} ${String(c.n).padStart(4)} ${String(c.nc).padStart(7)}  ${dE.toExponential(2).padStart(11)}  ${dF.toExponential(2).padStart(13)}  ${F.toExponential(2).padStart(13)}  ${dV.toExponential(2).padStart(14)}  ${V.toExponential(2)}${pairs}`);
    worst = Math.max(worst, dF / F, dV / V);
  }
  console.log(`worst relative deviation (forces, virial): ${worst.toExponential(2)}`);
  process.exitCode = worst < 1e-3 ? 0 : 1;
}
