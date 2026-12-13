// ms per engine call (neighbour arrays prepared, copies in and out included), WebAssembly build.
//   node docs/wasm/bench.mjs REF_DIR [f32|f64]     (REF_DIR from dump_reference.py)
//   ENGINE=mt THREADS=n node docs/wasm/bench.mjs ...  the threaded build
import fs from 'node:fs';
import path from 'node:path';
import {readRef, loadEngine} from './test_parity.mjs';

const dir = process.argv[2], precision = process.argv[3] || 'f32';
const cases = JSON.parse(fs.readFileSync(path.join(dir, 'cases.json'))).filter((c) => c.model === 'OAM-S-omat');
const engine = await loadEngine('OAM-S-omat', precision);
console.log(`WebAssembly${process.env.ENGINE === 'mt' ? ` x${process.env.THREADS || 4}` : ''}, ${precision}, ${process.version}`);
console.log('case     atoms  pairs   ms/call   atom-steps/s');
for (const c of cases) {
  const r = readRef(dir, c);
  for (let k = 0; k < 3; k++) engine.compute(r);
  const calls = [];
  const t0 = performance.now();
  while (performance.now() - t0 < 3000 || calls.length < 5) {
    const t = performance.now();
    engine.compute(r);
    calls.push(performance.now() - t);
  }
  calls.sort((a, b) => a - b);
  const ms = calls[calls.length >> 1];
  console.log(`${c.name.padEnd(8)} ${String(c.n).padStart(5)} ${String(c.nc).padStart(6)} ${ms.toFixed(2).padStart(9)} ${Math.round(c.n / ms * 1000).toString().padStart(13)}`);
}
