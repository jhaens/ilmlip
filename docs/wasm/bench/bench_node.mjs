// Engine calls of several builds in alternation (a loaded machine drifts): min and median ms per call.
//   node bench_node.mjs CASES_DIR REPS CASE_SUBSTRING FILE ENGINE_DIR [ENGINE_DIR ...]
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const play = path.join(path.dirname(new URL(import.meta.url).pathname), '..', '..', 'assets', 'playground');
const IlmlipEngine = require(path.join(play, 'engine', 'ilmlip_engine_api.js'));
const [dir, reps, only, file, ...engs] = process.argv.slice(2);
const cases = JSON.parse(fs.readFileSync(path.join(dir, 'cases.json'))).filter((c) => c.name.includes(only));
const rd = (c, k, T) => { const b = fs.readFileSync(path.join(dir, `${c.name}.${k}.bin`)); return new T(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
for (const c of cases) {
  const es = [];
  for (const d of engs) es.push(await IlmlipEngine.create(fs.readFileSync(path.join(play, 'models', `${c.model}.bin`)), {factory: require(path.join(d, file + '.js'))}));
  const inp = {positions: rd(c, 'pos', Float64Array), numbers: c.numbers,
    neighbors: {off: rd(c, 'off', BigInt64Array), cj: rd(c, 'cj', Int32Array), csh: rd(c, 'csh', Float64Array), rev: rd(c, 'rev', Int32Array)}};
  es.forEach((e) => e.setThreads(Number(process.env.THREADS || 1)));
  const t = es.map(() => []);
  const st0 = es.map((e) => e.timers());
  let r = [];
  for (let k = 0; k < Number(reps) + 1; k++) es.forEach((e, a) => {
    const t0 = performance.now();
    r[a] = e.compute(inp);
    if (k) t[a].push(performance.now() - t0);
  });
  t.forEach((x, a) => { x.sort((p, q) => p - q); });
  const stage = es.map((e, a) => e.timers().map((v, k) => (v - st0[a][k]) / (Number(reps) + 1) * 1000));
  console.log(c.name.padEnd(22), t.map((x, a) => `${path.basename(engs[a])}: min ${x[0].toFixed(1)} med ${x[x.length >> 1].toFixed(1)}`).join(' | '), 'E equal', r.every((o) => o.energy === r[0].energy));
  console.log('   stages ms (filter+pre, mid, last, back, force, readout):', stage.map((x) => x.map((v) => v.toFixed(1)).join(' ')).join(' | '));
}
