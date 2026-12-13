// node tests/nl_wasm.js cases.json out.json: neighbour lists of docs/wasm/neighbours.cpp for the cases
const fs = require('fs'), path = require('path');
const dir = path.join(__dirname, '../docs/assets/playground/engine/');
global.self = global;
global.createNl = require(dir + 'ilmlip_nl.js');
const Nl = require(dir + 'ilmlip_nl_api.js');
(async () => {
  const nl = await Nl.create({factory: global.createNl});
  const out = JSON.parse(fs.readFileSync(process.argv[2])).map((c) => {
    nl.build({positions: Float64Array.from(c.pos), cell: Float64Array.from(c.cell), pbc: Int32Array.from(c.pbc),
      species: Int32Array.from(c.mu), rc: c.rc && Float64Array.from(c.rc), nsp: c.nsp, reach: c.reach, skin: c.skin});
    const v = nl.views();
    return {off: Array.from(v.off), cj: Array.from(v.cj), rev: Array.from(v.rev), csh: Array.from(v.csh)};
  });
  fs.writeFileSync(process.argv[3], JSON.stringify(out));
})();
