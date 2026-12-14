// Playground showcase examples. Each build() returns extxyz text; md holds the task parameters.
// Order of preference: pb-nanoparticle, water-droplet; graphene is a spare.
const SYMBOL = { Pb: "Pb", C: "C", O: "O", H: "H" };

function extxyz(atoms, cell, pbc) {
  const [a, b, c] = cell;
  const head = `Lattice="${a} 0 0 0 ${b} 0 0 0 ${c}" Properties=species:S:1:pos:R:3 pbc="${pbc}"`;
  return [`${atoms.length}`, head, ...atoms.map(([s, x, y, z]) => `${SYMBOL[s]} ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)}`)].join("\n") + "\n";
}

// sphere of radius r (Angstrom) cut from an fcc crystal, in a cluster box with vacuum
function fccSphere(sym, a, r, vac = 10) {
  const n = Math.ceil(r / a) + 1, basis = [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], atoms = [];
  for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) for (let k = -n; k <= n; k++) for (const [u, v, w] of basis) {
    const x = (i + u) * a, y = (j + v) * a, z = (k + w) * a;
    if (x * x + y * y + z * z <= r * r + 1e-6) atoms.push([sym, x, y, z]);
  }
  const L = 2 * (r + vac);
  return extxyz(atoms.map(([s, x, y, z]) => [s, x + L / 2, y + L / 2, z + L / 2]), [L, L, L], "F F F");
}

// graphene sheet, nx x ny rectangular cells (4 atoms each), periodic in x and y
function graphene(nx, ny, cc = 1.42, vac = 12) {
  const ax = 3 * cc, ay = Math.sqrt(3) * cc, atoms = [];
  const b = [[0, 0], [cc / 2, ay / 2], [1.5 * cc, ay / 2], [2 * cc, 0]];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (const [x, y] of b) atoms.push(["C", i * ax + x, j * ay + y, vac / 2]);
  return extxyz(atoms, [nx * ax, ny * ay, vac], "T T F");
}

// water droplet: molecules on a 3.2 A grid inside a sphere, random orientations (seeded), as a free cluster
function waterDroplet(r = 9, d = 3.2, vac = 6) {
  let seed = 12345;
  const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const h = 0.9572, th = 104.52 * Math.PI / 360, mol = [[0, 0, 0], [h * Math.sin(th), h * Math.cos(th), 0], [-h * Math.sin(th), h * Math.cos(th), 0]];
  const atoms = [], n = Math.ceil(r / d);
  for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) for (let k = -n; k <= n; k++) {
    const c = [i * d, j * d, k * d];
    if (c[0] ** 2 + c[1] ** 2 + c[2] ** 2 > r * r) continue;
    const q = [0, 0, 0, 0].map(() => rnd() - 0.5 + 1e-9), nq = Math.hypot(...q), [w, x, y, z] = q.map((v) => v / nq);
    const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
    mol.forEach((p, a) => atoms.push([a ? "H" : "O", ...[0, 1, 2].map((m) => c[m] + R[m][0] * p[0] + R[m][1] * p[1] + R[m][2] * p[2])]));
  }
  const L = 2 * (r + vac);
  return extxyz(atoms.map(([s, x, y, z]) => [s, x + L / 2, y + L / 2, z + L / 2]), [L, L, L], "F F F");
}

// primitive fcc cell with one atom
function fccPrimitive(sym, a) {
  const h = a / 2, v = [[0, h, h], [h, 0, h], [h, h, 0]];
  return `1\nLattice="${v.flat().join(" ")}" Properties=species:S:1:pos:R:3 pbc="T T T"\n${sym} 0 0 0\n`;
}

// Al(100) slab, bottom two layers fixed, adatom near the hollow site
function al100Hop(a = 4.05, n = 3) {
  const d = a / Math.SQRT2, atoms = [];
  for (let k = 0; k < 3; k++) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    atoms.push(["Al", (i + (k % 2) / 2) * d, (j + (k % 2) / 2) * d, k * a / 2, k < 2 ? "F" : "T"]);
  }
  atoms.push(["Al", 0.8 * d, 0.5 * d, a + 1.8, "T"]);
  const head = `Lattice="${n * d} 0 0 0 ${n * d} 0 0 0 20" Properties=species:S:1:pos:R:3:move_mask:L:1 pbc="T T F"`;
  return [`${atoms.length}`, head, ...atoms.map(([s, x, y, z, m]) => `${s} ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${m}`)].join("\n") + "\n";
}

export const EXAMPLES = [
  {
    id: "pb-nanoparticle", title: "Melting lead nanoparticle", model: "OAM-XS-omat",
    caption: "A 3 nm lead nanoparticle is heated to 750 K, above the bulk melting point of 600 K. Watch the facets round off and the atoms lose their lattice sites.",
    build: () => fccSphere("Pb", 4.95, 15, 5),
    md: { ensemble: "bussi", temperature: 750, timestep: 5, steps: 400, every: 8 },
    view: { style: "ball-stick" },
  },
  {
    id: "water-droplet", title: "Water droplet", model: "OMOL-XS",
    caption: "A droplet of water molecules at 300 K: the hydrogen-bond network forms, breaks and reforms while the molecules tumble.",
    build: () => waterDroplet(),
    md: { ensemble: "bussi", timestep: 0.5, temperature: 300, steps: 400, every: 8 },
    view: { style: "ball-stick" },
  },
  {
    id: "graphene", title: "Rippling graphene", model: "OAM-XS-omat",
    caption: "A free-standing graphene sheet at 300 K. Look at it edge-on: it is never flat.",
    build: () => graphene(14, 8),
    md: { ensemble: "bussi", temperature: 300, timestep: 1, steps: 400, every: 8 },
    view: { style: "ball-stick" },
  },
  {
    id: "cu-phonons", title: "Phonons of copper", model: "OAM-XS-omat", task: "phonons",
    caption: "Phonon bands of fcc copper along the standard path, with the density of states. Acoustic branches start at zero at the zone centre.",
    build: () => fccPrimitive("Cu", 3.61),
    params: { relax: true, supercell: 4, delta: 0.01, mesh: 12 },
    view: { style: "ball-stick" },
  },
  {
    id: "al-elastic", title: "Elastic constants of aluminium", model: "OAM-XS-omat", task: "elastic",
    caption: "C11, C12 and C44 of fcc aluminium from the stress at small strains, with the bulk and shear moduli and the stability check.",
    build: () => fccPrimitive("Al", 4.05),
    params: { relax: true, strain: 0.5 },
    view: { style: "ball-stick" },
  },
  {
    id: "al-adatom-hop", title: "Adatom hop on Al(100)", model: "OAM-XS-omat", task: "saddle",
    caption: "An aluminium adatom between two hollow sites of Al(100). The dimer method climbs to the bridge-site saddle point, which has one imaginary mode along the hop.",
    build: () => al100Hop(),
    params: { displace: "27", displacement: 0.1, fmax: 0.02, steps: 300, check: true },
    view: { style: "ball-stick" },
  },
];
