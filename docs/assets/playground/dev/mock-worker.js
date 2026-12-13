// Development stand-in for worker.js: same message protocol, fake data. Used only with ?mock=1.
const SYMBOLS = "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu".split(" ");
const Z = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));
const MODELS = [
  { name: "OMOL-XS", file: "models/OMOL-XS.bin", bytes: 574632, elements: ["H", "C", "N", "O", "F", "S", "Cl"], size: "XS", family: "OMOL", stress: false, notes: "molecules" },
  { name: "OAM-S-omat", file: "models/OAM-S-omat.bin", bytes: 1200000, elements: SYMBOLS.slice(1, 90), size: "S", family: "OMat24, sAlex and MPtrj", stress: true, notes: "" },
  { name: "OAM-XS-omat", file: "models/OAM-XS-omat.bin", bytes: 600000, elements: SYMBOLS.slice(1, 90), size: "XS", family: "OMat24, sAlex and MPtrj", stress: true, notes: "" },
  { name: "OMOL-S", file: "models/OMOL-S.bin", bytes: 1400000, elements: ["H", "C", "N", "O", "F", "S", "Cl"], size: "S", family: "OMol25", stress: false, notes: "molecules" },
];
const A = { Cu: 3.61, Al: 4.05, Au: 4.08, Ag: 4.09, Ni: 3.52, Pt: 3.92, Pd: 3.89, Fe: 2.87, Si: 5.43, C: 3.57, Ge: 5.66, W: 3.16 };
const MOL = {
  H2O: [["O", 0, 0, 0.119], ["H", 0, 0.763, -0.477], ["H", 0, -0.763, -0.477]],
  CH4: [["C", 0, 0, 0], ["H", 0.629, 0.629, 0.629], ["H", -0.629, -0.629, 0.629], ["H", -0.629, 0.629, -0.629], ["H", 0.629, -0.629, -0.629]],
  NH3: [["N", 0, 0, 0.116], ["H", 0, 0.94, -0.27], ["H", 0.81, -0.47, -0.27], ["H", -0.81, -0.47, -0.27]],
  H2: [["H", 0, 0, 0.37], ["H", 0, 0, -0.37]],
};
let atoms = null, finalAtoms = null, running = false, stopFlag = false, rng = 1, trajectory = [];
const rand = () => ((rng = (rng * 16807) % 2147483647) / 2147483647) - 0.5;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const post = (m, t) => postMessage(m, t || []);

function make(symbols, pos, cell, pbc) {
  return { symbols, pos, cell, pbc };
}
function formula(a) {
  const c = {};
  a.symbols.forEach((s) => (c[s] = (c[s] || 0) + 1));
  return Object.keys(c).sort().map((s) => s + (c[s] > 1 ? c[s] : "")).join("");
}
function info(a) {
  return { n: a.symbols.length, formula: formula(a), cell: Array.from(a.cell), pbc: a.pbc, elements: [...new Set(a.symbols)], frame: frameOf(a) };
}
function frameOf(a, props, withForces) {
  const n = a.symbols.length;
  const f = {
    numbers: Int32Array.from(a.symbols.map((s) => Z[s])), positions: Float64Array.from(a.pos), cell: Float64Array.from(a.cell), pbc: a.pbc, props: props || {},
  };
  if (withForces) { f.forces = Float64Array.from({ length: 3 * n }, () => rand() * 0.6); f.energy = -3.5 * n + rand(); }
  return f;
}
function bulk(args) {
  const name = args.name, el = (name.match(/[A-Z][a-z]?/g) || ["Cu"]);
  if (el.some((e) => !(e in Z))) throw new Error(`Unknown element in '${name}'`);
  const a = args.a || A[el[0]] || 4;
  const basis = args.crystalstructure === "bcc" ? [[0, 0, 0], [0.5, 0.5, 0.5]] : [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]];
  const [nx, ny, nz] = args.repeat || [1, 1, 1];
  const symbols = [], pos = [];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) for (const b of basis) {
    symbols.push(el[0]); pos.push((i + b[0]) * a, (j + b[1]) * a, (k + b[2]) * a);
  }
  return make(symbols, pos, [nx * a, 0, 0, 0, ny * a, 0, 0, 0, nz * a], [true, true, true]);
}
function molecule(args) {
  const m = MOL[args.name];
  if (!m) throw new Error(`Unknown molecule '${args.name}'. Mock knows ${Object.keys(MOL).join(", ")}.`);
  const L = 2 * (args.vacuum ?? 6) + 2, c = L / 2;
  return make(m.map((x) => x[0]), m.flatMap((x) => [x[1] + c, x[2] + c, x[3] + c]), [L, 0, 0, 0, L, 0, 0, 0, L], [false, false, false]);
}
function surface(args) {
  const a = args.a || A[args.symbol] || 4, d = a / Math.sqrt(2), [nx, ny, layers] = args.size, vac = 2 * args.vacuum;
  if (!(args.symbol in Z)) throw new Error(`Unknown element ${args.symbol}`);
  const symbols = [], pos = [];
  for (let l = 0; l < layers; l++) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    symbols.push(args.symbol); pos.push((i + (l % 3) / 3) * d, (j + (l % 3) / 3) * d, vac / 2 + l * a * 0.577);
  }
  const h = layers * a * 0.577 + vac;
  return make(symbols, pos, [nx * d, 0, 0, 0, ny * d, 0, 0, 0, h], [true, true, false]);
}
function parseXyz(text) {
  const lines = text.trim().split(/\r?\n/), n = parseInt(lines[0], 10);
  if (!(n > 0) || lines.length < n + 2) throw new Error("Could not read this as xyz: the first line must be the number of atoms.");
  const symbols = [], pos = [];
  for (let i = 0; i < n; i++) {
    const p = lines[i + 2].trim().split(/\s+/);
    if (!(p[0] in Z) || p.length < 4) throw new Error(`Bad atom line ${i + 3}: '${lines[i + 2]}'`);
    symbols.push(p[0]); pos.push(+p[1], +p[2], +p[3]);
  }
  let cell = null, pbc = [false, false, false];
  const m = lines[1].match(/Lattice="([^"]+)"/);
  if (m) { cell = m[1].split(/\s+/).map(Number); pbc = [true, true, true]; }
  if (!cell) { const mx = Math.max(...pos.map(Math.abs), 1) * 2 + 10; cell = [mx, 0, 0, 0, mx, 0, 0, 0, mx]; }
  return make(symbols, pos, cell, pbc);
}
function toXyz(a, ext) {
  const n = a.symbols.length;
  const head = ext ? `Lattice="${Array.from(a.cell).join(" ")}" Properties=species:S:1:pos:R:3 pbc="T T T"` : "mock";
  return `${n}\n${head}\n` + a.symbols.map((s, i) => `${s} ${a.pos[3 * i]} ${a.pos[3 * i + 1]} ${a.pos[3 * i + 2]}`).join("\n") + "\n";
}

const TEMPLATES = {
  single: (p) => `# Single point energy: https://docs.ase-lib.org/ase/calculators/calculators.html\natoms.calc = calc\nenergy = atoms.get_potential_energy()\nemit(atoms)\n`,
  relax: (p) => `# https://docs.ase-lib.org/ase/optimize.html\nfrom ase.optimize import ${p.optimizer}\natoms.calc = calc\nopt = ${p.optimizer}(atoms)\nfor _ in opt.irun(fmax=${p.fmax}, steps=${p.steps}):\n    emit(atoms)\n`,
  md: (p) => `# https://docs.ase-lib.org/ase/md.html\nsteps = ${p.steps}\ndyn = ${p.ensemble}(atoms, ${p.timestep} * units.fs, temperature_K=${p.temperature})\nfor _ in dyn.irun(steps):\n    emit(atoms)\n`,
  neb: (p) => `# https://docs.ase-lib.org/ase/neb.html\nsteps = ${p.steps}\nneb = NEB(images, climb=${p.climb ? "True" : "False"})\n`,
  vibrations: (p) => `# https://docs.ase-lib.org/ase/vibrations/vibrations.html\nvib = Vibrations(atoms, delta=${p.delta})\nvib.run()\n`,
  eos: (p) => `# https://docs.ase-lib.org/ase/eos.html\nsteps = ${p.npoints}\neos = EquationOfState(volumes, energies)\n`,
  script: () => `# atoms, calc, images and emit are defined\natoms.calc = calc\nprint(atoms.get_potential_energy())\n`,
};

async function doRun(code) {
  if (/RAISE_TEST/.test(code)) throw new Error('Traceback (most recent call last):\n  File "<exec>", line 3, in <module>\nValueError: this is a mock error');
  const steps = +(code.match(/steps\s*=\s*(\d+)/)?.[1] || code.match(/steps=(\d+)/)?.[1] || 60);
  running = true; stopFlag = false;
  trajectory = [];
  const md = /irun\(steps\)|dyn/.test(code), n = atoms.symbols.length;
  post({ type: "log", text: `mock run: ${steps} steps, ${n} atoms`, level: "info" });
  let e = -3.4 * n, t = 0;
  const base = Float64Array.from(atoms.pos);
  for (let s = 0; s <= steps; s++) {
    if (stopFlag) break;
    const a = { ...atoms, pos: Array.from(base, (v) => v + rand() * 0.08 * (md ? 1 : Math.exp(-s / 30))) };
    e = md ? -3.4 * n + 0.2 * rand() : e + (-3.5 * n - e) * 0.08;
    t = md ? 300 + 40 * rand() * 2 : 0;
    const fmax = md ? 0.4 + 0.1 * rand() : 1.2 * Math.exp(-s / 25);
    const fr = frameOf(a, { step: s, time_fs: s, temperature: t, epot: e, fmax }, true);
    fr.energy = e;
    const wall = (s + 1) * 0.04;
    if (md) { fr.time_ps = s * 0.001; fr.props.time_ps = s * 0.001; }
    fr.stats = { wall_s: wall, steps: s, ms_per_step: 40, atom_steps_per_s: n * 25 };
    trajectory.push(a);
    post({ type: "frame", frame: fr, stats: fr.stats, time_ps: fr.time_ps }, [fr.numbers.buffer, fr.positions.buffer, fr.cell.buffer, fr.forces.buffer]);
    const X = md ? s * 0.001 : s, XL = md ? "time (ps)" : "step";
    post({ type: "series", name: "epot", x: [X], y: [e], xlabel: XL });
    post({ type: "series", name: md ? "temperature" : "fmax", x: [X], y: [md ? t : fmax], xlabel: XL });
    post({ type: "status", stage: "run", text: `Step ${s} of ${steps}`, progress: s / steps });
    await sleep(25);
  }
  running = false;
  if (/Vibrations/.test(code)) { post({ type: "vibrations", result: VIB() }); return { ok: true }; }
  if (/EquationOfState/.test(code)) post({ type: "eos", result: EOS() });
  return { steps_done: trajectory.length - 1, final_energy: e, stopped: stopFlag };
}

const VIB = () => ({ zpe_eV: 0.563, n_rigid: 2, n_imaginary: 1, modes: Array.from({ length: 9 }, (_, k) => ({ index: k, cm1: k === 0 ? -85.2 : k < 3 ? 12.3 * k : 1500 + 700 * k, thz: (k < 3 ? 12.3 * k : 1500 + 700 * k) * 0.02998, imaginary: k === 0, rigid: k === 1 || k === 2 })),
  dos: { x_cm1: Array.from({ length: 120 }, (_, i) => i * 40), y_cm1: Array.from({ length: 120 }, (_, i) => Math.exp(-((i * 40 - 1600) ** 2) / 4e4) + Math.exp(-((i * 40 - 3500) ** 2) / 1e5)) } });
const EOS = () => {
  const n = atoms.symbols.length, v0 = 11.8 * n, v = Array.from({ length: 7 }, (_, i) => (v0 / n) * (0.95 + 0.0167 * i)), f = (x) => -3.5 + 0.9 * ((x / (v0 / n)) - 1) ** 2;
  return { eos: "birchmurnaghan", n_atoms: n, v, e: v.map(f), curve: { v: v.map((x) => x), e: v.map(f) }, rms: 0.0004, v0, v0_atom: v0 / n, e0: -3.5 * n, e0_atom: -3.5, B_GPa: 140, B_eV: 0.87, scale: 1, pressure_GPa: null, notes: [] };
};
const modeFrames = () => Array.from({ length: 16 }, (_, k) => frameOf({ ...atoms, pos: atoms.pos.map((v, i) => v + 0.15 * Math.sin((2 * Math.PI * k) / 16) * (i % 3 === 2 ? 1 : 0)) }, { step: k }));

onmessage = async ({ data: m }) => {
  const reply = (value) => post({ type: "result", id: m.id, ok: true, value });
  const fail = (e) => post({ type: "result", id: m.id, ok: false, error: String(e.message || e) });
  try {
    switch (m.type) {
      case "init":
        for (const [i, text] of ["Loading Python", "Loading numpy and ASE", "Loading the engine"].entries()) {
          post({ type: "status", stage: ["pyodide", "packages", "engine"][i], text, progress: (i + 1) / 4, demo: false });
          await sleep(150);
        }
        post({ type: "status", stage: "ready", text: "Ready", progress: 1, demo: false });
        return reply({ demo: false, seconds: 0.5, ase: "mock", threads: true, gpu: { name: "Mock adapter" } });
      case "set_threads": return reply(true);
      case "set_compute": return reply({ mode: "cpu", note: m.mode === "gpu" ? "GPU kernels are not connected to the engine yet; running on the CPU" : "" });
      case "models": return reply({ demo: false, models: MODELS, advanced: {} });
      case "set_model": await sleep(100); if (!MODELS.some((x) => x.name === m.name)) throw new Error("Unknown model"); return reply({ species: MODELS.find((x) => x.name === m.name).elements.map((e) => Z[e]) });
      case "structure": {
        let a;
        if (m.source === "file") {
          if (m.name.endsWith(".cif") || m.name.endsWith(".json")) throw new Error(`The mock reads xyz only, not ${m.name}`);
          a = parseXyz(m.text ?? new TextDecoder().decode(m.bytes));
          if (m.role === "final") { finalAtoms = a; return reply(true); }
        } else {
          const { kind, args } = m.spec;
          if (kind === "bulk") a = bulk(args);
          else if (kind === "molecule") a = molecule(args);
          else if (kind === "surface") a = surface(args);
          else if (kind === "smiles") { if (!args.lookup) throw new Error("lookup needed: press Look up"); a = molecule({ name: "H2O", vacuum: args.vacuum }); }
          else if (!atoms) throw new Error("No structure to edit");
          else if (kind === "vacancy") { a = { ...atoms, symbols: atoms.symbols.filter((_, i) => i !== args.index), pos: atoms.pos.filter((_, i) => Math.floor(i / 3) !== args.index) }; }
          else if (kind === "rattle") a = { ...atoms, pos: atoms.pos.map((v) => v + rand() * 2 * args.stdev) };
          else if (kind === "repeat") { const b = { ...atoms }; const [nx, ny, nz] = args.repeat; const sy = [], po = []; const c = atoms.cell; for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) atoms.symbols.forEach((s, q) => { sy.push(s); po.push(atoms.pos[3 * q] + i * c[0], atoms.pos[3 * q + 1] + j * c[4], atoms.pos[3 * q + 2] + k * c[8]); }); a = make(sy, po, [c[0] * nx, 0, 0, 0, c[4] * ny, 0, 0, 0, c[8] * nz], atoms.pbc); }
          else throw new Error(`Unknown preset ${kind}`);
        }
        atoms = a; trajectory = [a];
        return reply(info(a));
      }
      case "call": if (m.fn === "vib_frames") return reply(modeFrames()); if (m.fn === "set_charge_spin") { if (m.args[1] > 1) throw new Error("This browser copy is exported for charge 0 and multiplicity 1 only"); return reply({ charge: m.args[0], spin: m.args[1], electrons: 10, takes_charge_spin: true }); } throw new Error("unknown call");
      case "template": return reply(TEMPLATES[m.task](m.params));
      case "run": return reply(await doRun(m.code));
      case "stop": stopFlag = true; return;
      case "export": {
        const list = trajectory.length ? trajectory : [atoms];
        const ext = m.format === "extxyz" || m.format === "traj";
        const text = (m.format === "xyz" || ext ? list.map((a) => toXyz(a, ext)).join("") : `# mock ${m.format}\n` + toXyz(atoms, false));
        return reply(new TextEncoder().encode(text));
      }
      default: throw new Error(`Unknown message ${m.type}`);
    }
  } catch (e) { running = false; fail(e); }
};
