// Page logic: drives worker.js and viewer.js; ?mock=1 uses the stand-in worker in dev/.
(() => {
  document.documentElement.classList.add("js");
  document.documentElement.classList.add("pg-app");
  document.body.classList.add("pg-app");
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const base = new URL("assets/playground/", location.href);
  const V = document.currentScript?.src ? new URL(document.currentScript.src).search : "";      // set by build_site.py
  const mock = new URLSearchParams(location.search).get("mock") === "1";
  const URLS = { worker: new URL((mock ? "dev/mock-worker.js" : "worker.js") + V, base), viewer: new URL("viewer.js" + V, base) };
  const ASE = "https://docs.ase-lib.org/ase/";
  const SYMBOLS = "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split(" ");
  const Z = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));
  const sym = (e) => (typeof e === "number" ? SYMBOLS[e] : e);
  const UNITS = { energy: "eV", epot: "eV", ekin: "eV", etot: "eV", temperature: "K", fmax: "eV/Å", volume: "Å³", pressure: "GPa", pressure_GPa: "GPa", time_fs: "fs", time_ps: "ps", neb: "eV" };
  const LABELS = { energy: "Energy", epot: "Potential energy", ekin: "Kinetic energy", etot: "Total energy", temperature: "Temperature", fmax: "Max force", volume: "Volume", pressure: "Pressure", pressure_GPa: "Pressure", step: "Step", time_fs: "Time", time_ps: "Time", neb: "Band energy" };
  const viewCap = (n) => Math.min(10000, Math.max(2, Math.floor(2e6 / n)));
  const NO_PLOT = new Set(["fmax", "ekin"]);
  const S = { worker: null, viewer: null, models: [], model: null, species: null, struct: null, task: "md", params: {}, dirty: false, running: false,
    nframes: 0, follow: true, last: null, plots: {}, queue: [], ready: false, pending: new Map(), seq: 0, hashTimer: 0, hashSeq: 0,
    fsteps: [], isTime: false, stats: null, t0: 0, runTask: null, charge: 0, spin: 1, initial: null, buildSpec: null, bseq: 0, needLookup: false, buildPending: false, vib: null, csSeq: 0, csPending: null, results: {}, csv: {}, advanced: {}, advLoaded: null, advBusy: false };
  const scheme = matchMedia("(prefers-color-scheme: dark)");

  const num = (key, label, def, min, max, step, help, extra) => ({ key, label, type: "number", def, min, max, step, help, ...extra });
  const sel = (key, label, def, options) => ({ key, label, type: "select", def, options });
  const chk = (key, label, def, help) => ({ key, label, type: "check", def, help });
  const trio = (key, label, def, min, max) => ({ key, label, type: "trio", def, min, max });
  const txt = (key, label, def, list, help, check) => ({ key, label, type: "text", def, list, help, check });

  const natural = { fcc: "Al Cu Ag Au Ni Pd Pt Rh Ir Pb", bcc: "Fe W Mo Cr V Nb Ta Na K Li", hcp: "Ti Zn Mg Co Zr Ru Cd Re Os Be", diamond: "Si Ge C" };
  const LATTICE = Object.fromEntries(Object.entries(natural).flatMap(([k, v]) => v.split(" ").map((e) => [e, k])));
  const COMPOUND = { NaCl: ["rocksalt", 5.64], MgO: ["rocksalt", 4.21], LiF: ["rocksalt", 4.03], KCl: ["rocksalt", 6.29], GaAs: ["zincblende", 5.653], ZnS: ["zincblende", 5.41], SiC: ["zincblende", 4.36], GaN: ["wurtzite", 3.19], ZnO: ["wurtzite", 3.25] };
  const checkSymbol = (v) => (v in Z && Z[v] > 0 ? "" : "Not an element symbol");
  const LOOKUP_HINT = "Needs a network connection: the 3D structure is built by PubChem (3D conformer by SMILES or name), with NCI CACTUS as a fallback.";
  const checkFormula = (v) => (/^([A-Z][a-z]?\d*)+$/.test(v) && (v.match(/[A-Z][a-z]?/g) || []).every((e) => e in Z) ? "" : "Not a chemical formula");

  const checkQuery = (v) => (v.includes("-") ? (v.split("-").every((e) => !checkSymbol(e)) ? "" : "Write elements as Li-P-S") : checkFormula(v));
  // presets that wait for their button; EDIT ones change the loaded structure
  const EDIT = new Set(["slab", "substitute", "vacancy"]);
  const ACTION = { smiles: "Generate 3D", database: "Search", slab: "Apply", substitute: "Apply" };

  const ADSORBATE = txt("adsorbate", "Molecule (SMILES)", "", ["O", "[C-]#[O+]", "O=C=O", "CCO"], "Optional: one molecule on the top surface. PubChem or NCI builds its 3D structure (network).");

  const BUILD = {
    database: { label: "Database search", fields: [
      txt("query", "Formula or elements", "Fe-O", ["Fe-O", "TiO2", "SiO2", "LiFePO4", "Li-P-S"], "A formula, or elements joined by hyphens for all their compounds.", checkQuery),
      sel("db", "Database", "alex-pbe", Object.entries(window.ilmlipDb.SOURCES).map(([k, s]) => [k, s.label])),
      trio("repeat", "Repeat", [1, 1, 1], 1, 12)] },
    smiles: { label: "SMILES", fields: [
      txt("smiles", "SMILES", "CCO", ["CCO", "c1ccccc1", "CC(=O)O", "O=C=O"], LOOKUP_HINT, (v) => (v ? "" : "Enter a SMILES string")),
      num("vacuum", "Vacuum (Å, each side)", 6, 2, 30, 0.5)] },
    bulk: { label: "Bulk crystal", fields: [
      txt("name", "Element or formula", "Cu", ["Al", "Au", "Ag", "Cu", "Fe", "Ni", "Pt", "Si", "C", "Ge", "Mg", "Ti", "W", ...Object.keys(COMPOUND)], "Compounds need the lattice constant", checkFormula),
      sel("crystalstructure", "Structure", "fcc", ["fcc", "bcc", "hcp", "diamond", "sc", "rocksalt", "zincblende", "wurtzite", "cesiumchloride"]),
      num("a", "Lattice constant (Å)", "", 1, 20, 0.01, "ASE reference value, edit to change; empty: estimated", { optional: true }),
      chk("cubic", "Cubic cell", true),
      trio("repeat", "Repeat", [2, 2, 2], 1, 12)] },
    surface: { label: "Surface slab", fields: [
      txt("name", "Element", "Cu", ["Al", "Au", "Ag", "Cu", "Ni", "Pt", "Pd", "Rh", "Fe", "W", "Ti", "Mg", "Si"], "", checkSymbol),
      sel("crystalstructure", "Structure", "fcc", ["fcc", "bcc", "hcp", "diamond"]),
      trio("miller", "Miller indices", [1, 1, 1], -6, 6),
      num("layers", "Layers", 4, 1, 12, 1),
      trio("size", "In-plane repeat (x, y)", [4, 4], 1, 12),
      num("vacuum", "Vacuum (Å, each side)", 10, 1, 30, 0.5),
      num("a", "Lattice constant (Å)", "", 1, 20, 0.01, "ASE reference value, edit to change; empty: estimated", { optional: true }),
      ADSORBATE] },
    slab: { label: "Cut slab from structure", fields: [
      trio("miller", "Miller indices", [1, 1, 1], -6, 6),
      num("layers", "Layers (cell repeats)", 2, 1, 12, 1),
      trio("size", "In-plane repeat (x, y)", [1, 1], 1, 12),
      num("vacuum", "Vacuum (Å, each side)", 8, 1, 30, 0.5),
      ADSORBATE] },
    substitute: { label: "Random substitution", fields: [
      txt("element", "Replace element", "Ti", [], "", checkSymbol),
      txt("symbol", "With", "Zr", [], "Empty: random vacancies (the chosen atoms are removed)", (v) => (v ? checkSymbol(v) : "")),
      num("percent", "Fraction (%)", 25, 1, 100, 1),
      num("seed", "Random seed", 0, 0, 9999, 1)] },
  };

  const MD_ENS = [["nve", "NVE, Velocity Verlet"], ["bussi", "NVT, Bussi"], ["langevin", "NVT, Langevin"], ["nvt", "NVT, Nosé-Hoover chain"], ["npt", "NPT, isotropic MTK"], ["mtk", "NPT, MTK, full cell"]];
  const MD_SHOW = { nve: [], bussi: ["tdamp"], langevin: ["friction"], nvt: ["tdamp"], npt: ["tdamp", "pressure", "pdamp"], mtk: ["tdamp", "pressure", "pdamp"] };
  const EOS_FITS = [["birchmurnaghan", "Birch-Murnaghan"], ["sj", "Stabilized jellium"], ["vinet", "Vinet"], ["murnaghan", "Murnaghan"], ["birch", "Birch"], ["pouriertarantola", "Pourier-Tarantola"]];
  const TASKS = {
    single: { label: "Single point", text: "Energy, forces and stress of this structure. See ",
      docs: [["ASE calculators", ASE + "calculators/calculators.html"]], fields: [] },
    relax: { label: "Relax", text: "Move the atoms, and optionally the cell, to a local minimum. See ",
      docs: [["ASE optimizers", ASE + "optimize.html"]],
      fields: [sel("optimizer", "Optimizer", "BFGS", ["BFGS", "LBFGS", "FIRE"]), num("fmax", "fmax (eV/Å)", 0.05, 0.001, 5, 0.005),
        num("steps", "Max steps", 200, 1, 5000, 1), chk("cell", "Relax the cell", false, "Needs a model with stress")] },
    md: { label: "Molecular dynamics", text: "Time evolution at fixed energy or temperature. See ",
      docs: [["ASE MD", ASE + "md.html"], ["our MD guide", "guide-md.html"]],
      fields: [sel("ensemble", "Ensemble", "bussi", MD_ENS), num("temperature", "Temperature (K)", 300, 1, 5000, 10, "Target and initial temperature"),
        num("tdamp", "Thermostat time (fs)", 100, 1, 100000, 10), num("friction", "Friction (1/fs)", 0.01, 0.0001, 1, 0.005),
        num("pressure", "Pressure (bar)", 1, -1e5, 1e6, 1), num("pdamp", "Barostat time (fs)", 1000, 10, 1000000, 100),
        num("timestep", "Time step (fs)", 1, 0.1, 5, 0.1), num("steps", "Steps", 200, 1, 200000, 10),
        num("every", "Log interval (steps)", 4, 1, 1000, 1), chk("thermalize", "Draw initial velocities", true, "Off: continue with the velocities the structure has")] },
    neb: { label: "NEB", text: "Minimum energy path from this structure to a final one. See ",
      docs: [["ASE NEB", ASE + "neb.html"], ["our NEB guide", "guide-neb.html"]],
      fields: [{ key: "final", label: "Final structure", type: "file" }, num("n_images", "Images", 5, 3, 48, 1), num("fmax", "fmax (eV/Å)", 0.05, 0.005, 5, 0.005),
        num("steps", "Max steps", 100, 1, 2000, 1), chk("climb", "Climbing image", true), chk("relax_ends", "Relax both end points first", true)] },
    saddle: { label: "Saddle point (P-RFO)", text: "Climbs from this structure to a first-order saddle point, the transition state: uphill along one Hessian mode, downhill along all others. Start close to it. See ",
      docs: [["Baker's P-RFO", "https://doi.org/10.1002/jcc.540070402"]],
      fields: [{ key: "direction", label: "Direction (optional)", type: "direction", def: "" }, num("fmax", "fmax (eV/Å)", 0.02, 0.0001, 10, 0.005), num("steps", "Max steps", 100, 1, 5000, 1),
        num("trust", "Largest step (Å)", 0.2, 0.01, 1, 0.05), num("recompute", "New Hessian every (steps)", 20, 1, 5000, 1, "In between it is updated from the forces"),
        chk("check", "Check the curvature afterwards", true, "One more finite-difference Hessian")] },
    vibrations: { label: "Vibrations", text: "Normal modes from central differences of the forces (6 N force calls). Without relaxing first, imaginary modes appear. See ",
      docs: [["ASE vibrations", ASE + "vibrations/vibrations.html"]], fields: [chk("relax", "Relax the structure first (recommended)", true, "BFGS to fmax 0.01 eV/Å, the cell stays fixed"), num("delta", "Displacement (Å)", 0.005, 0.001, 0.1, 0.001, "The error in the frequencies grows as the square of this")] },
    phonons: { label: "Phonons", text: "Band structure and density of states from finite displacements in a supercell (6 force calls per atom of the cell). See ",
      docs: [["ASE phonons", ASE + "phonons.html"]], fields: [chk("primitive", "Reduce to the primitive cell first", true, "Folds out repeated cells, so supercells show only their true branches"), chk("relax", "Relax the structure and cell first (recommended)", true, "Needs a model with stress"), num("supercell", "Supercell (n × n × n)", 3, 1, 8, 1, "Along every periodic direction"),
        num("delta", "Displacement (Å)", 0.01, 0.001, 0.1, 0.001), num("mesh", "q-mesh for the DOS", 12, 4, 30, 1), num("sigma", "DOS broadening (THz)", 0.1, 0.01, 5, 0.05), num("points", "Band path points", 150, 20, 1000, 10)] },
    elastic: { label: "Elastic constants", text: "The 6 × 6 stiffness matrix from the stress at small strains (12 stress calls), with bulk and shear moduli and the stability check. Needs a model with stress. See ",
      docs: [["ASE stress and strain", ASE + "atoms.html#ase.Atoms.get_stress"]], fields: [chk("relax", "Relax the structure and cell first (recommended)", true), num("strain", "Strain (%)", 0.5, 0.01, 5, 0.1)] },
    adsorption: { label: "Adsorption energy", text: "Relaxes the slab with its molecule, the clean slab and the molecule alone with the same settings. Drag the molecule to try another site or orientation. See ",
      docs: [["ASE optimizers", ASE + "optimize.html"]],
      fields: [sel("optimizer", "Optimizer", "BFGS", ["BFGS", "LBFGS", "FIRE"]), num("fmax", "fmax (eV/Å)", 0.05, 0.001, 5, 0.005), num("steps", "Max steps", 200, 1, 5000, 1)] },
    eos: { label: "Equation of state", text: "Energy against volume and a fit. See ",
      docs: [["ASE EOS", ASE + "eos.html"]], fields: [num("points", "Points", 7, 3, 15, 1), num("strain", "Strain (%)", 5, 0.5, 20, 0.5), sel("eos", "Fit", "birchmurnaghan", EOS_FITS)] },
    script: { label: "Script", text: "Your own ASE code. The names atoms, calc, images and emit exist. See ",
      docs: [["the ASE documentation", "https://docs.ase-lib.org/"]], fields: [] },
  };
  const PLOT_TASKS = new Set(["md", "relax", "neb", "saddle", "adsorption", "script"]);

  function defaults(fields) { return Object.fromEntries(fields.map((f) => [f.key, f.def])); }
  S.params = Object.fromEntries(Object.entries(TASKS).map(([k, t]) => [k, defaults(t.fields)]));
  S.buildKind = "bulk";
  S.buildVals = Object.fromEntries(Object.entries(BUILD).map(([k, b]) => [k, defaults(b.fields)]));
  S.pre = {};
  for (const k of ["surface", "bulk"]) { S.buildVals[k].a = REFERENCE.Cu[1]; S.pre[k] = { a: REFERENCE.Cu[1] }; }
  S.finalFile = null;
  let uid = 0;

  // Values from a shared link: only known keys, right types, inside the field's range
  function sanitize(fields, src, dst) {
    if (!src || typeof src !== "object" || Array.isArray(src)) return;
    const fin = (v, f) => typeof v === "number" && Number.isFinite(v) && v >= f.min && v <= f.max && (f.step !== 1 || Number.isInteger(v));
    for (const f of fields) {
      if (!Object.hasOwn(src, f.key)) continue;
      const v = src[f.key];
      if (f.type === "select") { if (f.options.some((o) => (Array.isArray(o) ? o[0] : o) === v)) dst[f.key] = v; }
      else if (f.type === "check") { if (typeof v === "boolean") dst[f.key] = v; }
      else if (f.type === "text") { if (typeof v === "string" && v.length <= 200 && !(f.check && f.check(v))) dst[f.key] = v; }
      else if (f.type === "trio") { if (Array.isArray(v) && v.length >= f.def.length && v.slice(0, f.def.length).every((x) => fin(x, { ...f, step: 1 }))) dst[f.key] = v.slice(0, f.def.length); }
      else if (f.type === "number") { if (f.optional && v === "") dst[f.key] = ""; else if (fin(v, f)) dst[f.key] = v; }
    }
  }

  // buttons to drag atoms in the viewer: the NEB end point, or the direction of the saddle search
  const dragRow = `<div class="row" id="final-row"><button type="button" class="btn" id="final-set">Set in viewer</button><button type="button" class="btn" id="final-use">Use</button><button type="button" class="btn" id="final-cancel">Cancel</button></div><small class="note" id="final-note" role="status"></small>`;
  // A field is invalid while its text is out of range; the stored value keeps the last valid one.
  function renderFields(box, fields, vals, onchange) {
    box.replaceChildren();
    box._bad = new Set();
    const mark = (row, input, key, msg) => {
      input.classList.toggle("invalid", !!msg);
      input.setAttribute("aria-invalid", msg ? "true" : "false");
      let m = row.querySelector(".msg");
      if (msg) { if (!m) { m = document.createElement("small"); m.className = "msg"; row.append(m); } m.textContent = msg; } else m?.remove();
      if (msg) box._bad.add(key); else box._bad.delete(key);
    };
    const range = (f, v) => (v < f.min || v > f.max ? `Between ${f.min} and ${f.max}` : f.step === 1 && !Number.isInteger(v) ? "A whole number" : "");
    for (const f of fields) {
      const id = `f${++uid}`;
      const row = document.createElement("div");
      row.className = "fld";
      row.dataset.key = f.key;
      const label = `<label for="${id}">${esc(f.label)}</label>`;
      if (f.type === "select") {
        const opts = f.options.map((o) => (Array.isArray(o) ? o : [o, o])).map(([v, l]) => `<option value="${esc(v)}"${vals[f.key] === v ? " selected" : ""}>${esc(l)}</option>`).join("");
        row.innerHTML = `${label}<select id="${id}">${opts}</select>`;
        row.querySelector("select").onchange = (e) => { vals[f.key] = e.target.value; onchange(f.key); };
      } else if (f.type === "check") {
        row.innerHTML = `${label}<input type="checkbox" id="${id}"${vals[f.key] ? " checked" : ""}>`;
        row.querySelector("input").onchange = (e) => { vals[f.key] = e.target.checked; onchange(f.key); };
      } else if (f.type === "text") {
        const dl = `<datalist id="${id}-l">${f.list.map((o) => `<option value="${esc(o)}">`).join("")}</datalist>`;
        row.innerHTML = `${label}<input type="text" id="${id}" value="${esc(vals[f.key])}" autocomplete="off" spellcheck="false" list="${id}-l">${dl}`;
        const input = row.querySelector("input");
        input.oninput = () => {
          const v = input.value.trim(), msg = f.check ? f.check(v) : "";
          mark(row, input, f.key, msg);
          if (!msg) vals[f.key] = v;
          onchange(f.key);
        };
        if (f.check && f.check(vals[f.key])) mark(row, input, f.key, f.check(vals[f.key]));
      } else if (f.type === "trio") {
        const ins = vals[f.key].map((v, i) => `<input type="number" aria-label="${esc(f.label)} ${"xyz"[i]}" value="${esc(v)}" min="${f.min}" max="${f.max}" step="1">`).join("");
        row.innerHTML = `<span id="${id}" class="lab">${esc(f.label)}</span><div class="trio" role="group" aria-labelledby="${id}">${ins}</div>`;
        row.querySelectorAll("input").forEach((el, i) => {
          el.oninput = () => {
            const v = Number(el.value), msg = el.value === "" ? "Enter a number" : range({ ...f, step: 1 }, v);
            mark(row, el, `${f.key}${i}`, msg);
            if (!msg) vals[f.key][i] = v;
            onchange(f.key);
          };
          el.onblur = () => { el.value = vals[f.key][i]; mark(row, el, `${f.key}${i}`, ""); };
        });
      } else if (f.type === "direction") {
        row.innerHTML = label + dragRow;
      } else if (f.type === "file") {
        row.innerHTML = `${label}<span><input type="file" id="${id}"></span>`;
        row.querySelector("input").onchange = async (e) => { const file = e.target.files[0]; S.finalFile = file ? { name: file.name, bytes: await file.arrayBuffer() } : null; finalUi(); onchange(f.key); };
        row.insertAdjacentHTML("beforeend", dragRow);
      } else {
        row.innerHTML = `${label}<input type="number" id="${id}" value="${esc(vals[f.key])}" min="${f.min}" max="${f.max}" step="${f.step}">`;
        const input = row.querySelector("input");
        input.oninput = () => {
          if (input.value === "" && f.optional) { vals[f.key] = ""; mark(row, input, f.key, ""); onchange(f.key); return; }
          const v = Number(input.value), msg = input.value === "" ? "Enter a number" : range(f, v);
          mark(row, input, f.key, msg);
          if (!msg) vals[f.key] = v;
          onchange(f.key);
        };
        input.onblur = () => { input.value = vals[f.key]; mark(row, input, f.key, ""); refreshButtons(); };
      }
      if (f.help) row.insertAdjacentHTML("beforeend", `<small>${esc(f.help)}</small>`);
      box.append(row);
    }
  }

  // the worker serves one request at a time: requests wait for the previous one
  let chain = Promise.resolve(), epoch = 0;
  const restartError = () => Object.assign(new Error("Stopped (the run was restarted)"), { restart: true });
  function call(type, payload = {}, transfer = []) {
    const born = epoch;
    const send = () => born !== epoch ? Promise.reject(restartError()) : new Promise((res, rej) => {
      const id = ++S.seq;
      S.pending.set(id, { res, rej, type });
      S.worker.postMessage({ id, type, ...payload }, transfer);
    });
    if (type === "stop") return send();
    const p = chain.then(send);
    chain = p.catch(() => {});
    return p;
  }

  function human(err) {
    const text = String(err?.message ?? err ?? "Unknown error").trim();
    const lines = text.split("\n").filter(Boolean);
    const last = lines.at(-1) || text;
    return { head: last.length > 220 ? last.slice(0, 217) + "..." : last, full: lines.length > 1 ? text : "" };
  }
  function showError(err) {
    if (err?.restart) return;
    const { head, full } = human(err);
    $("error").innerHTML = `<strong>${esc(head)}</strong>${full ? `<details><summary>Details</summary><pre>${esc(full)}</pre></details>` : ""}`;
    $("error").hidden = false;
  }
  const clearError = () => { $("error").hidden = true; };

  function onMessage({ data: m }) {
    switch (m.type) {
      case "result": {
        const p = S.pending.get(m.id);
        S.pending.delete(m.id);
        if (p) m.ok ? p.res(m.value) : p.rej(Object.assign(new Error(m.error || "The worker failed"), { missing: m.missing }));
        break;
      }
      case "status": onStatus(m); break;
      case "frame":
        if (S.muted) break;
        if (m.stats) onStats(m.stats);
        if (m.time_ps != null && m.frame) (m.frame.props ??= {}).time_ps = m.time_ps;
        onFrame(m.frame);
        break;
      case "trajectory": if (!S.muted) showTrajectory(m.frames); break;
      case "vibrations": case "eos": case "phonons": case "elastic": case "saddle": case "adsorption": S.results[m.type] = m.result; break;
      case "view":
        if (m.style && $("v-style").querySelector(`option[value="${CSS.escape(m.style)}"]`)) { $("v-style").value = m.style; S.viewer?.setStyle(m.style); }
        if (typeof m.ortho === "boolean") S.viewer?.setOrthographic?.(m.ortho);
        if (m.reset) S.viewer?.resetView();
        break;
      case "series": onSeries(m); break;
      case "log": onLog(m); break;
      case "compute": S.gpuActive = m.mode === "gpu"; if (S.compute === "gpu") $("gpu-note").textContent = m.note; break;
    }
  }

  function setBar(bar, f) {
    bar.classList.remove("indet");
    bar.firstElementChild.style.width = `${Math.round(f * 100)}%`;
    bar.setAttribute("aria-valuenow", String(Math.round(f * 100)));
  }
  function setIndet(bar) {
    bar.classList.add("indet");
    bar.firstElementChild.style.width = "";
    bar.removeAttribute("aria-valuenow");
  }
  function onStatus(m) {
    if (m.stats) onStats(m.stats);
    if (m.stage === "run") {
      $("run-text").textContent = m.text || "";
      const bar = $("run-bar");
      if (typeof m.progress === "number") setBar(bar, m.progress); else setIndet(bar);
      return;
    }
    $("load-text").textContent = m.text || "";
    const bar = $("load-bar");
    bar.hidden = m.stage === "ready";
    if (typeof m.progress === "number") setBar(bar, m.progress); else setIndet(bar);
  }

  const fmtWall = (s) => (s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);
  const fmtMs = (ms) => (ms >= 100 ? ms.toFixed(0) : ms >= 10 ? ms.toFixed(1) : ms.toFixed(2));
  const fmtRate = (r) => (r >= 1e6 ? `${(r / 1e6).toFixed(2)}M` : r >= 1e3 ? `${(r / 1e3).toFixed(1)}k` : r.toFixed(0));
  function onStats(st) { if (st && Number.isFinite(st.wall_s)) { S.stats = st; paintStats(); } }
  $("speed-info").addEventListener("click", () => { const b = $("speed-info"), n = $("speed-note"), open = n.hidden; n.hidden = !open; b.setAttribute("aria-expanded", String(open)); });
  const fmtUs = (u) => (u < 10 ? u.toFixed(1) : u.toFixed(0));
  function paintStats() {
    let st = S.stats;
    if (!st && S.t0) {
      const steps = S.fsteps.at(-1), wall = (performance.now() - S.t0) / 1000, n = S.last?.numbers?.length;
      if (steps > 0 && n) st = { wall_s: wall, steps, ms_per_step: (wall / steps) * 1000, atom_steps_per_s: (n * steps) / wall };
    }
    const parts = st ? [fmtWall(st.wall_s), Number.isFinite(st.ms_per_step) && st.steps > 0 ? `${fmtMs(st.ms_per_step)} ms/step` : null,
      Number.isFinite(st.atom_steps_per_s) && st.steps > 0 ? `${fmtRate(st.atom_steps_per_s)} atom-steps/s` : null,
      Number.isFinite(st.atom_steps_per_s) && st.atom_steps_per_s > 0 && st.steps > 0 ? `${fmtUs(1e6 / st.atom_steps_per_s)} µs/atom-step` : null].filter(Boolean) : [];
    if (S.gpu) parts.push(`GPU: ${S.gpu.name}${S.compute === "gpu" ? " (selected)" : ""}`);
    $("stats").textContent = parts.join(" · ");
    const shown = st && Number.isFinite(st.atom_steps_per_s) && st.steps > 0;
    $("speed-info").hidden = !shown;
    if (!shown) { $("speed-note").hidden = true; $("speed-info").setAttribute("aria-expanded", "false"); }
  }

  // x of a frame in the plots: time in ps for MD, the step otherwise
  const frameX = (f, i) => f.props?.time_ps ?? f.props?.step ?? i;
  function onFrame(f) {
    if (!f) return;
    S.last = f;
    if (!S.running) { S.nframes = 1; S.queue = []; S.fsteps = [frameX(f, 0)]; S.isTime = f.props?.time_ps != null; S.viewer?.setFrames([f], S.keepView); setSlider(); fillProps(); return; }
    S.queue.push(f);
    scheduleFlush();
  }
  // requestAnimationFrame does not run in a hidden tab: a timer drains the queue there
  function scheduleFlush() {
    if (S.flushPending) return;
    S.flushPending = true;
    const go = () => { if (S.flushPending) { S.flushPending = false; S.lastFlush = performance.now(); flush(); } };
    if (document.hidden) setTimeout(go, 200);
    // WebGL drawing competes with the GPU compute: show at most ~25 frames/s while the GPU computes
    else if (S.gpuActive && performance.now() - (S.lastFlush || 0) < 40) setTimeout(() => { requestAnimationFrame(go); setTimeout(go, 500); }, 40 - (performance.now() - S.lastFlush));
    else { requestAnimationFrame(go); setTimeout(go, 500); }
  }
  function flush() {
    const q = S.queue;
    S.queue = [];
    for (const f of q) {
      if (S.nframes >= viewCap(f.numbers.length)) { S.viewer?.replaceLast(f); continue; }
      S.viewer?.appendFrame(f); S.nframes++;
      S.fsteps.push(frameX(f, S.nframes - 1));
      if (f.props?.time_ps != null) S.isTime = true;
    }
    if (S.follow) S.viewer?.setFrame(S.nframes - 1);
    setSlider();
    fillProps();
    paintStats();
  }
  // the frames sent while running were a preview; these replace them on the slider
  function showTrajectory(frames) {
    S.queue = []; S.last = frames.at(-1); S.nframes = frames.length; S.fsteps = frames.map(frameX); S.follow = true;
    S.isTime = frames.some((f) => f.props?.time_ps != null);
    S.viewer?.setFrames(frames, true); S.viewer?.setFrame(S.nframes - 1);
    setSlider(); fillProps();
    S.band = S.runTask === "neb" && frames.length > 2 && frames.every((f) => f.props?.band) ? frames : null;
  }
  // the button under the NEB plots: a saddle search from the image on screen
  function nebUi(i) {
    const b = $("neb-saddle");
    b.hidden = !S.band;
    if (!S.band) return;
    S.nebK = i;
    const inner = i > 0 && i < S.band.length - 1;
    b.disabled = !inner;
    b.textContent = inner ? `Saddle search from image ${S.band[i].props.step}` : "Saddle search: select an image between the ends";
  }
  // the direction of the path from image a to image b, by the minimum image convention, as [[atom, dx, dy, dz], ...]
  function bandTangent(a, b) {
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const cell = [0, 3, 6].map((k) => [b.cell[k], b.cell[k + 1], b.cell[k + 2]]), rows = [];
    for (let i = 0; 3 * i < b.positions.length; i++) {
      const d = [0, 1, 2].map((k) => b.positions[3 * i + k] - a.positions[3 * i + k]);
      cell.forEach((c, j) => {
        const normal = cross(cell[(j + 1) % 3], cell[(j + 2) % 3]), vol = dot(c, normal);
        if (!b.pbc[j] || !vol) return;
        const n = Math.round(dot(d, normal) / vol);
        for (let k = 0; k < 3; k++) d[k] -= n * c[k];
      });
      if (Math.hypot(...d) > 0.01) rows.push([i, ...d.map((x) => +x.toFixed(3))]);
    }
    return rows;
  }
  async function saddleFromImage() {
    const i = S.nebK, f = S.band?.[i], old = S.initial, undo = S.undo ?? [];
    if (!f || S.running) return;
    const rows = bandTangent(S.band[i - 1], S.band[i + 1]);
    if (!(await applyStruct(f))) return;
    S.undo = [...undo, old].slice(-50);
    $("s-info").innerHTML += ` (NEB image ${f.props.step})`;
    pickTask("saddle");
    setDirection(JSON.stringify(rows));
  }
  function fillRange(input) {
    const lo = +input.min || 0, hi = +input.max || 0;
    input.style.setProperty("--p", hi > lo ? `${((input.value - lo) / (hi - lo)) * 100}%` : "0%");
  }
  function setSlider(i) {
    const s = $("frame");
    s.max = Math.max(0, S.nframes - 1);
    if (i != null) s.value = i; else if (S.follow) s.value = s.max;
    fillRange(s);
    $("scrub").hidden = S.nframes < 2;
    const k = +s.value, t = S.isTime && S.fsteps[k] != null ? ` · ${S.fsteps[k].toFixed(3)} ps` : "";
    $("frame-info").textContent = `${k + 1} / ${S.nframes}${t}`;
  }
  // viewer, slider and plot markers update here
  function syncFrame(i) {
    if (S.syncing) return;
    S.syncing = true;
    setSlider(i);
    if (!S.running) for (const p of Object.values(S.plots)) if (p.pickable) p.mark(S.fsteps[i]);
    if (S.band && !S.running && S.fsteps.length) nebUi(i);
    S.syncing = false;
  }
  function jumpToStep(step) {
    if (S.running || !S.fsteps.length) return;
    const j = window.ilmlipPlots.nearest(S.fsteps, step);
    S.follow = j === S.nframes - 1;
    S.viewer?.setFrame(j);
    syncFrame(j);
  }
  function onSeries(m) {
    if (NO_PLOT.has(m.name) || !PLOT_TASKS.has(S.runTask)) return;
    let p = S.plots[m.name];
    if (!p) {
      p = S.plots[m.name] = window.ilmlipPlots.create($("plots"), { title: LABELS[m.name] || m.name, unit: UNITS[m.name] ?? "",
        xlabel: m.name === "neb" ? "image" : m.xlabel ?? "step", onpick: jumpToStep });      // a NEB ends with one frame per image
      p.pickable = true;
    }
    p.add(m.x, m.y);
  }
  function onLog(m) {
    $("log-box").hidden = false;
    const code = $("log");
    code.textContent = (code.textContent + m.text + (m.text.endsWith("\n") ? "" : "\n")).slice(-20000);
    $("log-box").querySelector("pre").scrollTop = 1e9;
  }

  const tableRows = (id, rows) => ($(id).tBodies[0].innerHTML = rows.map(([k, v]) => `<tr><th scope="row">${esc(k)}</th><td>${esc(v)}</td></tr>`).join(""));
  const showNote = (id, text) => { $(id).textContent = text; $(id).hidden = !text; };
  const fnum = (v, d = 4) => (Number.isFinite(v) ? String(+v.toPrecision(d)) : String(v));
  function fillProps(extra) {
    const f = S.last;
    if (extra) S.extra = extra;
    const rows = [];
    const n = f?.numbers?.length;
    if (n) rows.push(["Atoms", n]);
    if (f?.energy != null) { rows.push(["Energy", `${fnum(f.energy, 6)} eV`]); rows.push(["Energy per atom", `${fnum(f.energy / n, 5)} eV`]); }
    if (f?.forces && f.props?.fmax == null) {
      let m = 0;
      for (let i = 0; i < f.forces.length; i += 3) m = Math.max(m, Math.hypot(f.forces[i], f.forces[i + 1], f.forces[i + 2]));
      rows.push(["Max force", `${fnum(m)} eV/Å`]);
    }
    if (f?.stress?.length >= 3) rows.push(["Pressure", `${fnum(-(f.stress[0] + f.stress[1] + f.stress[2]) / 3 * 160.21766, 4)} GPa`]);
    for (const [k, v] of Object.entries(f?.props ?? {})) {
      if (typeof v === "number" && k !== "pressure_GPa") rows.push([LABELS[k] || k, `${fnum(v)}${UNITS[k] ? " " + UNITS[k] : ""}`]);
    }
    for (const [k, v] of Object.entries(S.extra ?? {})) if (typeof v === "number" || typeof v === "string") rows.push([LABELS[k] || k.replaceAll("_", " "), typeof v === "number" ? fnum(v, 6) : v]);
    $("props").hidden = !rows.length;
    tableRows("props", rows);
  }

  function structInfo(s) {
    S.struct = s;
    const els = (s.elements || []).map(sym);
    const pbc = (s.pbc || []).every(Boolean) ? "periodic" : (s.pbc || []).some(Boolean) ? "partly periodic" : "non-periodic";
    const cell = s.cell && s.cell.length >= 9 ? [0, 1, 2].map((i) => Math.hypot(s.cell[3 * i], s.cell[3 * i + 1], s.cell[3 * i + 2])) : null;
    const formulaHtml = esc(s.formula).replace(/(\d+)/g, "<sub>$1</sub>");
    $("s-info").innerHTML = `${formulaHtml}, ${s.n} atom${s.n === 1 ? "" : "s"}, ${pbc}${cell && cell.some((c) => c > 0) ? `, cell ${cell.map((c) => c.toFixed(2)).join(" × ")} Å` : ""}${s.primitive ? ", primitive cell" : ""}`;
    S.elements = els;
    $("s-note").textContent = s.note || "";
    checkSupport();
    paintElements();
    chargeHint();
    mdVisibility();
    updateKinds();
    updateTasks();
    refreshButtons();
    updateHash();
  }
  function checkSupport() {
    const warn = $("s-warn");
    if (!S.struct || !S.model) { warn.hidden = true; return; }
    const miss = uncovered(S.elements);
    warn.hidden = !miss.length;
    if (miss.length) warn.textContent = `${S.model.name} does not cover ${miss.join(", ")}. Pick another model or the energies are not meaningful.`;
    cellNote();
  }
  function cellNote() {
    const periodic = !S.struct || (S.struct.pbc || []).some(Boolean);
    const c = S.struct?.cell, boxed = !!c && c.length >= 9 && Math.abs(c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) + c[2] * (c[3] * c[7] - c[4] * c[6])) > 1e-9;
    const stress = S.model?.stress === false ? "Needs a model with stress" : "";
    for (const [task, key] of [["relax", "cell"], ["phonons", "relax"]]) {
      const box0 = task === "relax";
      const why = stress || (!periodic && !(box0 && boxed) ? (box0 ? "Needs a cell: add vacuum in the builder" : "Needs a periodic structure") : "");
      const note = why || !box0 || !S.params[task][key] ? "" : !periodic ? "The vacuum box is treated as periodic."
        : S.struct?.vacuum ? "The cell has vacuum: relaxing the cell changes it too." : "";
      const row = S.task === task && $("t-form").querySelector(`[data-key="${key}"]`);
      if (!row) continue;
      const box = row.querySelector("input"), small = row.querySelector("small");
      if (small) { small.dataset.help ??= small.textContent; small.textContent = why || note || small.dataset.help; }
      box.disabled = !!why;
      if (why && S.params[task][key]) { S.params[task][key] = false; box.checked = false; requestTemplate(); }
    }
  }

  async function loadStructure(msg, transfer) {
    if (S.running) { showError(new Error("Wait for the run to finish, or press Stop.")); return false; }
    clearError();
    stopSpin();
    if (S.finalMode) leaveFinal();
    S.needLookup = false; lookupUi();
    try {
      const v = await call("structure", msg, transfer);
      const frame = S.last;
      resetResults();
      if (v?.frame) onFrame(v.frame);
      S.initial = S.last ?? frame;
      if (!S.keepView) S.undo = [];
      if (S.finalFile?.positions) S.finalFile = null;      // dragged from the structure that is gone now
      if (S.params.saddle.direction) setDirection("");
      finalUi();
      structInfo(v);
      const big = v?.n > 10000, want = big ? "spacefill" : S.autoStyle ? "ball-stick" : null;
      if (want) { $("v-style").value = want; S.viewer?.setStyle(want); S.autoStyle = big; }
      return true;
    } catch (e) {
      if (/lookup needed/.test(e.message)) { showLookup(); return false; }
      $("s-note").textContent = S.struct?.note || "";
      showError(e);
      return false;
    }
  }
  // NEB: the end point dragged in the viewer. Same atoms in the same order; the loaded structure stays the start.
  const movedAtoms = (a, b) => {
    const d = [...Array(a.length / 3).keys()].map((i) => Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2])).filter((x) => x > 0.05);
    return d.length ? `${d.length} atom${d.length === 1 ? "" : "s"} moved, at most ${Math.max(...d).toFixed(2)} Å` : "";
  };
  function finalUi() {
    const row = $("final-row");
    if (!row) return;
    const on = !!S.finalMode, saddle = S.task === "saddle", rows = saddle && S.params.saddle.direction;
    const dragged = saddle ? !!rows : !!S.finalFile?.positions;
    $("final-set").hidden = on;
    $("final-set").textContent = dragged ? "Change in viewer" : "Set in viewer";
    $("final-set").disabled = !S.viewer?.setMoveMode || !S.initial || S.running;
    $("final-use").hidden = !on;
    $("final-use").textContent = saddle ? "Use as direction" : "Use as final";
    $("final-cancel").hidden = !(on || (saddle && rows));
    $("final-cancel").textContent = on ? "Cancel" : "Remove";
    $("final-cancel").disabled = S.running;
    const n = rows ? JSON.parse(rows).length : 0;
    $("final-note").textContent = on ? `Drag an atom to move it (Shift+click selects several, then drag one of them). It moves in the screen plane: drag empty space to turn the view first. ${movedAtoms(S.viewer.frame().positions, S.initial.positions)}`
      : saddle ? (n ? `Direction from the viewer: ${n} atom${n === 1 ? "" : "s"}.` : "Drag atoms the way they should go. Without this the search follows the softest mode.")
      : dragged ? `Final structure from the viewer: ${movedAtoms(S.finalFile.positions, S.initial.positions)}.` : "Or drag atoms of this structure to where they end up.";
  }
  // "[[atom, dx, dy, dz], ...]"
  function isDirection(text) {
    try { const rows = JSON.parse(text); return Array.isArray(rows) && rows.every((r) => Array.isArray(r) && r.length === 4 && r.every(Number.isFinite)); } catch { return false; }
  }
  function setDirection(text) {
    S.params.saddle.direction = text;
    finalUi(); requestTemplate(); updateHash();
  }
  async function enterFinal() {
    if (S.running || !S.initial) return;
    // what is on screen is the start (a relaxed structure, say); after a NEB run the screen shows path images
    const shown = S.viewer.frame();
    if (["relax", "md", "adsorption", "script"].includes(S.runTask) && shown?.numbers.length === S.initial.numbers.length && movedAtoms(shown.positions, S.initial.positions)) await editPositions(shown.positions);
    stopSpin(); S.viewer.pause?.();
    S.finalMode = true;
    S.viewer.setFrames([{ ...S.initial, positions: Float64Array.from((S.task === "neb" && S.finalFile?.positions) || S.initial.positions) }], true);
    S.viewer.select([]);
    S.viewer.setMoveMode(true);
    $("scrub").hidden = true;
    finalUi(); refreshButtons();
    if (matchMedia("(max-width: 960px)").matches) $("viewer").scrollIntoView({ block: "nearest" });
  }
  function leaveFinal() {
    S.finalMode = false;
    S.viewer.setMoveMode(false);
    S.viewer.select([]);
    if (S.initial) { S.viewer.setFrames([S.initial], true); S.nframes = 1; S.fsteps = [0]; setSlider(0); }
    finalUi(); refreshButtons();
  }
  function useFinal() {
    const positions = S.viewer.positions();
    if (!movedAtoms(positions, S.initial.positions)) { $("final-note").textContent = "No atom has moved yet."; return; }
    if (S.task === "saddle") {
      const p0 = S.initial.positions, rows = [];
      for (let i = 0; i < p0.length; i += 3) {
        const d = [0, 1, 2].map((k) => +(positions[i + k] - p0[i + k]).toFixed(3));
        if (Math.hypot(...d) > 0.05) rows.push([i / 3, ...d]);
      }
      leaveFinal(); setDirection(JSON.stringify(rows));
      return;
    }
    S.finalFile = { name: "final.extxyz", positions, bytes: new TextEncoder().encode(extxyz({ ...S.initial, positions })).buffer };
    const file = $("t-form").querySelector('[data-key="final"] input');
    if (file) file.value = "";
    leaveFinal();
  }
  // a drag in the viewer: the moved atoms become the structure, the old one goes on the undo stack
  async function applyStruct(f) {
    S.keepView = true; S.buildSpec = null;
    try { return await loadStructure({ source: "file", name: "edited.xyz", text: extxyz(f) }); } finally { S.keepView = false; }
  }
  async function editPositions(p) {
    if (S.finalMode) { finalUi(); return; }      // the viewer holds the end point until it is used
    const f0 = S.initial;
    if (!f0 || p.length !== 3 * f0.numbers.length) return;
    const undo = S.undo ?? [];
    const { cell, pbc } = S.viewer.frame();
    if (await applyStruct({ ...f0, positions: Float64Array.from(p), cell, pbc })) { S.undo = [...undo, f0].slice(-50); $("s-info").innerHTML += " (edited)"; updateHash(); }
    else S.viewer?.setFrames([f0], true);
  }
  async function undoEdit() {
    const f = S.undo?.at(-1);
    if (!f || S.running) return;
    const rest = S.undo.slice(0, -1);
    if (await applyStruct(f)) { S.undo = rest; if (rest.length) $("s-info").innerHTML += " (edited)"; updateHash(); }
  }
  document.addEventListener("keydown", (e) => {
    if (!S.finalMode && (e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "z" && !e.target.closest?.("input, textarea, select, [contenteditable]") && S.undo?.length) { e.preventDefault(); undoEdit(); }
  });
  // the button the preset waits for, if any; text for PubChem / NCI is only sent by pressing it
  const action = () => (S.oldSpec ? "Look up online" : S.buildKind === "surface" && S.buildVals.surface.adsorbate ? "Generate 3D" : ACTION[S.buildKind]);
  // the presets that change the loaded structure need one with a cell
  function updateKinds() {
    const cell = S.struct?.volume > 0;
    for (const o of $("b-kind").options) if (EDIT.has(o.value)) o.hidden = o.disabled = !cell;
    if (cell || !EDIT.has(S.buildKind)) return;
    // database search waits for its button, so switching to it never replaces the loaded structure
    S.needLookup = false; S.buildKind = $("b-kind").value = "database"; renderBuild(); setStatus("Press Search.");
  }
  // the menu for the selected atoms; the atoms shown must be the loaded ones (not, say, a reduced phonon cell)
  function selectionUi() {
    const n = S.viewer?.selection?.().length ?? 0;
    $("selmenu").hidden = !(n && !S.finalMode && S.ready && S.initial && S.viewer.frame()?.numbers.length === S.struct?.n);
    $("sel-n").textContent = `${n} atom${n === 1 ? "" : "s"}`;
    for (const el of $("selmenu").querySelectorAll("button, input")) el.disabled = S.running;
  }
  async function editSelection(kind, args) {
    const index = S.viewer.selection();
    if (S.running || !index.length) return;
    S.keepView = true;
    try { await build({ kind, args: { ...args, index } }); } finally { S.keepView = false; }
    if (kind === "vacancy") S.viewer.select([]);
    else selectionUi();
  }
  const showLookup = () => { S.needLookup = true; lookupUi(); };
  const setStatus = (t) => { $("b-status").textContent = t; };
  function lookupUi() {
    const kind = S.buildKind, label = action(), smiles = !!S.buildVals[kind].adsorbate;
    $("b-lookup").hidden = !(label || S.needLookup);
    $("b-lookup").textContent = label || "Look up online";
    $("b-lookup-note").hidden = (EDIT.has(kind) && !smiles) || $("b-lookup").hidden;
    $("b-lookup-note").textContent = kind === "database" ? "The search is sent to the chosen database." : `The ${smiles ? "SMILES" : "text"} is sent to PubChem / NCI.`;
    $("b-results").hidden = kind !== "database";
    repeatUi();
  }
  // Repeat belongs to the loaded database entry: shown below the results while that entry is the structure
  function repeatUi() {
    const e = S.dbEntry;
    $("b-repeat").hidden = !(S.buildKind === "database" && e && (e.busy || S.initial === e.shown));
  }
  function newStructureDefaults() {
    if (S.params.phonons.primitive) return;
    S.params.phonons.primitive = true;
    if (S.task === "phonons") renderTask();
  }
  async function loadFile(file) {
    if (file.size > 20e6) { showError(new Error("That file is larger than 20 MB, too big for the browser.")); return; }
    S.buildSpec = null;
    newStructureDefaults();
    await loadStructure({ source: "file", name: file.name, bytes: await file.arrayBuffer() });
    updateHash();
  }
  async function loadText(text, fromUser = true) {
    const L = text.split(/\r?\n/), poscar = L.length > 7 && /^\s*[\d.]+\s*$/.test(L[1]) && L.slice(5, 10).some((l) => /^\s*(direct|cartesian)/i.test(l));
    const name = /^\s*data_/m.test(text) ? "pasted.cif" : /^\s*(HETATM|ATOM )/m.test(text) ? "pasted.pdb" : poscar ? "POSCAR" : /Lattice\s*=/i.test(text) ? "pasted.extxyz" : "pasted.xyz";
    S.buildSpec = null;
    if (fromUser) newStructureDefaults();
    await loadStructure({ source: "file", name, text });
    updateHash();
  }
  async function build(spec, lookup = false) {
    const my = ++S.bseq;
    setStatus(lookup ? "Looking up…" : "Building…");
    const before = S.initial, undo = S.undo ?? [];
    const ok = await loadStructure({ source: "build", spec: lookup ? { ...spec, args: { ...spec.args, lookup: true } } : spec });
    // an edit cannot be replayed from a link, so the link carries the structure itself; Ctrl+Z undoes it
    if (ok && EDIT.has(spec.kind)) { S.buildSpec = null; if (before) S.undo = [...undo, before].slice(-50); }
    else if (ok) S.buildSpec = spec;
    if (ok && S.oldSpec) { S.oldSpec = null; lookupUi(); }
    if (my === S.bseq) setStatus(ok ? "Building done." : S.needLookup ? "Press the button to fetch it online." : `Failed: ${($("error").querySelector("strong")?.textContent || "see the message").slice(0, 100)}`);
    updateHash();
  }
  async function searchDatabase() {
    const { db, query } = S.buildVals.database, my = ++S.bseq, list = $("b-results");
    list.replaceChildren();
    clearError();
    setStatus("Searching…");
    try {
      const { hits, more } = await window.ilmlipDb.search(db, query);
      if (my !== S.bseq) return;
      for (const h of hits) {
        const b = Object.assign(document.createElement("button"), { type: "button", className: "btn" });
        // Alexandria gives space group and hull distance, MC3D volume and experimental source
        const lines = [h.group && `Space group ${h.group}`, `${h.nsites} atoms`, h.hull != null && `Hull: ${h.hull.toFixed(3)} eV/atom`,
          h.volume && `${h.volume.toFixed(2)} Å³/atom`, h.origin];
        b.innerHTML = `<strong>${esc(h.formula).replace(/(\d+)/g, "<sub>$1</sub>")}</strong>${lines.filter(Boolean).map((t) => `<span>${esc(t)}</span>`).join("")}`;
        if (h.hull != null) b.title = "Hull: energy above the convex hull";
        b.onclick = () => { S.buildVals.database.repeat = [1, 1, 1]; renderBuild(); loadDatabase(db, h.id); };
        list.append(b);
      }
      setStatus(!hits.length ? "Nothing found." : more ? `The first ${hits.length} matches. Click one to load it.` : `${hits.length} found. Click one to load it.`);
    } catch (e) {
      if (my === S.bseq) { setStatus("Search failed."); showError(e); }
    }
  }
  async function loadDatabase(db, id) {
    const my = ++S.bseq, before = S.initial;
    setStatus("Downloading…");
    try {
      const { text, note } = await window.ilmlipDb.get(db, id);
      if (my !== S.bseq || S.initial !== before) return;
      S.dbEntry = { db, id, text, note, shown: before };
      await showEntry();
    } catch (e) {
      if (my === S.bseq) { setStatus("Download failed."); showError(e); }
    }
  }
  // the downloaded entry with the current Repeat, always from the unrepeated text; not if something else was loaded since
  async function showEntry() {
    const e = S.dbEntry;
    if (!e || S.initial !== e.shown) return;
    const repeat = [...S.buildVals.database.repeat];
    newStructureDefaults();
    e.busy = true;
    const ok = await loadStructure({ source: "file", name: "database.extxyz", text: e.text, repeat });
    e.busy = false;
    if (!ok) { repeatUi(); setStatus("Failed, see the message."); return; }
    e.shown = S.initial;
    repeatUi();
    S.buildSpec = { kind: "database", args: { ...S.buildVals.database, repeat, db: e.db, id: e.id } };
    $("s-note").textContent = e.note;
    setStatus("Loaded.");
    updateHash();
  }
  function buildSpec() {
    const v = JSON.parse(JSON.stringify(S.buildVals[S.buildKind]));
    if (v.a === "" || v.a == null) delete v.a;
    if (S.buildKind === "surface") v.size = [...v.size, 1];
    return { kind: S.buildKind, args: v };
  }
  function extxyz(f) {
    const n = f.numbers.length, c = f.cell, pbc = (f.pbc || [false, false, false]).map((b) => (b ? "T" : "F")).join(" ");
    const lat = c.some((x) => x) ? `Lattice="${Array.from(c).map((x) => +x.toFixed(6)).join(" ")}" ` : "";
    const flags = ["molecule", "move_mask"].filter((k) => f[k]);
    const lines = [`${n}`, `${lat}Properties=species:S:1:pos:R:3${flags.map((k) => `:${k}:L:1`).join("")} pbc="${pbc}"`];
    for (let i = 0; i < n; i++) lines.push([SYMBOLS[f.numbers[i]], ...[0, 1, 2].map((k) => +f.positions[3 * i + k].toFixed(5)), ...flags.map((k) => (f[k][i] ? "T" : "F"))].join(" "));
    return lines.join("\n") + "\n";
  }

  // intro structure: a C60 peapod, one fullerene per period inside a periodic (10,10) BN nanotube
  function introFrame() {
    const PHI = 0.55;
    const a = 2.51, n = 10, cells = 4, L = n * a * Math.sqrt(3), R = L / (2 * Math.PI), len = cells * a;
    const a1 = [a, 0], a2 = [a / 2, a * Math.sqrt(3) / 2], b = [a / 2, a / (2 * Math.sqrt(3))];
    const cu = [1.5 * a * n / L, a * Math.sqrt(3) / 2 * n / L], tu = [cu[1], -cu[0]];
    const species = [], pos = [];
    for (let i = -60; i <= 60; i++) for (let j = -60; j <= 60; j++) for (const s of [0, 1]) {
      const x = i * a1[0] + j * a2[0] + s * b[0] - 1e-3, y = i * a1[1] + j * a2[1] + s * b[1] - 1e-3;
      const u = x * cu[0] + y * cu[1], v = x * tu[0] + y * tu[1];
      if (u < 0 || u >= L || v < 0 || v >= len) continue;
      const t = 2 * Math.PI * u / L;
      species.push(s ? 7 : 5); pos.push(v, R * Math.cos(t), R * Math.sin(t));
    }
    const phi = (1 + Math.sqrt(5)) / 2, seen = new Set();
    for (const base of [[0, 1, 3 * phi], [1, 2 + phi, 2 * phi], [phi, 2, 2 * phi + 1]]) for (let r = 0; r < 3; r++) for (let m = 0; m < 8; m++) {
      const q = [0, 1, 2].map((k) => base[(k + r) % 3] * (m >> k & 1 ? -1 : 1) * 0.71), key = q.map((x) => x.toFixed(3)).join();
      if (seen.has(key)) continue;
      seen.add(key); species.push(6); pos.push(q[0] + len / 2, q[1], q[2]);
    }
    // centre in a box; tilt about y for the default view down the tube
    const box = [len, 2 * R + 6, 2 * R + 6], c = Math.cos(PHI), s = Math.sin(PHI);
    const tilt = (x, y, z) => [c * x + s * z, y, -s * x + c * z];
    const p = new Float64Array(pos.length);
    for (let i = 0; i < pos.length; i += 3) p.set(tilt(pos[i], pos[i + 1] + box[1] / 2, pos[i + 2] + box[2] / 2), i);
    const cell = Float64Array.from([...tilt(box[0], 0, 0), ...tilt(0, box[1], 0), ...tilt(0, 0, box[2])]);
    return { numbers: Int32Array.from(species), positions: p, cell, pbc: [true, true, true], props: { step: 0 } };
  }
  const spin = () => S.viewer?.setAutoRotate(true);
  const stopSpin = () => S.viewer?.setAutoRotate(false);

  function resetResults() {
    S.nframes = 0; S.follow = true; S.queue = []; S.extra = null; S.fsteps = []; S.isTime = false; S.stats = null; S.t0 = 0; S.vib = null; S.results = {}; S.band = null;
    $("neb-saddle").hidden = true;
    for (const p of Object.values(S.plots)) p.remove();
    S.plots = {};
    $("log").textContent = ""; $("log-box").hidden = true;
    $("scrub").hidden = true;
    $("run-text").textContent = "";
    $("run-bar").hidden = true;
    paintStats();
    $("vib").hidden = $("eos").hidden = $("ph").hidden = $("el").hidden = $("sa").hidden = $("ad").hidden = $("an").hidden = true;
    clearAnalysis();
    S.last = null;
    fillProps();
  }

  // what the file in the worker covers; the page shows and accepts the all-element range and loads that file on demand
  const basicElements = () => (S.species ?? S.model?.elements ?? []).map(sym);
  const modelElements = () => (S.advanced[S.model?.name]?.elements ?? basicElements()).map(sym);
  // only elements with a fitted reference energy are in a model's list; the others were never trained
  const uncovered = (els) => { const ok = new Set(modelElements()); return [...new Set(els || [])].filter((e) => !ok.has(e)); };
  const isCS = (m) => !!m && (m.charge_spin ?? m.charge ?? (m.family === "OMOL" || /^OMOL/.test(m.name)));
  const GROUPS = { OAM: "OAM, inorganic materials", MATPES: "MatPES, inorganic materials", OMOL: "OMol, molecules and solvents", SOLIDACID: "Solid acids" };
  const mb = (b) => (b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.round(b / 1e3)} kB`);

  // 18-column periodic table; lanthanides and actinides sit in rows 9 and 10
  function elementCell(z) {
    if (z === 1) return [1, 1];
    if (z === 2) return [1, 18];
    if (z <= 4) return [2, z - 2];
    if (z <= 10) return [2, z + 8];
    if (z <= 12) return [3, z - 10];
    if (z <= 18) return [3, z];
    if (z <= 36) return [4, z - 18];
    if (z <= 54) return [5, z - 36];
    if (z <= 56) return [6, z - 54];
    if (z <= 71) return [9, z - 54];
    if (z <= 86) return [6, z - 68];
    if (z <= 88) return [7, z - 86];
    if (z <= 103) return [10, z - 86];
    return [7, z - 100];
  }
  function paintElements() {
    const els = [...new Set(modelElements())].sort((a, b) => Z[a] - Z[b]);
    $("m-el").hidden = !els.length;
    if (!els.length) return;
    const has = new Set(els);
    $("m-el-sum").textContent = `${els.length} elements${S.struct && S.elements?.length ? "; highlighted: in your structure" : ""}`;
    const cells = SYMBOLS.slice(1, 104).map((e) => [e, ...elementCell(Z[e])]);
    const rows = [...new Set(cells.map((c) => c[1]))].sort((a, b) => a - b);
    const used = new Set(S.elements || []);
    $("m-el-list").setAttribute("aria-label", `Supported elements: ${els.join(", ")}`);
    $("m-el-list").innerHTML = cells.map(([e, r, c]) => `<i${!has.has(e) ? ' class="off"' : used.has(e) ? ' class="in"' : ""} style="grid-area:${rows.indexOf(r) + 1}/${c}" title="${has.has(e) ? e : `${e}: not covered`}">${e}</i>`).join("");
  }
  function modelInfo() {
    const m = S.model;
    if (!m) return;
    $("m-info").textContent = [/^(XS|S|M|L|XL|XXL)$/.test(m.size) && `Size ${m.size}`, m.bytes && mb(m.bytes), m.stress === false ? "no stress" : "with stress", m.notes].filter(Boolean).join(", ");
    $("m-cs").hidden = !isCS(m);
    paintElements();
    checkSupport();
  }
  // the worker checks charge and spin against the electron count and the exported model
  function chargeHint() {
    const hint = $("m-cs-hint");
    if (!isCS(S.model) || !S.ready || S.running) return;
    const base = "Charge in e, multiplicity 2S+1.";
    const mine = ++S.csSeq;
    S.csPending = call("call", { fn: "set_charge_spin", args: [S.charge, S.spin] }).then((r) => {
      if (mine !== S.csSeq) return;
      hint.textContent = `${base}${r?.electrons != null ? ` ${r.electrons} electrons.` : ""}`;
      hint.style.color = "";
      return true;
    }, (e) => {
      if (mine !== S.csSeq) return;
      hint.textContent = human(e).head;
      hint.style.color = "var(--warn)";
      return false;
    });
  }
  function resetChargeSpin() {
    S.charge = 0; S.spin = 1;
    for (const [id, v] of [["m-charge", 0], ["m-spin", 1]]) { $(id).value = v; $(id).classList.remove("invalid"); }
  }
  const OWN = "__own__";
  // what the worker needs to load model m: a file's bytes for an own model, else its name
  const modelArgs = (m) => [{ name: m.name, ...(m.data ? { bytes: m.data.slice() } : {}), ...(isCS(m) ? { charge: S.charge, spin: S.spin } : {}) }];
  const modelCall = (m) => { const a = modelArgs(m)[0]; return call("set_model", a, a.bytes ? [a.bytes.buffer] : undefined); };
  // a .pt checkpoint is converted in the worker, a .bin is the engine file already
  async function ownBytes(file) {
    const raw = new Uint8Array(await file.arrayBuffer());
    if (/\.bin$/i.test(file.name)) return raw;
    return call("convert_pt", { bytes: raw }, [raw.buffer]);
  }
  async function addOwn(file) {
    setStatus(/\.bin$/i.test(file.name) ? "" : "Converting the checkpoint");
    const data = await ownBytes(file);
    setStatus("");
    const stem = file.name.replace(/\.(bin|pt)$/i, "");
    const name = `Own: ${stem}`;
    const m = { name, family: "Own models", own: true, data, bytes: data.length, file: `${stem}.pt`, elements: [], notes: "your file" };
    S.models = S.models.filter((x) => x.name !== name).concat(m);
    $("model").innerHTML = modelOptions();
    await setModel(name);
  }
  async function setModel(name) {
    const m = S.models.find((x) => x.name === name);
    if (!m) return;
    S.model = m; S.species = null; S.advLoaded = null;
    $("model").value = name;
    modelInfo();
    $("run").disabled = true;
    S.modelReady = m.adv ? Promise.resolve() : modelCall(m).catch((e) => { showError(e); throw e; });
    try {
      const r = await S.modelReady;
      if (r?.head && m.own) Object.assign(m, r.head);
      if (S.model === m && Array.isArray(r?.species)) { S.species = r.species; modelInfo(); }
      chargeHint();
    } catch { /* shown */ }
    refreshButtons();
    requestTemplate();
    updateHash();
  }
  function modelOptions() {
    const groups = new Map(), rank = (m) => ["XS", "S", "M", "L", "XL", "XXL"].indexOf((/-(XS|S|M|L|XL|XXL)(?:-|$)/.exec(m.name) || [])[1]);
    for (const m of [...S.models].sort((a, b) => rank(a) - rank(b))) {
      const g = GROUPS[m.family] || m.family || "Models";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(`<option value="${esc(m.name)}">${esc(m.name)}${m.bytes ? ` · ${mb(m.bytes)}` : ""}</option>`);
    }
    groups.set("Your own model", [...(groups.get("Own models") || []), `<option value="${OWN}">Own model (exported .bin file)…</option>`]);
    groups.delete("Own models");
    return [...groups].map(([g, o]) => `<optgroup label="${esc(g)}">${o.join("")}</optgroup>`).join("");
  }

  function renderTask() {
    const t = TASKS[S.task];
    $("task").value = S.task;
    $("t-text").innerHTML = `${esc(t.text)}${t.docs.map(([l, h]) => `<a href="${h}">${esc(l)}</a>`).join(" and ")}.`;
    S.finalMode && leaveFinal();
    renderFields($("t-form"), t.fields, S.params[S.task], (key) => {
      if (key === "timestep") { S.userDt = true; $("t-form").querySelector('[data-key="timestep"] .note')?.remove(); } cellNote(); requestTemplate(); if (S.task === "md") mdVisibility(); refreshButtons(); updateHash(); });
    mdVisibility(); cellNote(); finalUi();
    requestTemplate();
    refreshButtons();
  }
  function autoTimestep() {
    const h = !!S.elements?.includes("H");
    if (!S.userDt) S.params.md.timestep = h ? 0.5 : 1;
    const row = S.task === "md" && $("t-form").querySelector('[data-key="timestep"]');
    if (!row) return;
    const input = row.querySelector("input");
    if (!S.userDt && +input.value !== S.params.md.timestep) { input.value = S.params.md.timestep; requestTemplate(); }
    row.querySelector(".note")?.remove();
    if (h && !S.userDt) row.insertAdjacentHTML("beforeend", '<small class="note">0.5 fs, because the structure contains H</small>');
  }
  function mdVisibility() {
    autoTimestep();
    if (S.task !== "md") return;
    const ens = S.params.md.ensemble, show = MD_SHOW[ens] ?? [];
    for (const k of ["tdamp", "friction", "pressure", "pdamp"]) {
      const r = $("t-form").querySelector(`[data-key="${k}"]`);
      if (r) r.hidden = !show.includes(k);
    }
    const t = $("t-form").querySelector('[data-key="temperature"] label');
    if (t) t.textContent = ens === "nve" ? "Initial temperature (K)" : "Temperature (K)";
    const periodic = S.struct?.pbc?.every?.(Boolean);
    const w = $("t-warn");
    w.hidden = !((ens === "npt" || ens === "mtk") && S.struct && (!periodic || S.struct.vacuum));
    w.textContent = periodic ? "The cell has vacuum: a barostat would squeeze it shut." : "NPT needs a periodic cell, and this structure has none.";
  }
  let tplTimer = 0, tplSeq = 0;
  // the adsorption energy needs a slab with a molecule from SMILES
  function updateTasks() {
    const o = $("task").querySelector('[value="adsorption"]'), ok = !!S.struct?.adsorbed;
    o.hidden = o.disabled = !ok;
    if (!ok && S.task === "adsorption") pickTask("md");
  }
  function pickTask(task) {
    S.task = task; S.dirty = false; S.linkCode = false; $("c-warn").hidden = true; $("code-reset").hidden = true; renderTask(); updateHash();
  }
  function requestTemplate() {
    clearTimeout(tplTimer);
    if (!S.ready) return;
    tplTimer = setTimeout(async () => {
      if (S.dirty) return;
      const mine = ++tplSeq;
      try {
        const code = await call("template", { task: S.task, params: S.params[S.task] });
        if (mine === tplSeq && !S.dirty) setCode(code);
      } catch (e) { showError(e); }
    }, 120);
  }
  function setCode(text) {
    $("code").value = text;
    paintCode();
  }
  function paintCode() {
    const code = document.querySelector("#ed code");
    code.textContent = $("code").value + "\n";
    site.highlight(code, "python");
  }

  function refreshButtons() {
    const bad = ($("t-form")._bad?.size || 0) > 0;
    $("run").disabled = !S.ready || S.running || !!S.finalMode || S.resetting || S.advBusy || !S.struct || bad || !S.model;
    $("stop").disabled = !S.running || S.stopping;
    $("reset").disabled = !S.ready || S.resetting;
    $("export-py").disabled = $("export-ipynb").disabled = !S.initial || S.running;
    $("compute").disabled = S.running;
    $("b-lookup").disabled = !S.ready || S.running || ($("b-fields")?._bad?.size || 0) > 0;
    $("model").disabled = !S.ready || S.running || S.advBusy;
    $("task").disabled = S.running;
    $("pick").disabled = $("paste-go").disabled = S.running;
    $("build").inert = S.running;
    selectionUi();
    repeatUi();
    finalUi();
    $("b-repeat").inert = S.running;
    if (S.running) setStatus(S.buildPending ? "Waiting for the run to finish." : "Locked during a run.");
    else if (S.buildPending) { S.buildPending = false; schedulePreview(); }
    else if (/^Locked/.test($("b-status").textContent)) setStatus("");
  }

  const ADV_CACHE = "ilmlip-advanced-v1";
  const advUrl = (e) => e.url || new URL(`advanced/${e.file}`, base).href;
  // the file the next run needs: a charge/spin variant, the all-element file, or null for the basic model
  function advWant() {
    const m = S.model, e = m && S.advanced[m.name];
    if (!e) return null;
    const els = [...(S.elements || []), ...(S.forceEls || [])];
    const v = isCS(m) && (S.charge !== 0 || S.spin !== 1) && els.every((x) => (e.variant_elements || []).includes(x))
      ? (e.variants || []).find((x) => x.charge === S.charge && x.spin === S.spin) : null;
    if (v) return { key: v.file, e: v };
    const ok = new Set(basicElements());
    return m.adv || els.some((x) => !ok.has(x) && e.elements.includes(x)) ? { key: m.name, e } : null;
  }
  function needAdvanced() {
    const w = advWant();
    return w && S.advLoaded !== w.key ? w : null;
  }
  async function fetchAdvanced(e, signal, progress) {
    const url = advUrl(e);
    let cache = null;
    try { cache = await caches.open(ADV_CACHE); } catch { /* no Cache API */ }
    const hit = await cache?.match(url);
    if (hit) {
      const b = new Uint8Array(await hit.arrayBuffer());
      if (b.length === e.bytes) return b;
      await cache.delete(url);
    }
    progress(0);
    let r;
    try { r = await fetch(url, { signal }); } catch (x) { if (x.name === "AbortError") throw x; throw Object.assign(new Error("The download failed."), { retry: true }); }
    if (r.status === 404) throw new Error("The advanced environment is not available on this server.");
    if (!r.ok) throw Object.assign(new Error(`The download failed (HTTP ${r.status}).`), { retry: true });
    const out = new Uint8Array(e.bytes);
    let n = 0;
    try {
      const rd = r.body.getReader();
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        if (n + value.length > out.length) throw new Error("size");
        out.set(value, n); n += value.length;
        progress(n / out.length);
      }
    } catch (x) { if (x.name === "AbortError") throw x; throw Object.assign(new Error("The download failed."), { retry: true }); }
    if (n !== out.length) throw Object.assign(new Error("The download was incomplete."), { retry: true });
    try { await cache?.put(url, new Response(out.slice())); } catch { /* quota or private mode */ }
    return out;
  }
  // while the download dialog is open the rest of the page is inert and focus returns afterwards
  function modal(on) {
    const rest = [document.querySelector(".top"), $("ctl"), $("vbar"), $("scrub"), ...[...$("viewer").children].filter((c) => c !== $("adv"))];
    if (on) S.prevFocus = document.activeElement;
    for (const el of rest) if (el) el.inert = on;
    if (!on) S.prevFocus?.focus?.();
  }
  async function loadAdvanced({ key, e }) {
    const name = S.model.name, box = $("adv"), bar = $("adv-bar"), cancel = $("adv-cancel"), retry = $("adv-retry");
    const total = (e.bytes / 1e6).toFixed(1);
    const view = (text, { progress = false, canRetry = false, close = false } = {}) => {
      $("adv-text").textContent = text;
      bar.hidden = !progress; retry.hidden = !canRetry;
      if (!progress) $("adv-size").textContent = "";
      cancel.textContent = close ? "Close" : "Cancel";
      if (box.hidden) modal(true);
      box.hidden = false;
      (retry.hidden ? cancel : retry).focus();
    };
    let bytes;
    try {
      for (;;) {
        const ctl = new AbortController();
        cancel.onclick = () => ctl.abort();
        try {
          bytes = await fetchAdvanced(e, ctl.signal, (f) => {
            if (box.hidden) view("You requested a run with an advanced setup. Please wait while the advanced environment is set up.", { progress: true });
            setBar(bar, f);
            $("adv-size").textContent = `${(f * total).toFixed(1)} of ${total} MB`;
          });
          break;
        } catch (x) {
          if (x.name === "AbortError") throw x;
          view(x.message + (x.retry ? " Check your connection and try again." : ""), { canRetry: x.retry, close: true });
          await new Promise((go, stop) => { retry.onclick = go; cancel.onclick = () => stop(x); });
        }
      }
      if (!box.hidden) view("Starting the model");
      const cs = isCS(S.model) ? { charge: S.charge, spin: S.spin } : {};
      S.modelReady = call("set_model", { name, bytes, ...cs }, [bytes.buffer]).catch((x) => { showError(x); throw x; });
      const r = await S.modelReady;
      S.advLoaded = key;
      if (Array.isArray(r?.species)) S.species = r.species;
      modelInfo();
      chargeHint();
    } finally { box.hidden = true; modal(false); }
  }

  async function run(again) {
    const auto = again === true;
    clearError();
    if (!auto) S.forceEls = null;
    if (!S.struct) { showError(new Error("Load or build a structure first.")); return; }
    S.anWhy = "";
    const miss = S.linkCode ? [] : uncovered(S.elements);
    if (miss.length) { showError(new Error(`${S.model.name} does not cover ${miss.join(", ")}. Pick another model.`)); return; }
    if (S.linkCode) {
      S.linkCode = false;
      document.dispatchEvent(new CustomEvent("tabpick", { detail: { key: "pg-task-tab", label: "Code" } }));
      $("code").focus();
      return;
    }
    const need = needAdvanced();
    if (!need && S.advLoaded && !S.model.adv && !advWant()) {
      S.advLoaded = null;
      S.modelReady = modelCall(S.model).catch((x) => { showError(x); throw x; });
    }
    if (need) {
      S.advBusy = true; refreshButtons();
      try { await loadAdvanced(need); }
      catch (e) {
        if (e.name !== "AbortError") showError(auto ? new Error(`${e.message} It is needed for ${S.forceEls.join(", ")}.`) : e);
        return;
      }
      finally { S.advBusy = false; refreshButtons(); }
    }
    try { await S.modelReady; } catch (e) { showError(e); return; }
    stopSpin();
    S.running = true; S.stopping = false;
    resetResults();
    S.viewer?.clear();
    S.runTask = S.task;
    S.t0 = performance.now();
    refreshButtons();
    const bar = $("run-bar"); bar.hidden = false; setIndet(bar);
    const extra = {};
    let value = null, retry = null;
    try {
      if (isCS(S.model) && (await S.csPending) === false) throw new Error($("m-cs-hint").textContent);
      const msg = { code: $("code").value };
      // analyses need the unchanged MD script at constant cell; anything else records nothing
      const why = !(S.task === "md" || /\base\.md\b/.test(msg.code)) ? ""
        : S.task !== "md" || S.dirty ? "Analysis needs an MD run of the generated script, without manual changes."
        : /MTKNPT\(/.test(msg.code) ? "No analysis for NPT runs, where the cell changes." : "";
      S.anWhy = why;
      msg.record = !why;
      // a dragged end point belongs to the loaded structure, so that one is the start again
      if (S.task === "neb" && S.finalFile?.positions) await call("structure", { source: "file", name: "initial.extxyz", text: extxyz(S.initial) });
      if (S.task === "neb" && S.finalFile) await call("structure", { source: "file", role: "final", name: S.finalFile.name, bytes: S.finalFile.bytes.slice(0) });
      value = await call("run", msg);
      if (value && typeof value === "object") Object.assign(extra, value);
      $("run-text").textContent = S.stopping ? "Stopped." : "Done.";
    } catch (e) {
      const ae = S.advanced[S.model.name]?.elements, ok = new Set(basicElements());
      if (!auto && e.missing?.length && ae && e.missing.every((x) => !ok.has(x) && ae.includes(x))) retry = e.missing;
      else if (e.restart) { await S.restarting; $("run-text").textContent = "Stopped (the run was restarted)."; }
      else {
        showError(e.missing?.length ? new Error(`${S.model.name} does not cover ${e.missing.join(", ")}. Pick another model.`) : e);
        $("run-text").textContent = "";
      }
    }
    clearTimeout(S.killTimer);
    S.running = false;
    if (retry) {
      // a script reached elements only the advanced file has: load it and run again once
      S.forceEls = retry;
      bar.hidden = true;
      resetResults(); S.viewer?.clear();
      refreshButtons();
      return run(true);
    }
    if (value?.stats) onStats(value.stats);
    flush();
    bar.hidden = true;
    for (const k of ["stats", "time_ps", "ok", "stopped", "record"]) delete extra[k];
    refreshButtons();
    fillProps(extra);
    paintStats();
    if (S.nframes > 1) { S.follow = true; syncFrame(S.nframes - 1); }
    if (S.band) jumpToStep(S.band.reduce((a, b) => (b.energy > a.energy ? b : a)).props.step);     // a NEB opens at its top image
    if (S.runTask === "relax" && S.params.relax.cell && S.last?.pbc?.every(Boolean) && !(S.struct?.pbc || []).every(Boolean)) {
      const c = S.last.cell;
      $("s-info").innerHTML = $("s-info").innerHTML.replace(/non-periodic|partly periodic/, "periodic").replace(/, cell .*? Å/, `, cell ${[0, 1, 2].map((i) => Math.hypot(c[3 * i], c[3 * i + 1], c[3 * i + 2]).toFixed(2)).join(" × ")} Å`);
    }
    ({ vibrations: showVib, eos: showEos, phonons: showPhonons, elastic: showElastic, saddle: showSaddle, adsorption: showAdsorption })[S.runTask]?.(S.results[S.runTask]);
    if (S.runTask === "md" || S.anWhy) showAnalysis(value);
  }
  function stop() {
    S.stopping = true;
    call("stop").catch(() => {});
    $("stop").disabled = true; $("run-text").textContent = "Stopping";
    clearTimeout(S.killTimer);
    S.killTimer = setTimeout(() => { S.restarting = restartWorker(); }, 3000);
  }
  // user code that never yields cannot see the stop flag: replace the worker and bring it back to the current state
  function spawnWorker() {
    S.worker = new Worker(URLS.worker);
    S.worker.onmessage = onMessage;
    S.worker.onerror = (e) => { showError(new Error(e.message || "The worker stopped unexpectedly.")); $("load-text").textContent = ""; };
  }
  async function restartWorker() {
    S.muted = true;
    S.worker.onmessage = S.worker.onerror = null;
    S.worker.terminate();
    epoch++;
    for (const p of S.pending.values()) p.rej(restartError());
    S.pending.clear();
    chain = Promise.resolve();
    try {
      spawnWorker();
      const init = await call("init", { base: base.href });
      if (init.threads && threadsOf()) await call("set_threads", { n: threadsOf() });
      if (init.gpu && S.compute === "gpu") await applyCompute();
      const m = S.model;
      S.advLoaded = null; S.species = null;
      if (m && !m.adv) {
        S.modelReady = modelCall(m);
        const r = await S.modelReady;
        if (Array.isArray(r?.species)) S.species = r.species;
      } else S.modelReady = Promise.resolve();
      if (S.initial) await call("structure", { source: "file", name: "restart.xyz", text: extxyz(S.initial) });
    } catch (e) { showError(e); } finally { S.muted = false; }
  }

  function showVib(r) {
    $("vib").hidden = !r?.modes;
    if (!r?.modes) return;
    const modes = r.modes.map((m) => ({ i: m.index, cm: Math.abs(m.cm1), imag: !!m.imaginary, rigid: !!m.rigid, thz: Math.abs(m.thz) }));
    const vib = (S.vib = { modes, zpe: r.zpe_eV, rigid: r.n_rigid ?? 0, nimag: r.n_imaginary ?? 0 });
    const dos = r.dos?.x_cm1?.length ? { x: r.dos.x_cm1, y: r.dos.y_cm1 } : null;
    $("vib-sum").textContent = [`${vib.modes.length} modes`, vib.rigid && `${vib.rigid} rigid motions`, vib.nimag && `${vib.nimag} imaginary`,
      vib.zpe != null && `zero-point energy ${vib.zpe.toFixed(4)} eV`].filter(Boolean).join(", ");
    $("vib-table").tBodies[0].innerHTML = vib.modes.map((m, k) => `<tr data-k="${k}" class="${m.imag ? "imag" : m.rigid ? "rigid" : ""}" tabindex="0"><td>${m.i}</td><td>${m.cm.toFixed(1)}${m.imag ? "i" : ""}</td><td>${m.thz.toFixed(3)}${m.imag ? "i" : ""}</td></tr>`).join("");
    $("vib-spec").replaceChildren();
    S.vibSpec = window.ilmlipPlots.spectrum($("vib-spec"), { lines: vib.modes.map((m) => ({ x: m.imag ? -m.cm : m.cm, imag: m.imag, rigid: m.rigid })), curve: dos, onpick: playMode });
    $("vib-table").tBodies[0].onclick = (e) => { const tr = e.target.closest("tr"); if (tr) playMode(+tr.dataset.k); };
    $("vib-table").tBodies[0].onkeydown = (e) => { const tr = e.target.closest("tr"); if (tr && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); playMode(+tr.dataset.k); } };
  }
  async function playMode(k) {
    const m = S.vib?.modes[k];
    if (!m) return;
    S.vibSpec?.select(k);
    $("vib-table").tBodies[0].querySelectorAll("tr").forEach((tr) => tr.classList.toggle("on", +tr.dataset.k === k));
    if (await animate(m.i)) $("vib-back").hidden = false;
  }
  async function animate(i) {
    try {
      const frames = await call("call", { fn: "vib_frames", args: [i, 0.5, 12] });
      if (!frames?.length) throw new Error("This build does not provide mode animations.");
      S.nframes = frames.length; S.fsteps = []; S.follow = false;      // no plot marker follows a mode
      await S.viewer?.setFrames(frames);
      setSlider(0);
      S.viewer?.setFps?.(24); S.viewer?.setLoop?.(true); S.viewer?.play?.();
      return true;
    } catch (e) { showError(e); return false; }
  }
  function showStill(f) {
    S.viewer?.pause?.();
    if (f) { S.nframes = 1; S.fsteps = [0]; S.viewer?.setFrames([f]); setSlider(0); }
  }
  const saddleMode = (playing) => { $("sa-mode").textContent = playing ? "Back to the saddle structure" : "Show the imaginary mode"; $("sa-mode").dataset.on = playing ? 1 : ""; };

  function showEos(r) {
    $("eos").hidden = !r;
    if (!r) return;
    const fit = EOS_FITS.find((f) => f[0] === r.eos)?.[1] ?? r.eos;
    const steps = r.v.map((_, i) => i + 1);
    S.plots.eos = window.ilmlipPlots.eos($("eos-plot"), { v: r.v, e: r.e, steps, curve: r.curve, v0: r.v0_atom, e0: r.e0_atom, onpick: jumpToStep });
    S.plots.eos.pickable = true;
    S.plots.eos.mark(S.fsteps[+$("frame").value]);
    const rows = [["Fit", r.rms != null ? `${fit}, rms ${(1000 * r.rms).toPrecision(2)} meV/atom` : fit]];
    if (r.v0 != null) {
      rows.push(["Volume V0", `${r.v0.toFixed(3)} Å³ (${r.v0_atom.toFixed(3)} Å³/atom)`],
        ["Energy E0", `${r.e0.toFixed(4)} eV (${r.e0_atom.toFixed(5)} eV/atom)`],
        ["Bulk modulus B", `${r.B_GPa.toFixed(1)} GPa (${r.B_eV.toFixed(4)} eV/Å³)`],
        r.a0 != null ? [`Lattice constant a0 (${{ CUB: "cubic", FCC: "fcc", BCC: "bcc" }[r.lattice]})`, `${r.a0.toFixed(4)} Å`] : ["Cell scale", `${r.scale.toFixed(4)} of the input cell`]);
    }
    rows.push(["Pressure at the input cell", r.pressure_GPa != null ? `${r.pressure_GPa.toFixed(2)} GPa` : "not available (the model has no stress)"]);
    tableRows("eos-table", rows);
    showNote("eos-note", r.notes.join(" "));
    S.csv.eos = () => "volume_A3,energy_eV\n" + r.v.map((v, i) => `${v * r.n_atoms},${r.e[i] * r.n_atoms}`).join("\n") + "\n";
  }

  function showPhonons(r) {
    $("ph").hidden = !r;
    if (!r) return;
    $("ph-plot").replaceChildren();
    if (r.structure) structInfo(r.structure);
    S.plots.ph = window.ilmlipPlots.bands($("ph-plot"), r);
    $("ph-sum").textContent = `${r.n_atoms} atoms in the cell, ${r.supercell.join("×")} supercell, frequencies ${r.f_min.toFixed(2)} to ${r.f_max.toFixed(2)} THz`;
    showNote("ph-note", r.notes.join(" "));
    S.csv.ph = () => "q_path,mode,frequency_THz\n" + r.bands.flatMap((b, m) => b.map((f, i) => `${r.x[i]},${m},${f}`)).join("\n") + "\n";
  }
  function showElastic(r) {
    $("el").hidden = !r;
    if (!r) return;
    const g = (v) => v.toFixed(1);
    $("el-matrix").tBodies[0].innerHTML = r.C.map((row) => `<tr>${row.map((v) => `<td>${Math.abs(v) < 0.05 ? "0" : g(v)}</td>`).join("")}</tr>`).join("");
    const rows = [["Stability (Born)", r.stable ? "stable: all eigenvalues of C are positive" : "unstable: C is not positive definite"]];
    if (r.cubic) rows.push(["Cubic constants", `C11 = ${g(r.cubic.C11)}, C12 = ${g(r.cubic.C12)}, C44 = ${g(r.cubic.C44)} GPa, Zener ratio ${r.cubic.zener.toFixed(2)}`]);
    if (r.stable) rows.push(["Bulk modulus B", `${g(r.B)} GPa (Voigt ${g(r.B_V)}, Reuss ${g(r.B_R)})`], ["Shear modulus G", `${g(r.G)} GPa (Voigt ${g(r.G_V)}, Reuss ${g(r.G_R)})`],
      ["Young's modulus E", `${g(r.E)} GPa`], ["Poisson ratio", r.nu.toFixed(3)]);
    tableRows("el-table", rows);
    showNote("el-note", r.notes.join(" "));
    S.csv.el = () => r.C.map((row) => row.join(",")).join("\n") + "\n";
  }

  function showSaddle(r) {
    $("sa").hidden = !r;
    if (!r) return;
    const neg = r.n_negative;
    const rows = [["Status", r.converged ? `converged after ${r.steps} steps` : `not converged after ${r.steps} steps`],
      ["Energy relative to the start", `${r.energy >= 0 ? "+" : ""}${r.energy.toFixed(4)} eV`]];
    if (r.eigenvalues) rows.push(["Negative modes", `${neg}${neg === 1 ? " (a first-order saddle point)" : ""}`], ["Lowest eigenvalue", `${r.eigenvalues[0].toFixed(3)} eV/Å²`]);
    if (r.imag_cm1 != null) rows.push(["Imaginary frequency", `${r.imag_cm1.toFixed(1)}i cm⁻¹`]);
    tableRows("sa-table", rows);
    $("sa-mode").hidden = r.imag_cm1 == null;
    saddleMode(false);
    showNote("sa-note", !r.converged ? "The search stopped before reaching fmax: raise the steps or start closer to the saddle point." : r.eigenvalues && neg !== 1 ? "A transition state has exactly one negative mode. Start closer to it or set a direction." : "");
    S.csv.sa = () => "eigenvalue_eV_per_A2\n" + (r.eigenvalues ?? []).join("\n") + "\n";
  }

  function showAdsorption(r) {
    $("ad").hidden = !r;
    if (!r) return;
    const rows = [["Adsorption energy", r.e_ads], ["Slab + molecule", r.total], ["Slab", r.slab], ["Molecule", r.molecule]];
    $("ad-table").tBodies[0].innerHTML = rows.map(([k, v], i) => {
      const text = `${v.toFixed(4)} eV`;
      return `<tr><th scope="row">${k}</th><td>${i ? text : `<strong>${text}</strong>`}</td></tr>`;
    }).join("");
    S.csv.ad = () => "quantity,energy_eV\n" + rows.map(([k, v]) => `${k},${v}`).join("\n") + "\n";
    showNote("ad-note", r.converged ? "" : "Not every relaxation reached fmax: raise the max steps.");
  }

  // MD analysis: nothing is computed until asked for; the worker holds the recorded run
  function clearAnalysis() {
    S.an = null;
    $("an-plots").replaceChildren();
    $("an-status").textContent = "";
    $("an-fit").hidden = $("an-tau").hidden = $("an-note").hidden = $("an-csv").hidden = true;
  }
  function showAnalysis(run) {          // run: the result of the run, null if it failed
    const record = run?.record;
    $("an").hidden = false;
    S.record = record?.frames > 3 ? record : null;
    $("an-form").hidden = !S.record;
    $("an-tidy").hidden = !S.record || $("an-kind").value === "rdf";
    $("an-info").textContent = S.record
      ? `${record.frames} samples, ${+record.spacing_fs.toPrecision(3)} fs apart, ${+record.length_ps.toPrecision(3)} ps in total.`
      : S.anWhy || (!run ? "Nothing to analyse: the run ended with an error before it reported a trajectory."
        : !record ? "Nothing to analyse: the run recorded nothing. Reload the page, it may be running older files."
          : `Nothing to analyse: only ${record.frames} sample${record.frames === 1 ? " was" : "s were"} recorded, 4 are needed. Run more steps.`);
    clearAnalysis();
    analysisPairs();
  }
  function analysisPairs() {
    // H last: "O-H", the bond vector points from the first element to the second
    const kind = $("an-kind").value, els = [...(S.elements || [])].sort((a, b) => (a === "H") - (b === "H")), pairs = els.flatMap((a, i) => els.slice(i).map((b) => `${a}-${b}`));
    $("an-pair-box").hidden = kind !== "rotation";
    $("an-tidy").hidden = kind === "rdf";      // the RDF is ASE's
    $("an-pair").innerHTML = pairs.map((p) => `<option value="${p}">${p}</option>`).join("");
    if (kind === "rotation" && pairs.includes("O-H")) $("an-pair").value = "O-H";
  }
  async function computeAnalysis() {
    const kind = $("an-kind").value, skip = Number($("an-skip").value) || 0, pair = kind === "rotation" ? $("an-pair").value : "";
    const [a, b] = pair ? pair.split("-") : [null, null];
    clearAnalysis();
    clearError();
    $("an-status").textContent = "Computing…";
    $("an-go").disabled = true;
    const mine = (S.anSeq = (S.anSeq || 0) + 1), record = S.record;
    try {
      const r = await call("call", { fn: "analyse", args: [kind, skip, a, b] });
      if (mine === S.anSeq && record === S.record) drawAnalysis(kind, r);
      $("an-status").textContent = "";
    } catch (e) { $("an-status").textContent = "Failed, see the message."; showError(e); }
    $("an-go").disabled = S.running;
  }
  const RDF_SHOWN = [0.5, 6];      // Å
  function drawAnalysis(kind, r) {
    const spec = { msd: ["MSD", "Å²", "lag time (ps)"], vacf: ["Velocity autocorrelation", "", "lag time (ps)"],
      rotation: ["", "", "lag time (ps)"], rdf: ["g(r)", "", "r (Å)"] }[kind];
    S.an = { kind, r, plots: r.series.map(([name, y]) => {
      const p = window.ilmlipPlots.create($("an-plots"), { title: spec[0] ? `${spec[0]}, ${name}` : name, unit: spec[1], xlabel: spec[2], last: false, onrange: kind === "msd" ? moveFit : null, xlim: kind === "rdf" ? RDF_SHOWN : null });
      const from = kind === "rdf" ? r.x.findIndex((x) => x > RDF_SHOWN[0] - 1e-6) : 0;     // the CSV keeps all
      p.add(r.x.slice(from), y.slice(from));
      return p;
    }) };
    $("an-csv").hidden = false;
    const notes = [];
    if (kind === "msd") {
      $("an-fit").hidden = false;
      const last = r.x.length - 1, i0 = Math.min(Math.round(0.1 * last), last - 3);
      S.an.fit = [i0, Math.max(Math.round(0.5 * last), i0 + 3)];
      fitMsd();
    }
    if (r.note) notes.push(r.note);
    if (kind === "rdf" && S.struct?.vacuum) notes.push("The cell has vacuum: g(r) is normalised by the whole cell volume, so it does not tend to 1.");
    if (kind === "vacf" && S.record.spacing_fs > 3 && S.elements.includes("H")) notes.push(`Samples ${S.record.spacing_fs.toFixed(1)} fs apart are too coarse for the vibrations of H: run fewer steps.`);
    if (kind === "rotation") {
      $("an-tau").hidden = false;
      const rows = [["Bonds (fixed from the first frame)", r.bonds], ...r.decay.map((t, i) => [`1/e time of C${i + 1}`, t == null ? "not reached" : `${+t.toPrecision(3)} ps`])];
      tableRows("an-tau", rows);
    }
    showNote("an-note", notes.join(" "));
  }
  // move one of the two fit lines; at least four samples lie from one to the other
  function moveFit(k, i) {
    const f = S.an.fit, last = S.an.r.x.length - 1;
    f[k] = k ? Math.min(last, Math.max(f[0] + 3, i)) : Math.max(0, Math.min(f[1] - 3, i));
    fitMsd();
  }
  // least-squares line through each MSD between the two ticks
  function fitMsd() {
    const { x, series } = S.an.r, [i0, i1] = S.an.fit, still = [];
    const ids = Array.from({ length: i1 - i0 + 1 }, (_, i) => i0 + i);
    S.an.d = series.map(([name, y], k) => {
      const mean = (v) => ids.reduce((s, i) => s + v[i], 0) / ids.length, mx = mean(x), my = mean(y);
      const slope = ids.reduce((s, i) => s + (x[i] - mx) * (y[i] - my), 0) / ids.reduce((s, i) => s + (x[i] - mx) ** 2, 0);
      S.an.plots[k].range(i0, i1, [my + slope * (x[i0] - mx), my + slope * (x[i1] - mx)]);
      if (y[i1] < 1) still.push(name);
      return [name, slope / 6];
    });
    const rows = [["Fit range", `${+x[i0].toPrecision(3)} to ${+x[i1].toPrecision(3)} ps`], ...S.an.d.map(([k, v]) => [`D (${k})`, `${+v.toPrecision(3)} Å²/ps`])];
    tableRows("an-d", rows);
    showNote("an-note", still.length ? `The MSD of ${still.join(", ")} is still below 1 Å²: D is not meaningful, run longer.` : "");
  }
  function analysisCsv() {
    const { kind, r, d, fit } = S.an;
    const head = kind === "msd" ? `# D = slope / 6 from ${r.x[fit[0]]} to ${r.x[fit[1]]} ps: ${d.map(([n, v]) => `D(${n}) = ${v} A^2/ps`).join(", ")}\n` : "";
    return head + [kind === "rdf" ? "r_A" : "lag_ps", ...r.series.map(([n]) => n)].join(",") + "\n" + r.x.map((x, i) => [x, ...r.series.map(([, y]) => y[i])].join(",")).join("\n") + "\n";
  }

  function save(blob, name) {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  async function download(fmt) {
    clearError();
    try {
      const v = await call("export", { format: fmt });
      save(new Blob([v], { type: "application/octet-stream" }), fmt === "poscar" ? "POSCAR" : `ilmlip.${fmt}`);
    } catch (e) { showError(e); }
  }

  const fileStem = () => {
    return `ilmlip_${S.struct?.formula || "structure"}_${S.task}`;
  };
  async function snapshotB64() {
    const bmp = await createImageBitmap(await S.viewer.snapshot());
    const k = Math.min(1, 900 / bmp.width);
    const c = Object.assign(document.createElement("canvas"), { width: Math.round(bmp.width * k), height: Math.round(bmp.height * k) });
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    return c.toDataURL("image/png").split(",")[1];
  }
  async function exportRun(fmt) {
    clearError();
    if (!S.initial) return;
    try {
      const cs = isCS(S.model) && !S.demo;
      const image = fmt === "ipynb" ? await snapshotB64().catch(() => null) : null;
      const link = shareUrl();      // of the setup as it is now
      const text = await call("export_script", { fmt, code: $("code").value, model: S.demo ? null : S.model.own ? S.model.file : S.model.name,
        charge: cs ? S.charge : null, spin: cs ? S.spin : null, start: extxyz(S.initial), title: `ILMlip ${S.task}`,
        image, page: (await link).url, page_note: (await link).note && "The structure is too large to embed in the link, so load it by hand." });
      save(new Blob([text], { type: fmt === "py" ? "text/x-python" : "application/x-ipynb+json" }), `${fileStem()}.${fmt}`);
    } catch (e) { showError(e); }
  }

  function state() {
    const s = { m: S.model?.name, t: S.task, p: S.params[S.task] };
    // an automatic time step is not stored; u marks a typed one
    if (S.task === "md") {
      s.p = { ...s.p };
      if (S.userDt) s.u = 1; else delete s.p.timestep;
      // the log interval is the only setting that changes no result: left out at its default
      if (s.p.every === defaults(TASKS.md.fields).every) delete s.p.every;
    }
    if (isCS(S.model)) s.q = [S.charge, S.spin];
    if (S.buildSpec) s.s = S.buildSpec;
    if (S.dirty) s.c = $("code").value;
    if (S.compute === "gpu") s.g = S.gpuForce ? 2 : 1;
    return s;
  }
  // After the #: "z." and the deflated JSON in base64url. Older links, and browsers without CompressionStream,
  // have the percent-encoded JSON itself.
  const LINK_MAX = 2e5, JSON_MAX = 1e6;      // what a compressed link may hold, and may unpack to
  async function pipe(bytes, stream) {
    const reader = new Blob([bytes]).stream().pipeThrough(stream).getReader(), parts = [];
    for (let n = 0; ;) {
      const { done, value } = await reader.read();
      if (done) return new Blob(parts);
      if ((n += value.length) > JSON_MAX) { reader.cancel(); throw new Error("link too large"); }
      parts.push(value);
    }
  }
  async function hashOf(s) {
    const json = JSON.stringify(s);
    try {
      const packed = await pipe(new TextEncoder().encode(json), new CompressionStream("deflate-raw"));
      let bin = "";
      for (const b of new Uint8Array(await packed.arrayBuffer())) bin += String.fromCharCode(b);
      const h = "z." + btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      if (h.length <= LINK_MAX) return h;
    } catch { /* no CompressionStream, or more than a link can unpack to */ }
    // parentheses are legal in a fragment but end a markdown link
    return encodeURIComponent(json).replace(/\(/g, "%28").replace(/\)/g, "%29");
  }
  function updateHash() {
    clearTimeout(S.hashTimer);
    const seq = ++S.hashSeq;     // compressing takes a moment: only the newest may reach the address bar
    S.hashTimer = setTimeout(async () => {
      // with a molecule from SMILES the address carries the atoms: a reload must not depend on a new lookup
      const st = state(), x = S.struct?.adsorbed && S.initial ? extxyz(S.initial) : "";
      if (x && x.length < 1e5) { st.x = x; delete st.s; }
      const h = await hashOf(st);
      if (seq === S.hashSeq) history.replaceState(null, "", h.length < (st.x ? LINK_MAX : 3000) ? `#${h}` : location.pathname + location.search);
    }, 250);
  }
  async function readHash() {
    try {
      let t = location.hash.slice(1);
      if (t.startsWith("z.")) {
        if (t.length > LINK_MAX) return {};
        const bytes = Uint8Array.from(atob(t.slice(2).replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
        t = await (await pipe(bytes, new DecompressionStream("deflate-raw"))).text();
      } else t = decodeURIComponent(t);
      const h = JSON.parse(t);
      return h && typeof h === "object" ? h : {};
    } catch { return {}; }
  }
  async function shareUrl() {
    const s = state();
    let note = "";
    if ((!s.s || S.struct?.adsorbed) && S.initial) {
      const x = extxyz(S.initial);
      if (x.length < 6000) { s.x = x; delete s.s; } else if (!s.s) note = "The structure is too large for a link.";
    }
    return { url: `${location.origin}${location.pathname}${location.search}#${await hashOf(s)}`, note };
  }
  async function share() {
    const link = shareUrl();
    let copied = true;
    // Safari allows the clipboard only while the click is handled, so it gets a promise of the text
    try {
      await navigator.clipboard.write([new ClipboardItem({ "text/plain": link.then((l) => new Blob([l.url], { type: "text/plain" })) })]);
    } catch {
      try { await navigator.clipboard.writeText((await link).url); } catch { copied = false; }
    }
    $("share-note").textContent = `${copied ? "Link copied." : "Copy the address bar."} ${(await link).note}`.trim();
  }

  let previewTimer = 0;
  function runPreview() {
    clearTimeout(previewTimer);
    if (S.running) { S.buildPending = true; return; }
    if (action()) return;
    if ($("b-fields")._bad?.size) { setStatus("Fix the highlighted field."); return; }
    build(buildSpec());
  }
  function schedulePreview() {
    clearTimeout(previewTimer);
    if (!S.ready) return;
    if (S.running) { S.buildPending = true; return; }
    S.bseq++;
    if (action()) { setStatus(`Press ${action()}.`); return; }
    previewTimer = setTimeout(runPreview, 400);
  }
  function renderBuild() {
    const kind = S.buildKind, vals = S.buildVals[kind];
    const setField = (key, value) => {
      vals[key] = value;
      const el = $("b-fields").querySelector(`[data-key="${key}"] :is(input, select)`);
      if (el) el.value = value;
    };
    const changed = (key) => {
      if ((key === "name" || key === "crystalstructure") && (kind === "bulk" || kind === "surface")) {
        const cmp = kind === "bulk" && COMPOUND[vals.name];
        const untouched = vals.a === (S.pre[kind]?.a ?? "");
        const setA = (a) => { setField("a", a); S.pre[kind] = { a }; };
        if (key === "name") {
          if (cmp) { setField("crystalstructure", cmp[0]); setA(cmp[1]); }
          else if (LATTICE[vals.name]) setField("crystalstructure", LATTICE[vals.name]);
        }
        const ref = REFERENCE[vals.name];
        if (!cmp && untouched) setA(ref && ref[0] === vals.crystalstructure ? ref[1] : "");
      }
      if (kind === "database") $("b-results").replaceChildren();
      S.needLookup = false; S.oldSpec = null;
      lookupUi();
      buildNotes();
      refreshButtons();
      schedulePreview();
    };
    const repeatField = (f) => kind === "database" && f.key === "repeat";
    renderFields($("b-fields"), BUILD[kind].fields.filter((f) => !repeatField(f)), vals, changed);
    renderFields($("b-repeat"), BUILD[kind].fields.filter(repeatField), vals, () => {
      clearTimeout(previewTimer);
      if (!$("b-repeat")._bad.size) previewTimer = setTimeout(showEntry, 250);     // applies on every change
    });
    $("b-fields").querySelector('[data-key="a"] input')?.setAttribute("placeholder", "estimated");
    lookupUi();
    buildNotes();
    refreshButtons();
  }
  function buildNotes() {
    const kind = S.buildKind, v = S.buildVals[kind], box = $("b-fields");
    box.querySelectorAll(".note").forEach((n) => n.remove());
    box._bad.delete("extra");
    const add = (key, text) => { const r = box.querySelector(`[data-key="${key}"]`); if (r) r.insertAdjacentHTML("beforeend", `<small class="note">${esc(text)}</small>`); };
    const compound = kind === "bulk" && /[A-Z][a-z]?.*[A-Z]/.test(v.name);
    if (kind === "surface" || kind === "bulk") {
      const nat = LATTICE[v.name];
      if (nat && nat !== v.crystalstructure && !v.a && !compound) add("crystalstructure", `${v.name} is ${nat} in nature; set the lattice constant for ${v.crystalstructure}.`);
    }
    if (kind === "surface" && v.miller.every((k) => !k)) { add("miller", "The indices must not all be zero."); box._bad.add("extra"); }
    if (kind === "database" && v.db === "mc3d") add("db", "Structures taken from experimental databases, then relaxed with DFT.");
    if (compound && !v.a) { add("a", "A compound needs the lattice constant."); box._bad.add("extra"); }
  }
  function dragging(on) { $("drop").hidden = !on; }
  function wire() {
    $("pick").onclick = () => $("file").click();
    $("file").onchange = (e) => { if (e.target.files[0]) loadFile(e.target.files[0]); e.target.value = ""; };
    $("paste-go").onclick = () => $("paste").value.trim() && loadText($("paste").value);
    $("t-form").addEventListener("click", (e) => {
      const id = e.target.closest("button")?.id;
      if (id === "final-set") enterFinal(); else if (id === "final-use") useFinal(); else if (id === "final-cancel") S.finalMode ? leaveFinal() : setDirection("");
    });
    $("b-lookup").onclick = () => {
      if (S.oldSpec) build(S.oldSpec, true);
      else if (S.buildKind === "database") searchDatabase();
      else build(buildSpec(), !EDIT.has(S.buildKind) || !!S.buildVals[S.buildKind].adsorbate);
    };
    $("build").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.matches("input[type=text], input[type=number]")) { e.preventDefault(); if (action()) { if (!$("b-lookup").disabled) $("b-lookup").click(); } else runPreview(); } });
    $("build").innerHTML = `<div class="fld"><label for="b-kind">Preset</label><select id="b-kind">${Object.entries(BUILD).map(([k, b]) => `<option value="${k}">${b.label}</option>`).join("")}</select></div><div id="b-fields"></div>`;
    $("b-kind").value = S.buildKind;
    $("b-kind").onchange = (e) => { S.needLookup = false; S.oldSpec = null; S.buildKind = e.target.value; renderBuild(); schedulePreview(); };
    $("build-box").addEventListener("toggle", () => { if ($("build-box").open) schedulePreview(); });
    renderBuild();
    updateKinds();
    $("task").innerHTML = Object.entries(TASKS).map(([k, t]) => `<option value="${k}">${t.label}</option>`).join("");
    $("task").onchange = (e) => pickTask(e.target.value);
    $("task").querySelector('[value="adsorption"]').hidden = true;
    $("t-tabs").append(site.tabBar(["Settings", "Code"], "pg-task-tab", (l) => { $("t-form").hidden = l !== "Settings"; $("t-code").hidden = l !== "Code"; }));
    $("code").addEventListener("input", () => { S.linkCode = false; $("c-warn").hidden = true; S.dirty = true; $("code-reset").hidden = false; paintCode(); updateHash(); });
    $("code").addEventListener("scroll", (e) => { const p = $("ed").querySelector("pre"); p.scrollTop = e.target.scrollTop; p.scrollLeft = e.target.scrollLeft; });
    $("code").addEventListener("keydown", (e) => {
      if (e.key === "Escape") $("run").focus();   // keyboard users can leave the editor
    });
    $("code-reset").onclick = () => { S.linkCode = false; $("c-warn").hidden = true; S.dirty = false; $("code-reset").hidden = true; requestTemplate(); };
    $("code-copy").onclick = async () => { try { await navigator.clipboard.writeText($("code").value); $("code-copy").textContent = "Copied"; } catch { $("code").select(); } setTimeout(() => ($("code-copy").textContent = "Copy code"), 1500); };
    $("run").onclick = run;
    $("stop").onclick = stop;
    $("reset").onclick = resetAll;
    document.querySelectorAll("[data-fmt]").forEach((b) => (b.onclick = () => download(b.dataset.fmt)));
    $("share").onclick = share;
    $("photo").onclick = async (ev) => {
      try {
        const all = ev.ctrlKey || ev.metaKey ? "bare" : ev.shiftKey;      // all frames in one image: shift, or ctrl without sticks on the moving atoms
        const png = await S.viewer?.photo(all);
        if (!(png instanceof Blob)) throw new Error("Saving an image needs the 3D view (WebGL 2).");
        save(png, `${fileStem()}${all === "bare" ? "_trails_nosticks" : all ? "_trails" : ""}.png`);
      } catch (e) { showError(e); }
    };
    let filming = false;
    $("photo").oncontextmenu = async (ev) => {
      ev.preventDefault();
      const film = !filming && S.viewer?.film?.();
      if (!film?.shot) return;
      filming = true;
      const name = `${fileStem()}.gif`;
      try { save(await (await import(new URL("gif.js" + V, base))).gif(film), name); }
      catch (e) { showError(e); } finally { filming = false; }
    };
    $("export-py").onclick = () => exportRun("py");
    $("export-ipynb").onclick = () => exportRun("ipynb");
    $("model").onchange = (e) => {
      if (e.target.value !== OWN) return setModel(e.target.value);
      e.target.value = S.model?.name ?? "";
      $("own-file").click();
    };
    $("own-file").onchange = async (e) => {
      const f = e.target.files[0];
      e.target.value = "";
      if (!f) return;
      try { await addOwn(f); } catch (x) { showError(x); }
    };
    for (const [id, key, lo, hi] of [["m-charge", "charge", -20, 20], ["m-spin", "spin", 1, 21]]) {
      $(id).oninput = (e) => {
        const v = Number(e.target.value), ok = Number.isInteger(v) && v >= lo && v <= hi;
        e.target.classList.toggle("invalid", !ok);
        if (ok) { S[key] = v; chargeHint(); updateHash(); }
      };
    }
    $("sel-delete").onclick = () => editSelection("vacancy");
    $("sel-change").onsubmit = (e) => {
      e.preventDefault();
      const symbol = $("sel-symbol").value.trim(), bad = checkSymbol(symbol);
      if (bad) showError(new Error(bad)); else editSelection("substitute", { symbol });
    };
    $("v-style").onchange = (e) => S.viewer?.setStyle(e.target.value);
    for (const [id, fn] of [["v-forces", "showForces"], ["v-cell", "showCell"]]) {
      $(id).onclick = (e) => {
        const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
        e.currentTarget.setAttribute("aria-pressed", on);
        S.viewer?.[fn](on);
      };
    }
    $("frame").oninput = (e) => { const i = +e.target.value; S.follow = i === +e.target.max; S.viewer?.setFrame(i); syncFrame(i); };
    for (const [k, name] of [["ph", "phonons"], ["el", "elastic"], ["sa", "saddle"], ["ad", "adsorption"], ["eos", "eos"]])
      $(`${k}-csv`).onclick = () => S.csv[k] && save(new Blob([S.csv[k]()], { type: "text/csv" }), `${name}.csv`);
    $("an-go").onclick = computeAnalysis;
    $("an-kind").onchange = () => { clearAnalysis(); analysisPairs(); };
    $("an-csv").onclick = () => S.an && save(new Blob([analysisCsv()], { type: "text/csv" }), `${S.an.kind}.csv`);
    $("neb-saddle").onclick = saddleFromImage;
    $("vib-back").onclick = () => {
      showStill(S.initial ?? S.last);
      $("vib-back").hidden = true;
    };
    $("sa-mode").onclick = async () => {
      if (!$("sa-mode").dataset.on) { if (await animate(0)) saddleMode(true); }
      else { showStill(S.last); saddleMode(false); }
    };
    $("start").onclick = start;

    let depth = 0;
    const v = $("viewer");
    const hasFile = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
    v.addEventListener("dragenter", (e) => { if (hasFile(e)) { depth++; dragging(true); e.preventDefault(); } });
    v.addEventListener("dragover", (e) => { if (hasFile(e)) e.preventDefault(); });
    v.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; dragging(false); } });
    v.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; dragging(false); const f = e.dataTransfer.files[0]; if (f) loadFile(f); });
    for (const t of ["pointerdown", "wheel", "keydown"]) v.addEventListener(t, stopSpin, { passive: true });
    document.addEventListener("dragover", (e) => { if (hasFile(e)) e.preventDefault(); });
    document.addEventListener("drop", (e) => { if (hasFile(e) && !v.contains(e.target)) e.preventDefault(); });
    document.addEventListener("paste", (e) => {
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || !S.ready) return;
      const text = e.clipboardData?.getData("text");
      if (text && /^\s*(\d+\s*\n|data_|HETATM|ATOM )/.test(text)) { e.preventDefault(); loadText(text); }
    });
    scheme.addEventListener?.("change", () => S.viewer?.setDark?.(scheme.matches));
  }

  // One Compute select: CPU thread counts (only with a threaded engine; the choice is kept for the next visit)
  // and, where the worker found a WebGPU adapter, the GPU. The worker times the GPU readout against the CPU
  // at the first step and falls back with a note. GPU is kept in the link as g=1; it leaves threads on auto.
  const threadsOf = () => { const v = $("compute").value; return v.startsWith("cpu") ? +v.slice(3) || 0 : 0; };
  function setupCompute(init, want) {
    S.gpu = init.gpu || null;
    const cores = Math.min(8, navigator.hardwareConcurrency || 1);
    // WebKit (Safari, every iOS browser): just CPU (auto threads) and GPU
    const plain = /AppleWebKit/.test(navigator.userAgent) && !/Chrome|Chromium|Android/.test(navigator.userAgent);
    const opts = init.threads && !plain ? [1, 2, 4, 8].filter((n) => n <= cores) : [];
    const o = (v, t) => `<option value="${v}">${t}</option>`;
    $("compute").innerHTML = o("cpu", plain ? "CPU" : init.threads ? `CPU, auto (${cores} thread${cores > 1 ? "s" : ""})` : "CPU (wasm)")
      + opts.map((n) => o("cpu" + n, `CPU, ${n} thread${n > 1 ? "s" : ""}`)).join("") + (S.gpu ? o("gpu", plain ? "GPU" : "GPU (WebGPU)") : "");
    let saved = 0;
    try { saved = +localStorage.getItem("pg-threads") || 0; } catch { /* private mode */ }
    $("compute").value = S.gpu && want ? "gpu" : opts.includes(saved) ? "cpu" + saved : "cpu";
    S.compute = $("compute").value === "gpu" ? "gpu" : "cpu";
    $("compute").onchange = () => {
      S.compute = $("compute").value === "gpu" ? "gpu" : "cpu";
      if (S.compute === "cpu" && init.threads) { try { localStorage.setItem("pg-threads", threadsOf()); } catch { /* private mode */ } }
      if (init.threads) call("set_threads", { n: threadsOf() }).catch(showError);
      if (S.gpu) { applyCompute(); updateHash(); paintStats(); }
    };
    $("compute-box").hidden = false;
    if (init.threads && threadsOf()) call("set_threads", { n: threadsOf() }).catch(showError);
    if (S.gpu) applyCompute();
  }
  async function applyCompute() {
    try {
      const r = await call("set_compute", { mode: S.compute, force: S.gpuForce });
      $("gpu-note").textContent = S.compute === "gpu" ? r.note : "";
    } catch (e) { showError(e); }
  }

  async function exists(url) {
    try { return (await fetch(url, { method: "HEAD" })).ok; } catch { return false; }
  }

  // the viewer starts with the page and shows the intro structure before any download
  function startViewer() {
    S.vp ??= (async () => {
      if (!(await exists(URLS.viewer))) return false;
      const { createViewer } = await import(URLS.viewer.href);
      S.viewer = await createViewer($("viewer"), { dark: scheme.matches, onEdit: editPositions, canEdit: () => !S.running });
      window.__pg = S;
      S.viewer.onFrame?.((i) => { if (S.nframes > 1) syncFrame(i); });
      S.viewer.onSelect?.(selectionUi);
      $("vbar").hidden = false;
      S.introF = introFrame();
      S.viewer.setFrames([S.introF]);
      if (!S.ready) spin();
      return true;
    })();
    return S.vp;
  }

  const INTRO_HTML = "A C<sub>60</sub> molecule inside a boron nitride nanotube. Run follows 1 ps at 300 K: the fullerene slowly turns and drifts in its cage while the wall atoms vibrate.";
  const introModel = () => S.models.find((m) => m.name === "OAM-XS-omat") || S.models.find((m) => !isCS(m)) || S.models[0];
  // fresh: also its model, MD parameters and caption, without running it
  async function loadIntro(fresh) {
    S.introF = S.introF ?? introFrame();
    const structure = { source: "file", name: "peapod.xyz", text: extxyz(S.introF) };
    if (!fresh) { await loadStructure(structure); return; }
    if (S.running) return;
    resetChargeSpin();
    S.buildSpec = null;
    const model = introModel().name;
    if (S.model?.name !== model) await setModel(model);
    else chargeHint();
    if (!(await loadStructure(structure))) return;
    $("v-style").value = "ball-stick"; S.viewer?.setStyle("ball-stick");
    S.task = "md";
    Object.assign(S.params.md, defaults(TASKS.md.fields), { timestep: 1, steps: 1000, every: 1 });
    $("run-text").innerHTML = INTRO_HTML;
    renderTask();
    spin();
    updateHash();
  }

  // back to the state of a fresh page load, without reloading the engine or models
  async function resetAll() {
    if (!S.ready || S.resetting) return;
    S.resetting = true; refreshButtons();
    try {
      if (S.running) { stop(); while (S.running) await new Promise((r) => setTimeout(r, 50)); }
      clearError(); stopSpin(); S.viewer?.pause?.();
      clearTimeout(S.hashTimer); S.hashSeq++;
      history.replaceState(null, "", location.pathname + location.search);
      S.task = "md"; S.dirty = false; S.buildSpec = null; S.userDt = false; S.finalFile = null; S.advLoaded = null;
      $("code-reset").hidden = true;
      for (const [k, t] of Object.entries(TASKS)) Object.assign(S.params[k], defaults(t.fields));
      resetChargeSpin();
      $("v-style").value = "ball-stick"; S.viewer?.setStyle("ball-stick");
      $("v-forces").setAttribute("aria-pressed", "false"); S.viewer?.showForces(false);
      $("v-cell").setAttribute("aria-pressed", "true"); S.viewer?.showCell(true);
      S.viewer?.resetView?.();
      renderTask();
      await setModel(introModel().name);
      await loadIntro(true);
    } finally { S.resetting = false; refreshButtons(); }
  }

  async function start() {
    $("start").hidden = true;
    $("load-bar").hidden = false; $("load-bar").classList.add("indet");
    $("load-text").textContent = "Starting";
    if (!(await exists(URLS.worker)) || !(await exists(URLS.viewer))) {
      $("gate-text").textContent = mock ? "The mock stack is missing from this build." : "The engine is not part of this build. Install ILMlip locally instead; see Get started.";
      $("load-bar").hidden = true; $("load-text").innerHTML = '<a href="getstarted.html">Get started</a>';
      return;
    }
    try {
      await startViewer();
      spawnWorker();
      const init = await call("init", { base: base.href });
      if (init.threads || init.gpu) { const g = (await readHash()).g; S.gpuForce = g === 2; setupCompute(init, g === 1 || g === 2); }
      const r = await call("models");
      S.models = r.models;
      S.demo = !!r.demo;
      S.advanced = r.advanced || {};
      for (const [name, e] of Object.entries(S.advanced)) if (!S.models.some((m) => m.name === name)) S.models.push({ ...e, name, adv: true });
      $("model").innerHTML = modelOptions();
      $("model").disabled = false;
      S.ready = true;
      try { localStorage.setItem("pg-seen", "1"); } catch { /* private mode */ }
      $("gate").hidden = true;
      const h = await readHash(), fresh = !h.m;
      if (typeof h.t === "string" && Object.hasOwn(TASKS, h.t)) { S.task = h.t; sanitize(TASKS[h.t].fields, h.p, S.params[h.t]); S.userDt = h.t === "md" && (!!h.u || ![undefined, 1].includes(h.p?.timestep)); }    // older links always stored the default 1
      if (Array.isArray(h.q)) { S.charge = h.q[0] | 0; S.spin = Math.max(1, h.q[1] | 0); $("m-charge").value = S.charge; $("m-spin").value = S.spin; }
      renderTask();
      if (typeof h.c === "string" && h.c) {
        S.dirty = true; S.linkCode = true; setCode(h.c); $("code-reset").hidden = false; $("c-warn").hidden = false;
        document.dispatchEvent(new CustomEvent("tabpick", { detail: { key: "pg-task-tab", label: "Code" } }));
      }
      await setModel(S.models.find((m) => m.name === h.m)?.name || introModel().name);
      const kind = typeof h.s?.kind === "string" && Object.hasOwn(BUILD, h.s.kind) ? h.s.kind : null;
      const old = h.s?.kind === "molecule" && typeof h.s.args?.name === "string" ? h.s.args : null;
      if (old) {
        const v = old.vacuum, spec = { kind: "molecule", args: { name: old.name.slice(0, 200), vacuum: v >= 2 && v <= 30 ? v : 6 } };
        await build(spec);
        // not in ase.build.molecule: the button fetches it
        if (S.needLookup) { S.oldSpec = spec; lookupUi(); $("build-box").open = true; }
      } else if (kind && !EDIT.has(kind)) {
        S.buildKind = kind; S.pre[kind] = null; sanitize(BUILD[kind].fields, h.s.args, S.buildVals[kind]); $("b-kind").value = kind; renderBuild();
        $("build-box").open = true;
        if (kind !== "database") await build(buildSpec());
        else { await loadIntro(false); if (typeof h.s.args?.id === "string") await loadDatabase(S.buildVals.database.db, h.s.args.id); }
      } else if (typeof h.x === "string") await loadText(h.x, false);
      else await loadIntro(fresh);
      // the direction of the saddle search belongs to the structure, so it follows that
      if (h.t === "saddle" && typeof h.p?.direction === "string" && isDirection(h.p.direction)) setDirection(h.p.direction);
    } catch (e) {
      $("gate").hidden = false; $("start").hidden = true;
      $("gate-text").textContent = "This page could not start.";
      $("load-bar").hidden = true;
      showError(e);
    }
  }

  // the desktop layout clips the page; focus must not scroll it (the stacked phone layout scrolls)
  document.addEventListener("scroll", () => { if (scrollY && getComputedStyle(document.documentElement).overflow === "clip") scrollTo(0, 0); });
  wire();
  site.ready.then(() => { document.querySelector("#ed code").tabIndex = -1; });
  renderTask();
  startViewer().catch(() => {});
  let seen = false;
  try { seen = localStorage.getItem("pg-seen") === "1"; } catch { /* private mode */ }
  if (seen) start();
})();
