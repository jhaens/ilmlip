// Structure databases the Playground can call from the browser: OPTIMADE endpoints that allow cross-origin requests.
(() => {
  const LIMIT = 20;
  const ALEX = ["_alexandria_space_group", "_alexandria_hull_distance"];
  const SOURCES = {
    "alex-pbe": { label: "Alexandria (PBE)", url: "https://alexandria.icams.rub.de/pbe/v1", extra: ALEX, sort: "_alexandria_hull_distance" },
    "alex-pbesol": { label: "Alexandria (PBEsol)", url: "https://alexandria.icams.rub.de/pbesol/v1", extra: ALEX, sort: "_alexandria_hull_distance" },
    mc3d: { label: "MC3D (PBE)", url: "https://optimade.materialscloud.org/main/mc3d-pbe-v1/v1", extra: ["_mcloud_source_db", "_mcloud_source_db_id", "_mcloud_cell_volume"] },
  };

  // "TiO2" is a reduced formula (OPTIMADE wants the elements in alphabetical order), "Li-P-S" all materials of these elements
  function filterOf(query) {
    if (query.includes("-")) {
      const els = [...new Set(query.split("-"))];
      return `elements HAS ALL ${els.map((e) => `"${e}"`).join(",")} AND nelements=${els.length}`;
    }
    const n = {};
    for (const [, el, k] of query.matchAll(/([A-Z][a-z]?)(\d*)/g)) n[el] = (n[el] || 0) + Number(k || 1);
    const d = Object.values(n).reduce((a, b) => { while (b) [a, b] = [b, a % b]; return a; });
    return `chemical_formula_reduced="${Object.keys(n).sort().map((e) => e + (n[e] > d ? n[e] / d : "")).join("")}"`;
  }

  async function request(src, params) {
    let r;
    try { r = await fetch(`${src.url}/structures?${new URLSearchParams(params)}`, { signal: AbortSignal.timeout(30000) }); }
    catch { throw new Error(`${src.label} did not answer. Check the network connection or try another database.`); }
    if (!r.ok) throw new Error(`${src.label} answered with HTTP ${r.status}.`);
    return (await r.json()).data;
  }

  async function search(db, query) {
    const src = SOURCES[db];
    const params = { filter: filterOf(query), page_limit: LIMIT, response_fields: ["chemical_formula_reduced", "nsites", ...src.extra].join(",") };
    if (src.sort) params.sort = src.sort;
    const hits = (await request(src, params)).map(({ id, attributes: a }) => ({
      id, formula: a.chemical_formula_reduced, nsites: a.nsites, group: a._alexandria_space_group,
      hull: a._alexandria_hull_distance, origin: a._mcloud_source_db && `${a._mcloud_source_db.toUpperCase()} ${a._mcloud_source_db_id ?? ""}`.trim(),
      volume: a._mcloud_cell_volume && a._mcloud_cell_volume / a.nsites,
    }));
    if (!src.sort) hits.sort((a, b) => a.nsites - b.nsites);
    return { hits, more: hits.length === LIMIT };
  }

  // one entry as extxyz text
  async function get(db, id) {
    const src = Object.hasOwn(SOURCES, db) ? SOURCES[db] : null;
    if (!src || !/^[\w.:-]{1,80}$/.test(id)) throw new Error("Unknown database entry.");
    const a = (await request(src, { filter: `id="${id}"` }))[0]?.attributes;
    if (!a) throw new Error(`${src.label} has no entry ${id}.`);
    const species = Object.fromEntries(a.species.map((s) => [s.name, s.chemical_symbols]));
    const symbols = a.species_at_sites.map((name) => {
      const s = species[name];
      if (s.length !== 1 || !/^[A-Z][a-z]?$/.test(s[0])) throw new Error("This entry has partially occupied sites, which cannot be simulated.");
      return s[0];
    });
    const pbc = a.dimension_types.map((p) => (p ? "T" : "F")).join(" ");
    const lines = [`${symbols.length}`, `Lattice="${a.lattice_vectors.flat().map((x) => x ?? 0).join(" ")}" Properties=species:S:1:pos:R:3 pbc="${pbc}"`,
      ...symbols.map((s, i) => `${s} ${a.cartesian_site_positions[i].join(" ")}`)];
    return { text: lines.join("\n") + "\n", note: `From ${src.label}, entry ${id}.` };
  }

  window.ilmlipDb = { SOURCES, search, get };
})();
