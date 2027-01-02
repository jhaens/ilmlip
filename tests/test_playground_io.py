"""Limits and checks of the Playground's Python side (docs/assets/playground/py/io.py, tasks.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from conftest import need_files

PY = Path(__file__).parent.parent / "docs/assets/playground/py"


def load(name):
    spec = importlib.util.spec_from_file_location("pg_" + name, PY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pgio, tasks = load("io"), load("tasks")


def test_repeat_ops_are_capped():
    spec = {"kind": "bulk", "args": {"name": "Cu", "crystalstructure": "fcc", "cubic": True},
            "ops": [{"op": "repeat", "n": [30, 30, 30]}]}
    with pytest.raises(ValueError, match="more than the Playground"):
        pgio.build(spec)
    with pytest.raises(ValueError, match="more than the Playground"):
        pgio.build({"kind": "repeat", "args": {"repeat": [30, 30, 30]}}, bulk("Cu", cubic=True))
    with pytest.raises(ValueError, match="1 or more"):
        pgio.edit(bulk("Cu"), {"op": "repeat", "n": [0, 1, 1]})
    assert len(pgio.build({"kind": "bulk", "args": {"name": "Cu", "repeat": [2, 2, 2]}})[0]) == 8


def test_surface_limits():
    base = {"name": "Cu", "crystalstructure": "fcc"}
    for bad in ({"miller": [99, 1, 1]}, {"layers": 500}):
        with pytest.raises(ValueError):
            pgio.build({"kind": "surface", "args": {**base, **bad}})
    atoms, _ = pgio.build({"kind": "surface", "args": {**base, "miller": [1, 1, 1], "layers": 3}})
    assert len(atoms) == 3


def test_read_limits(monkeypatch):
    xyz = "1\n\nH 0 0 0\n"
    assert len(pgio.read("a.xyz", xyz * 3)) == 3
    with pytest.raises(ValueError, match="frames"):
        pgio.read("a.xyz", xyz * (pgio.MAX_FRAMES + 1))
    with pytest.raises(ValueError, match="more than the Playground"):
        pgio.read("a.xyz", f"{pgio.MAX_ATOMS + 1}\n\n" + "H 0 0 0\n" * (pgio.MAX_ATOMS + 1))
    monkeypatch.setattr(pgio, "MAX_ATOM_FRAMES", 2)
    with pytest.raises(ValueError, match="atom-frames"):
        pgio.read("a.xyz", xyz * 3)
    with pytest.raises(ValueError, match="MB"):
        pgio.read("a.xyz", b" " * (pgio.MAX_BYTES + 1))


def test_lookup_needs_the_flag():
    with pytest.raises(ValueError, match="lookup needed"):
        pgio.build({"kind": "molecule", "args": {"name": "not-a-molecule"}})
    with pytest.raises(ValueError, match="lookup needed"):
        pgio.build({"kind": "smiles", "args": {"smiles": "CCO"}})
    assert len(pgio.build({"kind": "molecule", "args": {"name": "H2O", "vacuum": 4}})[0]) == 3


def test_task_parameters_are_checked():
    assert "BFGS" in tasks.template("relax", {"optimizer": "BFGS", "fmax": 0.05, "steps": 10})
    for task, p in [("relax", {"optimizer": "x"}), ("relax", {"fmax": float("nan")}), ("md", {"steps": float("inf")}),
                    ("md", {"steps": 1e12}), ("md", {"ensemble": "x"}), ("eos", {"eos": '"; import os #'}),
                    ("neb", {"optimizer": "x"}), ("md", {"temperature": "abc"})]:
        with pytest.raises(ValueError):
            tasks.template(task, p)
    for task in tasks.TASKS:
        tasks.template(task, {})


def test_manifest_sizes_match_names():
    import json
    import sys
    sys.path.insert(0, str(PY.parents[2] / "wasm"))
    import export_model as em
    assert [em.describe(n)[1] for n in ("OAM-S-omat", "MATPES-PBE-XS", "MATPES-r2SCAN-S", "OMOL-S")] == ["S", "XS", "S", "S"]
    doc = json.loads((PY.parent / "models/manifest.json").read_text())
    for m in list(doc["models"]) + list(doc.get("advanced", {}).values()):
        assert m["size"] in ("XS", "S", "M", "L", "XL", "XXL"), m["file"]
    for m in doc["models"]:
        a = doc["advanced"].get(m["name"])
        assert a is None or set(m["elements"]) <= set(a["elements"]), m["name"]


def test_templates_compile():
    cases = [("relax", {"cell": True}), ("relax", {"optimizer": "FIRE"}),
             ("eos", {"eos": "vinet"})] + [(t, {}) for t in tasks.TASKS] + [("md", {"ensemble": e}) for e in tasks.ENSEMBLES]
    for task, p in cases:
        compile(tasks.template(task, p), task, "exec")
    assert "target.get_forces()" in tasks.template("relax", {"cell": True})


def test_vibrations_and_eos_results():
    import numpy as np
    from ase.build import bulk, molecule
    from ase.calculators.emt import EMT
    from ase.eos import EquationOfState
    vibes, eosfit = load("vibes"), load("eosfit")
    water = molecule("H2O")
    water.calc = EMT()
    n = len(water)
    h = np.random.default_rng(0).normal(size=(3 * n, 3 * n))
    r, _ = vibes.analyse(water, h @ h.T)
    assert r["n_rigid"] == 6 and sum(m["rigid"] for m in r["modes"]) == 6 and r["n_imaginary"] == 0
    cu = bulk("Cu", cubic=True)
    cu.calc = EMT()
    c0, v, e = cu.cell.copy(), [], []
    for s in np.linspace(0.96, 1.04, 7):
        cu.set_cell(c0 * s, scale_atoms=True)
        v.append(cu.get_volume())
        e.append(cu.get_potential_energy())
    cu.set_cell(c0, scale_atoms=True)
    r = eosfit.analyse(EquationOfState(v, e, eos="birchmurnaghan"), cu)
    assert r["lattice"] == "CUB" and abs(r["a0"] - 3.6) < 0.1 and 100 < r["B_GPa"] < 180 and not r["notes"]


def reference_js():
    import json
    text = (PY.parent / "reference.js").read_text()
    return json.loads(text[text.index("= ") + 2:].rstrip().rstrip(";"))


def test_reference_data_is_current():
    import ase.data
    want = {ase.data.chemical_symbols[z]: [r["symmetry"], r["a"]] for z, r in enumerate(ase.data.reference_states) if r and "a" in r}
    assert reference_js() == want


@pytest.mark.parametrize("surface", [False, True])
def test_prefilled_lattice_builds_the_same(surface):
    import numpy as np
    for el, (cs, a) in reference_js().items():
        if cs not in ("fcc", "bcc", "hcp", "diamond"):
            continue
        for cubic in (True, False):
            args = {"name": el, "crystalstructure": cs, "cubic": cubic}
            if surface:
                args = {"name": el, "crystalstructure": cs, "miller": [1, 1, 1], "layers": 2, "size": [1, 1, 1], "vacuum": 5}
            kind = "surface" if surface else "bulk"
            plain = pgio.build({"kind": kind, "args": args})[0]
            filled = pgio.build({"kind": kind, "args": {**args, "a": a}})[0]
            assert np.array_equal(plain.cell.array, filled.cell.array) and np.array_equal(plain.positions, filled.positions), el


def test_exports_hold_the_trained_elements_only(tmp_path):
    import json
    import struct
    import sys
    import torch
    from ilmlip import pretrained
    sys.path.insert(0, str(PY.parents[2] / "wasm"))
    import export_model as em
    ck = {}
    doc = json.loads((PY.parent / "models/manifest.json").read_text())
    entries = {m["name"]: m for m in doc["models"]} | doc["advanced"]
    for name in entries:
        f = pretrained.find(name)
        if f is None:
            pytest.skip(f"no checkpoint of {name}")
        c = torch.load(f, map_location="cpu", weights_only=False)
        ck[name] = {s for s, e in zip(c["species"], c["e0"]) if e != 0}
    want = {"OAM": 89, "MATPES": 89, "OMOL": 83, "SOLIDACID": 19}
    for name, e in doc["advanced"].items():
        assert set(e["elements"]) == ck[name] and len(ck[name]) == want[em.describe(name)[0]], name
        if e.get("variants"):
            assert set(e["variant_elements"]) <= ck[name]
    need_files(*(PY.parent / "models" / m["file"] for m in doc["models"]))
    for m in doc["models"]:
        assert set(m["elements"]) <= ck[m["name"]]
        raw = (PY.parent / "models" / m["file"]).read_bytes()
        head = json.loads(raw[4:4 + struct.unpack("<I", raw[:4])[0]])
        assert [em.chemical_symbols[z] for z in head["species"]] == m["elements"]
    for name in ("OAM-XS-omat", "OMOL-XS"):
        got = em.export(name, str(tmp_path / name), elements=["H", "Cu", "Fm", "Po"])["head"]
        assert [em.chemical_symbols[z] for z in got["species"]] == [s for s in ("H", "Cu") if s in ck[name]]


def run_template(task, atoms, params=None):
    """Run a task template outside the browser with the runner's functions replaced by recorders."""
    import numpy as np
    from ase.calculators.emt import EMT
    phonons, elastic = load("phonons"), load("elastic")
    got = {}

    def report_phonons(ph, kpath, mesh=(12, 12, 12), sigma=0.1):
        got["ph"] = ph.analyse(kpath, mesh, sigma)

    def report_elastic(C, stress0=None, unconverged=0):
        got["C"], got["el"] = np.array(C), elastic.analyse(C, stress0, unconverged)

    atoms = atoms.copy()
    calc = EMT()
    exec(tasks.template(task, params), {"atoms": atoms, "calc": calc, "emit": lambda *a, **k: None, "Phonons": phonons.Phonons, "primitive_cell": phonons.primitive_cell,
                                       "report_phonons": report_phonons, "report_elastic": report_elastic})
    return got


def test_phonons_cu():
    import numpy as np
    from ase.calculators.emt import EMT
    from ase.phonons import Phonons as AsePhonons
    import tempfile
    from ase.units import _hplanck, _e
    got = run_template("phonons", bulk("Cu"), {"supercell": 4, "mesh": 8})["ph"]
    bands = np.array(got["bands"])
    assert abs(bands).max() < 9 and bands.min() > -0.05 and not got["notes"]
    assert got["labels"][0] == "Γ" and abs(bands[:3, 0]).max() < 1e-3          # acoustic modes vanish at Gamma
    x = np.array(got["dos"]["f"])
    assert abs(np.sum(got["dos"]["g"]) * (x[1] - x[0]) - 1) < 1e-3
    # the finite-displacement result equals ase.phonons at a wave vector commensurate with the supercell
    cu = bulk("Cu")
    cu.calc = EMT()
    from ase.optimize import BFGS
    from ase.filters import FrechetCellFilter
    BFGS(FrechetCellFilter(cu), logfile=None).run(fmax=1e-3)
    ph = load("phonons").Phonons(cu, (4, 4, 4), 0.01)
    for _ in ph.irun(EMT()):
        pass
    kpt = np.array([[0.5, 0, 0.5]])
    with tempfile.TemporaryDirectory() as d:
        ref = AsePhonons(cu, EMT(), supercell=(4, 4, 4), delta=0.01, name=d + "/ph")
        ref.run()
        ref.read(acoustic=True)
        thz = ref.band_structure(kpt)[0] / (_hplanck / _e * 1e12)
        ref.clean()
    assert np.allclose(np.sort(thz), ph.frequencies(ph.q(kpt))[0], atol=1e-3)


def test_phonons_atom_limit():
    with pytest.raises(AssertionError, match="too large"):
        run_template("phonons", bulk("Cu", cubic=True).repeat(3), {"supercell": 3, "relax": False, "primitive": False})


def test_elastic_cu():
    import numpy as np
    got = run_template("elastic", bulk("Cu"))
    c = got["el"]["cubic"]
    assert 150 < c["C11"] < 200 and 90 < c["C12"] < 140 and 70 < c["C44"] < 110 and got["el"]["stable"]
    assert abs(got["el"]["B"] - (c["C11"] + 2 * c["C12"]) / 3) < 0.5 and all(c["born"])
    assert np.allclose(got["C"], got["C"].T, atol=0.5)


def test_slab_uses_the_conventional_cell():
    for atoms, n in ((bulk("Cu", "fcc", a=3.6), 4), (bulk("Fe", "bcc", a=2.87), 2), (bulk("NaCl", "rocksalt", a=5.64), 8)):
        cell = pgio.conventional(atoms)
        assert len(cell) == n
        assert np.allclose(cell.cell.angles(), 90)
        assert np.allclose(cell.cell.lengths(), cell.cell.lengths()[0])
    slab, note = pgio.build({"kind": "slab", "args": {"miller": [1, 0, 0], "layers": 2, "vacuum": 5}}, bulk("Cu", "fcc", a=3.6))
    assert len(slab) == 8 and slab.pbc.all() and pgio.is_slab(slab)
    assert np.isclose(np.ptp(slab.positions[:, 2]), 1.5 * 3.6)          # four (100) planes a/2 apart
    assert "conventional" in note
    hcp = bulk("Ti", "hcp", a=2.95)
    assert pgio.conventional(hcp) is hcp
    with pytest.raises(ValueError, match="already a slab"):
        pgio.build({"kind": "slab", "args": {"miller": [1, 0, 0], "layers": 1, "vacuum": 5}}, slab)


def test_random_substitution():
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * 2
    spec = {"kind": "substitute", "args": {"element": "Cu", "symbol": "Ni", "percent": 25, "seed": 1}}
    new, _ = pgio.build(spec, atoms)
    assert new.get_chemical_symbols().count("Ni") == 8 and len(new) == 32
    assert new.get_chemical_symbols() == pgio.build(spec, atoms)[0].get_chemical_symbols()
    assert "Ni" not in atoms.get_chemical_symbols()
    holes, _ = pgio.build({"kind": "substitute", "args": {**spec["args"], "symbol": ""}}, atoms)
    assert len(holes) == 24 and set(holes.get_chemical_symbols()) == {"Cu"}
    with pytest.raises(ValueError, match="at least one atom"):
        pgio.build({"kind": "substitute", "args": {**spec["args"], "symbol": "", "percent": 100}}, atoms)
    for bad, why in (({"element": "Au"}, "no Au"), ({"symbol": "Qq"}, "element symbol"), ({"percent": 1}, "repeat the cell")):
        with pytest.raises(ValueError, match=why):
            pgio.build({"kind": "substitute", "args": {**spec["args"], **bad}}, atoms)


def test_adsorbate_just_above_the_top(monkeypatch):
    from ase.build import molecule
    asked = []
    monkeypatch.setattr(pgio, "smiles_to_atoms", lambda text, strict=False: asked.append((text, strict)) or molecule("H2O"))
    surface = {"name": "Cu", "crystalstructure": "fcc", "size": [3, 3, 1], "layers": 3, "vacuum": 8, "adsorbate": "O", "lookup": True}
    for spec, current in (({"kind": "surface", "args": surface}, None),
                          ({"kind": "slab", "args": {"miller": [1, 1, 1], "layers": 2, "size": [2, 2], "vacuum": 8, "adsorbate": "O", "lookup": True}},
                           bulk("Cu", "fcc", a=3.6))):
        atoms, _ = pgio.build(spec, current)
        mol, slab = atoms[-3:], atoms[:-3]
        assert mol.get_chemical_formula() == "H2O" and set(slab.get_chemical_symbols()) == {"Cu"}
        mid = (mol.positions.max(0) + mol.positions.min(0)) / 2
        assert np.allclose(atoms.cell.scaled_positions(mid[None])[0, :2], 0.5)
        assert np.isclose(mol.positions[:, 2].min() - slab.positions[:, 2].max(), 2.2)
    assert len(slab) == 4 * len(pgio.build({"kind": "slab", "args": {"miller": [1, 1, 1], "layers": 2, "vacuum": 8}}, bulk("Cu", "fcc", a=3.6))[0])
    assert asked == [("O", True), ("O", True)]
    with pytest.raises(ValueError, match="more vacuum"):
        pgio.build({"kind": "surface", "args": {**surface, "vacuum": 1}})
    with pytest.raises(ValueError, match="at least 1 A"):
        pgio.build({"kind": "surface", "args": {**surface, "vacuum": 0}})
    monkeypatch.setattr(pgio, "smiles_to_atoms", lambda text, strict=False: molecule("C6H6"))
    with pytest.raises(ValueError, match="larger in-plane"):
        pgio.build({"kind": "surface", "args": {**surface, "size": [1, 1, 1]}})
    with pytest.raises(ValueError, match="lookup needed"):
        pgio.build({"kind": "surface", "args": {**surface, "lookup": False}})
    assert len(pgio.build({"kind": "surface", "args": {**surface, "adsorbate": ""}})[0]) == 27


def test_strict_smiles_never_asks_for_a_name(monkeypatch):
    urls = []
    monkeypatch.setattr(pgio, "_fetch", lambda url: urls.append(url) or "")
    with pytest.raises(ValueError, match="SMILES"):
        pgio.smiles_to_atoms("water", strict=True)
    assert len(urls) == 2 and not any("/name/" in u for u in urls) and urls[1].endswith("resolver=smiles")


def test_molecule_atoms_stay_marked(monkeypatch, tmp_path):
    from ase.build import molecule
    from ase.io import write
    monkeypatch.setattr(pgio, "smiles_to_atoms", lambda text, strict=False: molecule("CO"))
    atoms, _ = pgio.build({"kind": "surface", "args": {"name": "Cu", "crystalstructure": "fcc", "size": [2, 2, 1],
                                                       "layers": 2, "vacuum": 6, "adsorbate": "[C-]#[O+]", "lookup": True}})
    assert pgio.adsorbed(atoms) and atoms.arrays["molecule"].sum() == 2
    write(tmp_path / "a.extxyz", atoms)
    back = pgio.read("a.extxyz", (tmp_path / "a.extxyz").read_text())[0]
    assert pgio.adsorbed(back) and back.arrays["molecule"].tolist() == atoms.arrays["molecule"].tolist()
    assert pgio.adsorbed(pgio.edit(back, {"op": "vacancy", "index": [0, 8]}))
    assert not pgio.adsorbed(pgio.edit(back, {"op": "vacancy", "index": [8, 9]}))
    assert not pgio.adsorbed(pgio.edit(back, {"op": "vacancy", "index": list(range(8))}))
    assert not pgio.adsorbed(bulk("Cu"))


def analysis():
    pytest.importorskip("tidynamics")
    return load("analysis")


def recorded(an, atoms, positions, dt_fs, cell=None):
    rec = an.Record(atoms, dt_fs, len(positions) - 1)
    stride = rec.stride
    for p in positions[::stride]:
        atoms.positions = p
        rec()
    return rec


def test_msd_of_a_random_walk_gives_its_diffusion_coefficient():
    from ase import Atoms
    an = analysis()
    rng = np.random.default_rng(1)
    n, steps, sigma = 200, 2000, 0.1        # each step: N(0, sigma) per component, 5 fs apart
    atoms = Atoms(f"Ar{n}", positions=rng.uniform(0, 20, (n, 3)), cell=[20] * 3, pbc=True)
    walk = atoms.positions + np.cumsum(rng.normal(0, sigma, (steps + 1, n, 3)), axis=0)
    rec = recorded(an, atoms, walk, 5.0)
    assert rec.stride == 1 and rec.summary()["spacing_fs"] == 5.0
    r = an.msd(rec)
    t, y = np.array(r["x"]), np.array(r["series"][0][1])
    slope = np.polyfit(t[10:400], y[10:400], 1)[0]
    assert r["series"][0][0] == "Ar" and abs(slope / 6 / (sigma ** 2 / 2 / 0.005) - 1) < 0.05
    assert len(an.msd(rec, skip_ps=5.0)["x"]) == len(t) - 1000
    with pytest.raises(ValueError, match="too few"):
        an.msd(rec, skip_ps=100)


def test_rotating_water_gives_c1_and_c2():
    from ase.build import molecule
    an = analysis()
    water = molecule("H2O")
    water.positions -= water.positions[0]           # turn about the O atom
    water.cell, water.pbc = [10] * 3, True
    omega, dt = 2 * np.pi / 200, 0.5                # one turn per 100 fs
    oh = water.positions[1] - water.positions[0]
    axis = np.cross(oh, [1.0, 0, 0])
    axis /= np.linalg.norm(axis)
    frames = []
    for k in range(801):
        a = omega * k
        p = water.positions
        frames.append(p * np.cos(a) + np.cross(axis, p) * np.sin(a) + np.outer(p @ axis, axis) * (1 - np.cos(a)) + 5)
    rec = recorded(an, water, np.array(frames), dt)
    assert rec.stride == 2                          # H present: 1 fs
    assert an.bonds(rec, "O", "H") == [(0, 1), (0, 2)]
    r = an.rotation(rec, "O", "H")
    t = np.array(r["x"])
    c1, c2 = (np.array(y) for _, y in r["series"])
    # each O-H sits at an angle to the axis: C1 = cos^2 + sin^2 cos(wt); the bond normal to the axis is pure cos
    bond = frames[0] - frames[0][0]
    s = [1 - (axis @ bond[i] / np.linalg.norm(bond[i])) ** 2 for i in (1, 2)]
    w = omega / (dt / 1000)
    want1 = np.mean([1 - q + q * np.cos(w * t) for q in s], axis=0)
    want2 = np.mean([1.5 * (1 - q + q * np.cos(w * t)) ** 2 - 0.5 for q in s], axis=0)
    assert np.allclose(c1, want1, atol=1e-3) and np.allclose(c2, want2, atol=1e-3)
    assert r["bonds"] == 2 and 0 < r["decay"][1] < r["decay"][0] < 0.1
    with pytest.raises(ValueError, match="no H-H"):
        an.rotation(rec, "H", "H")


def test_velocity_acf_rdf_and_the_record_budget():
    from ase import Atoms
    an = analysis()
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * 3
    rec = an.Record(atoms, 1.0, 100)
    assert rec.stride == 5
    v = np.random.default_rng(0).normal(size=(len(atoms), 3))
    for k in range(21):
        atoms.set_velocities(v * np.cos(0.3 * k))
        rec()
    c = np.array(an.vacf(rec)["series"][0][1])
    assert c[0] == 1 and np.allclose(c[1], np.mean([np.cos(0.3 * k) * np.cos(0.3 * (k + 1)) for k in range(20)]) / np.mean(np.cos(0.3 * np.arange(21)) ** 2))
    g = an.rdf(rec)
    assert abs(g["x"][int(np.argmax(g["series"][0][1]))] - 3.6 / np.sqrt(2)) < 0.1
    assert [s[0] for s in g["series"]] == ["all", "Cu-Cu"] and g["x"][-1] > 5.9
    big = an.Record(Atoms(numbers=[18] * 50000, cell=[100] * 3, pbc=True), 5.0, 200000)
    assert len(big.pos) * 50000 <= an.MAX_ATOM_FRAMES and big.stride >= 200000 / 99
    slab = an.Record(Atoms("H2", cell=[10] * 3, pbc=[True, True, False]), 0.5, 10)
    for _ in range(8):
        slab()
    with pytest.raises(ValueError, match="periodic"):
        an.rdf(slab)


def test_slab_note_and_rhombohedral_cell():
    from ase.spacegroup import crystal
    al2o3 = crystal(["Al", "O"], [(0, 0, 0.352), (0.306, 0, 0.25)], spacegroup=167, cellpar=[4.76, 4.76, 12.99, 90, 90, 120],
                    primitive_cell=True)
    assert al2o3.cell.get_bravais_lattice().name == "RHL" and len(al2o3) == 10
    cell = pgio.conventional(al2o3)
    assert len(cell) == 30
    assert np.allclose(cell.cell.cellpar(), [4.76, 4.76, 12.99, 90, 90, 120], atol=1e-3)
    args = {"miller": [0, 0, 1], "layers": 1, "vacuum": 5}
    assert "conventional" in pgio.build({"kind": "slab", "args": args}, al2o3)[1]
    for loaded in (bulk("Cu", "fcc", a=3.6) * (2, 1, 1), bulk("Ti", "hcp", a=2.95)):
        assert pgio.conventional(loaded) is loaded
        assert pgio.build({"kind": "slab", "args": args}, loaded)[1] == "Miller indices refer to the loaded cell."


def test_substitution_leaves_the_molecule_alone():
    from ase.build import add_adsorbate, fcc111, molecule
    slab = fcc111("Cu", (2, 2, 2), vacuum=6.0)
    co = molecule("CO")
    co.set_array("molecule", np.ones(2, bool))
    add_adsorbate(slab, co, 2.0, "ontop")
    args = {"element": "C", "symbol": "N", "percent": 100}
    with pytest.raises(ValueError, match="no C"):
        pgio.build({"kind": "substitute", "args": args}, slab)
    carbide = slab.copy()
    carbide.symbols[:4] = "C"
    new, _ = pgio.build({"kind": "substitute", "args": args}, carbide)
    assert new.get_chemical_symbols()[:4] == ["N"] * 4 and new[-2:].get_chemical_symbols() == co.get_chemical_symbols()


def test_bonds_of_methane_and_noisy_water():
    from ase import Atoms
    from ase.build import molecule
    an = analysis()
    for name, n in (("CH4", 4), ("CH3OH", 3)):
        atoms = molecule(name, vacuum=4, pbc=True)
        assert len(an.bonds(recorded(an, atoms, atoms.positions[None], 1.0), "C", "H")) == n
    rng = np.random.default_rng(0)
    # two waters with an O...H hydrogen bond of 1.8 A, O-H lengths spread between 0.9 and 1.1 A
    for _ in range(50):
        d = rng.uniform(0.9, 1.1, 4)
        h = np.array([[1, 0, 0], [-0.25, 0.97, 0], [1, 0, 0], [-0.25, 0, 0.97]])
        pos = np.zeros((6, 3))
        pos[1] = h[0] * d[0]
        pos[3] = pos[1] + [1.8, 0, 0]
        pos[[2, 4, 5]] = pos[[0, 3, 3]] + h[[1, 3, 2]] * d[1:, None]
        atoms = Atoms("OH2OH2", positions=pos + 5, cell=[15] * 3, pbc=True)
        atoms = atoms[[0, 1, 2, 3, 4, 5]]
        assert an.bonds(recorded(an, atoms, atoms.positions[None], 1.0), "O", "H") == [(0, 1), (0, 2), (3, 4), (3, 5)]


def test_rdf_with_the_partner_at_index_0():
    an = analysis()
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * 3
    atoms.symbols[1:] = "H"
    rec = an.Record(atoms, 1.0, 10)
    for _ in range(5):
        rec()
    g = dict(an.rdf(rec)["series"])
    assert list(g) == ["all", "Cu-Cu", "Cu-H", "H-H"] and max(g["Cu-H"]) > 1


def test_rdf_of_a_small_cell_equals_its_supercell():
    an = analysis()
    small = bulk("Cu", "fcc", a=3.63, cubic=True)      # no neighbour distance on a bin edge
    small.symbols[:2] = "Ni"
    a, b = (an.rdf(recorded(an, s, np.repeat(s.positions[None], 20, 0), 1.0)) for s in (small, small * 4))
    assert a["note"] and "note" not in b and [n for n, _ in a["series"]] == ["all", "Cu-Cu", "Cu-Ni", "Ni-Ni"]
    assert np.allclose([y for _, y in a["series"]], [y for _, y in b["series"]])


def test_msd_and_vacf_leave_fixed_atoms_out():
    from ase.constraints import FixAtoms
    an = analysis()
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    rec = an.Record(atoms, 5.0, 10)
    start = atoms.positions.copy()
    for k in range(11):
        atoms.positions = start + np.array([0, 0, 1, 1])[:, None] * [0.1 * k, 0, 0]
        atoms.set_velocities(np.array([0, 0, 1, 1])[:, None] * [1.0, 0, 0])
        rec()
    r = an.msd(rec)
    assert np.isclose(r["series"][0][1][5], 0.25)
    assert an.vacf(rec)["series"][0][1][0] == 1


def test_molecule_onto_an_existing_slab(monkeypatch):
    from ase.build import fcc111, molecule
    monkeypatch.setattr(pgio, "smiles_to_atoms", lambda text, strict=False: molecule(text))
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    args = {"miller": [1, 1, 1], "layers": 2, "vacuum": 8, "lookup": True}
    with pytest.raises(ValueError, match="already a slab"):
        pgio.build({"kind": "slab", "args": args}, slab)
    first, note = pgio.build({"kind": "slab", "args": {**args, "adsorbate": "CO"}}, slab)
    assert pgio.adsorbed(first) and len(first) == len(slab) + 2 and "loaded slab" in note
    second, _ = pgio.build({"kind": "slab", "args": {**args, "adsorbate": "H2O"}}, first)      # replaces the CO
    assert len(second) == len(slab) + 3 and second[second.arrays["molecule"]].get_chemical_formula() == "H2O"
    assert np.isclose(second.positions[len(slab):, 2].min() - slab.positions[:, 2].max(), 2.2)


def test_slabs_are_periodic_and_vacuum_is_found_by_its_gap(monkeypatch):
    from ase.build import molecule
    monkeypatch.setattr(pgio, "smiles_to_atoms", lambda text, strict=False: molecule(text))
    slab, _ = pgio.build({"kind": "surface", "args": {"name": "Cu", "crystalstructure": "fcc", "size": [2, 2, 1], "layers": 3,
                                                      "vacuum": 8, "adsorbate": "CO", "lookup": True}})
    assert slab.pbc.all() and pgio.is_slab(slab) and pgio.vacuum_axes(slab) == [False, False, True]
    assert pgio.info(slab)["vacuum"] and not pgio.info(bulk("Cu", "fcc", a=3.6, cubic=True))["vacuum"]
    for layered in (bulk("Ti", "hcp", a=2.95), bulk("Cu", "fcc", a=3.6, cubic=True) * 3):
        assert not pgio.is_slab(layered) and pgio.vacuum_axes(layered) == [False] * 3


def test_thin_trajectory_is_even_and_keeps_the_end():
    import ast
    src = (Path(__file__).resolve().parents[1] / "docs/assets/playground/py/runner.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "thin")
    ns = {}
    exec(compile(ast.Module([fn], []), "runner", "exec"), ns)
    thin = ns["thin"]
    for n in (2, 201, 500, 501, 1001, 9999):
        got = thin(list(range(n)), 500)
        steps = set(np.diff(got[:-1]))
        assert len(got) <= 500 and got[0] == 0 and got[-1] == n - 1 and len(steps) <= 1
        if n <= 500:
            assert got == list(range(n))


def test_prfo_leaves_a_point_with_two_negative_modes():
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms

    class Bumps(Calculator):        # E = cos(x) + cos(y)/2 + z^2 of the first atom: a maximum in x and y at 0
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            x, y, z = self.atoms.positions[0]
            self.results = {"energy": np.cos(x) + np.cos(y) / 2 + z * z,
                            "forces": np.array([[np.sin(x), np.sin(y) / 2, -2 * z], [0, 0, 0]])}

    atoms = Atoms("H2", positions=[[0, 0, 0], [9, 9, 9]])
    atoms.set_constraint(FixAtoms([1]))
    atoms.calc = Bumps()
    list(load("prfo").prfo(atoms, fmax=1e-3))
    x, y, _ = atoms.positions[0]
    assert (np.cos(x) > 0.01) + (np.cos(y) / 2 > 0.01) == 1          # one downward direction left


def test_prfo_does_not_call_a_minimum_converged():
    from ase.calculators.emt import EMT
    atoms = bulk("Cu", cubic=True)
    atoms.calc = EMT()
    assert list(load("prfo").prfo(atoms, steps=0))[-1] == ("done", 0, False)


def test_adsorbate_keeps_away_from_the_periodic_image(monkeypatch):
    from ase.build import fcc100, molecule
    slab = fcc100("Cu", (3, 3, 3), vacuum=0.0)
    slab.cell[2, 2] = slab.positions[:, 2].max() + 4.0      # atoms at z = 0: the next image starts at the cell top
    slab.pbc = True
    monkeypatch.setattr(pgio, "_lookup", lambda *a, **k: molecule("CO2"))
    with pytest.raises(ValueError, match="does not fit"):
        pgio._adsorb(slab, {"adsorbate": "O=C=O"})
