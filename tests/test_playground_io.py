"""Limits and checks of the Playground's Python side (docs/assets/playground/py/io.py, tasks.py)."""
import importlib.util
from pathlib import Path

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
