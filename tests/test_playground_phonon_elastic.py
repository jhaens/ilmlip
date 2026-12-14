"""Phonon and elastic code of the Try-it page (docs/assets/playground/py), pure Python with EMT."""
import importlib.util
import sys
import tempfile
import time
import types
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.phonons import Phonons as AsePhonons

PY = Path(__file__).parent.parent / "docs/assets/playground/py"


def _load(name, file):
    path = PY / file
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ph = _load("pg_phonons", "phonons.py")
elastic = _load("pg_elastic", "elastic.py")
tasks = _load("pg_tasks", "tasks.py")
pkg = types.ModuleType("pg_pkg")
pkg.__path__ = [str(PY)]
sys.modules["pg_pkg"] = pkg


def run_ph(atoms, n, calc=None):
    p = ph.Phonons(atoms, n)
    for _ in p.irun(calc or EMT()):
        pass
    return p


def run_template(task, atoms, **params):
    """Executes the task template with capturing stand-ins for the page helpers; returns the captured report args."""
    got = {}
    ns = dict(atoms=atoms.copy(), calc=EMT(), emit=lambda *a, **k: None, Phonons=ph.Phonons, primitive_cell=ph.primitive_cell,
              report_phonons=lambda *a, **k: got.update(ph=(a, k)),
              report_elastic=lambda *a, **k: got.update(el=elastic.analyse(*a, **k)))
    exec(tasks.template(task, params), ns)
    return got


def test_dos_memory_and_area():
    p = run_ph(bulk("Cu", "hcp", a=2.55, c=4.15), (2, 2, 2))
    tracemalloc.start()
    t = time.time()
    x, y = p.dos((30, 30, 30))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200e6 and time.time() - t < 20
    assert np.isclose(np.trapezoid(y, x), 1, atol=1e-3)
    assert np.diff(x).max() <= 0.1 / 2 + 1e-9


def test_dos_matches_direct_gaussians():
    p = run_ph(bulk("Cu"), (3, 3, 3))
    x, y = p.dos((6, 6, 6), sigma=0.2, points=100)
    g = np.stack(np.meshgrid(*(np.arange(6) / 6,) * 3, indexing="ij"), -1).reshape(-1, 3)
    f = p.frequencies(p.q(g)).ravel()
    ref = np.exp(-0.5 * ((x[:, None] - f[None]) / 0.2) ** 2).sum(1) / (0.2 * np.sqrt(2 * np.pi) * len(f))
    assert np.allclose(y, ref, atol=1e-12)


def test_multi_atom_matches_ase_phonons():
    at = bulk("Cu", "hcp", a=2.55, c=4.15)
    p = run_ph(at, (3, 3, 2))
    q = np.array([[0, 0, 0], [1 / 3, 0, 0], [0, 1 / 3, 0.5], [2 / 3, 1 / 3, 0], [0, 0, 0.5]])
    with tempfile.TemporaryDirectory() as d:
        r = AsePhonons(at, EMT(), supercell=(3, 3, 2), delta=0.01, name=d + "/p")
        r.run()
        r.read(acoustic=True)
        e = r.band_structure(q)
    ref = np.sign(e) * np.abs(e) / (4.135667696e-3)
    assert np.abs(np.sort(p.frequencies(p.q(q)), 1) - np.sort(ref, 1)).max() < 0.1


def test_report_phonons_without_kpath():
    p = run_ph(bulk("Cu"), (2, 2, 2))
    runner = importlib.import_module("pg_pkg.runner")
    sent = []
    runner.post = sent.append
    runner.report_phonons(p, mesh=(4, 4, 4))
    assert sent[-1]["type"] == "phonons" and sent[-1]["result"]["labels"]


@pytest.mark.parametrize("pbc", [False, (False, False, False)])
def test_phonons_refuse_non_periodic_before_relaxing(pbc):
    for at in (molecule("H2O"), Atoms("H2O", positions=molecule("H2O").positions, cell=[10, 10, 10], pbc=pbc)):
        with pytest.raises(AssertionError, match="periodic"):
            run_template("phonons", at)


def test_elastic_refuses_non_periodic_and_large():
    with pytest.raises(AssertionError, match="periodic"):
        run_template("elastic", molecule("H2O"))
    with pytest.raises(AssertionError, match="too many atoms"):
        run_template("elastic", bulk("Cu", cubic=True).repeat(3))


def test_elastic_model_without_stress_is_readable():
    class NoStress(EMT):
        implemented_properties = ["energy", "forces"]

    ns = dict(atoms=bulk("Cu"), calc=NoStress(), emit=lambda *a, **k: None, report_elastic=lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="needs a model with stress|need a model with stress"):
        exec(tasks.template("elastic", {}), ns)


def test_path_jump_labels_are_merged():
    p = run_ph(bulk("Cu"), (2, 2, 2))
    path = p.atoms.cell.bandpath(npoints=50)
    r = p.analyse(path, (4, 4, 4))
    assert len(r["special"]) == len(set(np.round(r["special"], 9))) == len(r["labels"])
    assert any("|" in l for l in r["labels"])


def test_slab_supercell_keeps_vacuum_axis():
    slab = bulk("Cu", cubic=True)
    slab.set_pbc((True, True, False))
    slab.set_cell([3.61, 3.61, 12.0])
    slab.center(axis=2)
    p = run_ph(slab, (2, 2, 1))
    assert tuple(p.supercell.pbc) == (True, True, False)
    f = p.frequencies(p.q(np.array([[0, 0, 0], [0.5, 0, 0]])))
    assert np.isfinite(f).all() and abs(f[0, :3]).max() < 0.05


def test_elastic_hcp_relaxed_ions():
    at = bulk("Cu", "hcp", a=2.55, c=4.15)
    C = run_template("elastic", at, strain=0.3)["el"]["C"]
    assert abs(C[5][5] - (C[0][0] - C[0][1]) / 2) < 1


def test_elastic_unrelaxed_cell_warns():
    at = bulk("Cu", cubic=True)
    at.set_cell(at.cell * 1.02, scale_atoms=True)
    r = run_template("elastic", at, relax=False)["el"]
    assert any("pre-stressed" in n for n in r["notes"])
    assert not any("pre-stressed" in n for n in run_template("elastic", bulk("Cu", cubic=True))["el"]["notes"])


def test_cubic_detection_is_strict():
    assert "cubic" in run_template("elastic", bulk("Cu", cubic=True), relax=False)["el"]
    at = bulk("Cu", cubic=True)
    at.set_cell(at.cell @ np.diag([1, 1, 1.03]), scale_atoms=True)
    assert "cubic" not in run_template("elastic", at, relax=False)["el"]


def test_unconverged_note():
    r = elastic.analyse(np.diag([100.0] * 6), np.zeros(6), 3)
    assert any("3 of 12" in n for n in r["notes"])
