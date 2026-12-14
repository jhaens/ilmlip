"""primitive_cell and the phonon task's reduction (docs/assets/playground/py/phonons.py), pure Python with EMT."""
import importlib.util
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.emt import EMT

PY = Path(__file__).parent.parent / "docs/assets/playground/py"
spec = importlib.util.spec_from_file_location("pg_phonons", PY / "phonons.py")
ph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ph)


def reduced(atoms, n, **kw):
    out = ph.primitive_cell(atoms, **kw)
    assert len(out) == n
    assert np.isclose(out.get_volume() / len(out), atoms.get_volume() / len(atoms), rtol=1e-3)
    assert out.cell.handedness > 0
    return out


def test_fcc_supercells():
    reduced(bulk("Cu", cubic=True).repeat((2, 1, 1)), 1)
    reduced(bulk("Cu", cubic=True), 1)


def test_rock_salt_keeps_species():
    out = reduced(bulk("NaCl", "rocksalt", a=5.64, cubic=True), 2)
    assert sorted(out.get_chemical_symbols()) == ["Cl", "Na"]


def test_bcc_and_diamond():
    reduced(bulk("Fe", cubic=True), 1)
    reduced(bulk("Si", cubic=True), 2)


def test_primitive_is_unchanged():
    zn = bulk("Zn", "hcp", a=2.66, c=4.95)
    out = reduced(zn, 2)
    assert np.allclose(sorted(out.cell.lengths()), sorted(zn.cell.lengths()))


def test_rattled_supercell():
    a = bulk("Cu", cubic=True).repeat((2, 2, 1))
    a.positions += np.random.default_rng(0).normal(0, 1e-4 / 3, a.positions.shape)
    reduced(a, 1)


def test_molecule_unchanged():
    m = molecule("H2O")
    assert ph.primitive_cell(m) == m


def test_bands_match_primitive_cell():
    ref = bulk("Cu", a=3.61)
    big = ph.primitive_cell(bulk("Cu", cubic=True, a=3.61).repeat((2, 1, 1)))
    models = []
    for at in (ref, big):
        p = ph.Phonons(at, (3, 3, 3))
        for _ in p.irun(EMT()):
            pass
        models.append(p)
    for name in ("X", "L"):
        f = [p.frequencies(p.q([at.cell.bandpath(name, npoints=1).special_points[name]]))[0] for at, p in zip((ref, big), models)]
        assert len(f[1]) == 3
        assert np.allclose(f[0], f[1], atol=1e-3)
