"""The Playground calculator (docs/assets/playground/py/ilmlip_web.py) against the C++ engine, with a native
engine behind the same interface the browser's WebAssembly engine has."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from ilmlip import load_calculator

SPEC = importlib.util.spec_from_file_location(
    "ilmlip_web", Path(__file__).parent.parent / "docs/assets/playground/py/ilmlip_web.py")
web = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(web)


class NativeEngine:
    def __init__(self, model):
        self.model = model

    def compute(self, pos, mu, off, cj, csh, rev):
        return self.model.compute(pos, mu, off, cj, csh, rev, n_threads=1)


def web_calculator(ref):
    from ase.data import atomic_numbers
    cm = ref.model
    meta = dict(species=[atomic_numbers[s] for s in cm.species], rcut=cm.rcut, pair_rcut=cm.pair_rcut, stress=cm.stress)
    return web.IlmlipWebCalculator(NativeEngine(cm), meta)


def systems():
    cu = bulk("Cu", cubic=True).repeat(2)
    si = bulk("Si", cubic=True).repeat(2)
    w = Atoms()
    for k in range(32):
        m = molecule("H2O")
        m.rotate(37 * k, "xyz")
        m.translate([3.1 * (k % 4), 3.1 * (k // 4 % 4), 3.1 * (k // 16)])
        w += m
    w.set_cell([12.4, 12.4, 6.2])
    w.set_pbc(True)
    mol = molecule("CH3CH2OH")
    out = [("OAM-S-omat", cu), ("OAM-S-omat", si), ("OMOL-S", w), ("OMOL-S", mol)]
    for _, a in out:
        a.rattle(0.05, seed=3)
    return out


@pytest.mark.parametrize("k", range(4))
def test_matches_cpp_engine(k):
    name, atoms = systems()[k]
    ref = load_calculator(name, engine="cpp", dtype="float64")
    a, b = atoms.copy(), atoms.copy()
    a.calc, b.calc = ref, web_calculator(ref)
    assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
    np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-9)
    np.testing.assert_allclose(a.get_potential_energies(), b.get_potential_energies(), atol=1e-9)
    if ref.model_stress and atoms.pbc.any():
        np.testing.assert_allclose(a.get_stress(), b.get_stress(), atol=1e-10)
    b.rattle(0.02, seed=5)                  # a step inside the skin keeps the list
    a.positions[:] = b.positions
    assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
    assert b.calc.n_rebuilds == 1


def test_cell_change_reuses_list():
    ref = load_calculator("OAM-S-omat", engine="cpp", dtype="float64")
    atoms = bulk("Cu", cubic=True).repeat(2)
    atoms.rattle(0.03, seed=1)
    web_calc = web_calculator(ref)
    a, b = atoms.copy(), atoms.copy()
    a.calc, b.calc = ref, web_calc
    b.get_potential_energy()
    for s in (1.004, 0.997, 1.01):
        for x in (a, b):
            x.set_cell(atoms.cell.array * s, scale_atoms=True)
        assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
        np.testing.assert_allclose(a.get_forces(), b.get_forces(), atol=1e-9)
        np.testing.assert_allclose(a.get_stress(), b.get_stress(), atol=1e-10)
    assert web_calc.n_rebuilds == 1
    for x in (a, b):
        x.set_cell(atoms.cell.array * 1.3, scale_atoms=True)
    assert abs(a.get_potential_energy() - b.get_potential_energy()) < 1e-9
    assert web_calc.n_rebuilds == 2


def test_reverse_pairs_fallback_and_dropped_pairs():
    i = np.array([0, 0, 1, 1, 2])
    j = np.array([1, 2, 0, 2, 0])
    S = np.zeros((5, 3), int)
    rev, ok = web.reverse_pairs(i, j, S)
    assert list(ok) == [True, True, True, False, True] and list(rev[ok]) == [2, 4, 0, 1]
    big = S.copy()
    big[:, 0] = [0, 0, 0, 0, 3 * 10 ** 9]        # b ** 3 * n ** 2 overflows int64: dictionary path
    rev2, ok2 = web.reverse_pairs(i, j, big)
    assert list(ok2) == [True, False, True, False, False] and list(rev2[ok2]) == [2, 0]


def test_charge_spin_available_states():
    import sys
    import types
    pkg = types.ModuleType("playground")
    pkg.__path__ = [str(Path(__file__).parent.parent / "docs/assets/playground/py")]
    sys.modules["playground"] = pkg
    runner = importlib.import_module("playground.runner")
    S = runner.S
    S.cs_state, S.cs_avail = (0, 1), {(q, s) for q in range(-3, 4) for s in range(1, 7)}
    atoms = molecule("H2O")
    runner.check_charge_spin(atoms, 1, 2)
    with pytest.raises(ValueError, match="strict|not available"):
        runner.check_charge_spin(atoms, 1, 2, strict=True)
    with pytest.raises(ValueError, match=r"Available: charge -3 to \+3: multiplicity 1 to 6"):
        runner.check_charge_spin(atoms, 5, 2)


def test_null_pair_rcut_from_the_browser_header():
    class JsNull:        # Pyodide's stand-in for a JSON null in the model header (XL models have no pair table)
        pass

    calc = web.IlmlipWebCalculator(None, dict(species=[29], rcut=5.0, pair_rcut=JsNull()))
    assert calc.pair_rcut is None
    table = web.IlmlipWebCalculator(None, dict(species=[29, 8], rcut=5.0, pair_rcut=[[4.0, 5.0], [5.0, 4.5]])).pair_rcut
    assert table.shape == (2, 2)


def test_a_list_built_by_another_calculator_is_not_updated():
    """Two calculators share one engine, which holds one list (NEB images): a changed cell must not reuse it."""
    class Shared:
        key = built = 0

        def native_list(self):
            return True

        def build_list(self, pos, *args):
            self.key += 1
            self.built = len(pos)
            return 1.0, self.key

        def set_cell(self, cell):
            self.key += 1
            return self.key

        def has_list(self, key):
            return key == self.key

        def compute_cached(self, pos, mu, key):
            assert self.built == len(pos)
            return 0.0, np.zeros(len(pos)), np.zeros((len(pos), 3)), np.zeros((3, 3)), 0

    engine = Shared()
    meta = dict(species=[29], rcut=4.0, pair_rcut=None)
    a, b = web.IlmlipWebCalculator(engine, meta), web.IlmlipWebCalculator(engine, meta)
    atoms = bulk("Cu", cubic=True)
    a.get_potential_energy(atoms)
    b.get_potential_energy(atoms.repeat(2))
    atoms.set_cell(atoms.cell * 1.001, scale_atoms=True)
    a.get_potential_energy(atoms)
    assert a.n_rebuilds == 2
