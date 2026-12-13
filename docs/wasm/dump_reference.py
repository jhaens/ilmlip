"""Native C++ engine reference for test_parity.mjs and bench.mjs (laptop, torch needed).

    python dump_reference.py OUT_DIR

Per case: the engine arrays the calculator hands to vv_compute (positions, species, off, cj, csh,
rev) and the native results, as raw little-endian files next to a cases.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ase.build import bulk, molecule
from ase import Atoms
from ilmlip.cpu import CpuCalculator
from ilmlip import pretrained


def water_box(n=32, seed=1):
    rng = np.random.default_rng(seed)
    k = 4
    L = 9.86
    h2o = molecule("H2O")
    h2o.positions -= h2o.positions.mean(0)
    out = Atoms(cell=[L] * 3, pbc=True)
    from scipy.spatial.transform import Rotation
    sites = [(i, j, l) for i in range(k) for j in range(k) for l in range(2)][:n]
    for i, j, l in sites:
        m = h2o.copy()
        m.positions = Rotation.random(random_state=int(rng.integers(1 << 30))).apply(m.positions)
        m.positions += (np.array([i, j, l * 2 + 0.5]) + 0.25) * (L / k) * np.array([1, 1, 0.5])
        out += m
    return out


def cases():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    cu.rattle(0.05, seed=1)
    si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    si.rattle(0.05, seed=2)
    w = water_box()
    w.rattle(0.03, seed=3)
    eth = molecule("CH3CH2OH")
    yield "cu32", "OAM-S-omat", cu
    yield "si64", "OAM-S-omat", si
    yield "water96", "OMOL-S", w
    yield "ethanol", "OMOL-S", eth
    for n in (128, 256, 512):
        a = bulk("Cu", "fcc", a=3.61, cubic=True)
        a = a.repeat({128: (4, 4, 2), 256: (4, 4, 4), 512: (8, 4, 4)}[n])
        a.rattle(0.05, seed=n)
        yield f"cu{n}", "OAM-S-omat", a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    calcs = {}
    for name, model, atoms in cases():
        if model not in calcs:
            calcs[model] = CpuCalculator(str(pretrained.path(model)), n_threads=1)
        calc = calcs[model]
        atoms = atoms.copy()
        atoms.calc = calc
        e = atoms.get_potential_energy()
        st = calc._nl
        vir = calc.model.compute(st["pos"], *st["args"], n_threads=1, near=st["near"])
        mu, off, cj, csh, rev = st["args"]
        arrs = dict(pos=np.ascontiguousarray(st["pos"], np.float64), mu=mu, off=off, cj=cj, csh=csh, rev=rev,
                    ref_e_atom=vir[1], ref_forces=vir[2], ref_virial=vir[3])
        for k, v in arrs.items():
            v.tofile(out / f"{name}.{k}.bin")
        meta.append(dict(name=name, model=model, n=len(atoms), nc=len(cj), energy=vir[0], nbonds=vir[4],
                         calc_energy=float(e), cell=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist(),
                         numbers=atoms.numbers.tolist()))
        print(name, model, len(atoms), "pairs", len(cj), "E", vir[0], flush=True)
    (out / "cases.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
