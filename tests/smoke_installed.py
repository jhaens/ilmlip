"""Run against an installed wheel, from outside the checkout: python tests/smoke_installed.py"""
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk

import ilmlip
from ilmlip.cpu import CpuCalculator
from ilmlip.model import ILMlip

package = Path(ilmlip.__file__).resolve().parent
assert "site-packages" in package.parts, f"not an installed package: {package}"
assert (package / "csrc" / "cpu_engine.cpp").is_file()
assert list((package / "configs").glob("*.json")), "no model configs in the package"

torch.manual_seed(0)
model = ILMlip(["Na", "Cl"], rcut=4.0, lmax=2, lmax_feat=1, n_basis=5, n_channels=4, product_order=3, lmax_ind=1,
               n_layers=2, n_message=3, hidden=(8,), embed_dim=4, zbl=True, dtype=torch.float64).eval()
with torch.no_grad():
    for p in model.parameters():
        if p.abs().sum() == 0:
            p.normal_(0, 0.1)

atoms = bulk("NaCl", "rocksalt", a=5.64).repeat((2, 2, 2))
atoms.rattle(0.1, seed=0)
atoms.calc = CpuCalculator(model, dtype="float64")
energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
assert np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()
assert forces.shape == (len(atoms), 3)
print(f"ilmlip {ilmlip.__version__} ok: E = {energy:.6f} eV, max |F| = {np.abs(forces).max():.4f} eV/A")
