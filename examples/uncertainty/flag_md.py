import numpy as np
from ase import units
from ase.build import bulk
from ase.io import write
from ase.md.langevin import Langevin
from ilmlip import load_calculator

THRESHOLD = 0.03     # eV/A on max_force_dev; set it from a calm reference run

calc = load_calculator("OAM-L-omat-committee", device="cpu")
atoms = bulk("Cu", cubic=True).repeat(2)           # 32 atoms
atoms.rattle(0.15, rng=np.random.default_rng(2))
atoms.calc = calc
dyn = Langevin(atoms, 2 * units.fs, temperature_K=3000, friction=0.02,
               rng=np.random.default_rng())
flagged = []


def check():
    dev = calc.results["max_force_dev"]
    print(f"step {dyn.nsteps:3d}  max_force_dev {dev:.3f}")
    if dev > THRESHOLD:
        flagged.append(atoms.copy())               # geometry only, no labels


dyn.attach(check, interval=5)
dyn.run(30)
write("flagged.extxyz", flagged)
print(len(flagged), "frames flagged")
