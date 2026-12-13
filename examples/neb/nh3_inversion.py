"""Umbrella inversion of ammonia as a NEB between the molecule and its mirror image,
with an OMOL model (charge 0, spin 1 by default)."""
import numpy as np
from ase.build import molecule
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS, FIRE

from ilmlip import load_calculator

calc = load_calculator("OMOL-S", charge=0, spin=1)

initial = molecule("NH3")
initial.calc = calc
BFGS(initial, logfile=None).run(fmax=0.01)
final = initial.copy()
final.positions[:, 2] *= -1                    # mirror image through the xy plane
final.calc = calc
BFGS(final, logfile=None).run(fmax=0.01)

images = [initial] + [initial.copy() for _ in range(5)] + [final]
neb = NEB(images, k=1.0, method="improvedtangent", allow_shared_calculator=True,
          remove_rotation_and_translation=True)
neb.interpolate("linear")
for im in images:
    im.calc = calc

FIRE(neb, logfile=None).run(fmax=0.05, steps=200)
neb.climb = True
converged = FIRE(neb, logfile=None).run(fmax=0.02, steps=300)

barrier, dE = NEBTools(images).get_barrier(fit=False)
print(f"converged {converged}, barrier {barrier:.3f} eV, reaction energy {dE:.3f} eV")
print("energies:", " ".join(f"{im.get_potential_energy() - images[0].get_potential_energy():.3f}" for im in images))
