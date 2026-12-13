"""Vacancy hop in fcc Cu: a neighbour atom moves into the vacancy. Plain NEB, then climbing image."""
import numpy as np
from ase.build import bulk
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS, FIRE
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from ilmlip import load_calculator

calc = load_calculator("OAM-S-omat")

# 2x2x2 conventional cell (32 atoms) with atom 0 removed; atom j hops into the hole
atoms = bulk("Cu", cubic=True).repeat(2)
d = atoms.get_distances(0, range(len(atoms)), mic=True)
j = int(np.argsort(d)[1])                      # a nearest neighbour of the vacancy
site = atoms.positions[0].copy()
initial = atoms.copy()
final = atoms.copy()
final.positions[j] = site                      # the neighbour moves onto the vacant site
for a in (initial, final):
    del a[0]
    a.calc = calc
    BFGS(a, logfile=None).run(fmax=0.02)       # relax both ends before building the band
j -= 1                                         # index shift after deleting atom 0

n_images = 9                                   # including both ends
images = [initial] + [initial.copy() for _ in range(n_images - 2)] + [final]
neb = NEB(images, k=0.5, method="improvedtangent", allow_shared_calculator=True)
neb.interpolate("idpp", mic=True)
for im in images:
    im.calc = calc

FIRE(neb, logfile=None).run(fmax=0.1, steps=300)       # plain NEB, loose
neb.climb = True
converged = FIRE(neb, logfile=None).run(fmax=0.03, steps=300)   # climbing image, tighter

tools = NEBTools(images)
barrier, dE = tools.get_barrier(fit=False)
print(f"forward barrier {barrier:.3f} eV, reaction energy {dE:.3f} eV")
print("energies:", " ".join(f"{im.get_potential_energy() - images[0].get_potential_energy():.3f}" for im in images))
fmax = np.linalg.norm(neb.get_forces(), axis=1).max()      # NEB forces of the moving images
print(f"converged {converged}, max NEB force {fmax:.3f} eV/A")
energies = [im.get_potential_energy() for im in images]
for im in images:                                # a shared calculator keeps only the last image's results
    im.calc = SinglePointCalculator(im, energy=im.get_potential_energy(), forces=im.get_forces())
write("cu_vacancy_band.xyz", images)
write("cu_vacancy_saddle.xyz", images[int(np.argmax(energies))])
