# Reaction paths with NEB

A nudged elastic band (NEB) relaxes a chain of images between two minima onto the minimum energy path. The highest image is the transition state, and its energy above the start is the barrier. ASE does the band; the ILMlip calculator plugs in like any other.

## A vacancy hop in copper

Relax both ends first, build the band, run a plain NEB, then switch on the climbing image.

```python title="cu_vacancy.py"
import numpy as np
from ase.build import bulk
from ase.mep import NEB, NEBTools
from ase.optimize import BFGS, FIRE
from ilmlip import load_calculator

calc = load_calculator("OAM-S-omat")

atoms = bulk("Cu", cubic=True).repeat(2)          # 32 atoms
d = atoms.get_distances(0, range(len(atoms)), mic=True)
j = int(np.argsort(d)[1])                         # a neighbour of atom 0
initial, final = atoms.copy(), atoms.copy()
final.positions[j] = atoms.positions[0]           # it hops into the site of atom 0
for a in (initial, final):
    del a[0]                                      # the vacancy
    a.calc = calc
    BFGS(a, logfile=None).run(fmax=0.02)          # relax both ends

images = [initial] + [initial.copy() for _ in range(7)] + [final]
neb = NEB(images, k=0.5, method="improvedtangent", allow_shared_calculator=True)
neb.interpolate("idpp", mic=True)
for im in images:
    im.calc = calc

FIRE(neb, logfile=None).run(fmax=0.1, steps=300)  # plain NEB
neb.climb = True
FIRE(neb, logfile=None).run(fmax=0.03, steps=300) # climbing image

barrier, _ = NEBTools(images).get_barrier(fit=False)
print(f"barrier {barrier:.3f} eV")
```

```output
barrier 0.778 eV
```

It takes about 8 s on a laptop CPU. `examples/neb/` also saves the band and draws the profile:

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/neb-cu-dark.svg"><img src="assets/neb-cu-light.svg" alt="Energy along the vacancy hop in Cu: nine images, barrier 0.78 eV" width="400"></picture>

## Check the saddle

The top image should have a small force and exactly one imaginary mode. `check_saddle.py` computes the analytic Hessian there ([Hessians and vibrations](guide-hessian.html)). It finds a force of 0.019 eV/Å and one imaginary mode, the hop itself.

## Notes

- A shared calculator (`allow_shared_calculator=True`) loads the model once.
- For a molecule, use `"linear"` interpolation and an OMOL model with `charge` and `spin` set; `nh3_inversion.py` runs the ammonia inversion this way and gets 0.186 eV, as in the Hessian guide.
- 5 to 9 images are enough for a single hop. A path with an intermediate minimum is better run as two bands.
- The barrier of a vacancy depends on the cell size; 32 atoms is for illustration.
