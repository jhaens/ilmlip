# Uncertainty with committees

A committee is five models of one kind, trained on the same data with different random seeds. Where they agree the prediction is probably stable; where they disagree, at least one is extrapolating. `OAM-L-omat-committee` and `OAM-L-mpa-committee` are ready-made ([models](models.html)). The calculator returns the mean, and the spread in `calc.results`.

## Read the spread

```python
import numpy as np
from ase.build import bulk
from ilmlip import load_calculator

calc = load_calculator("OAM-L-omat-committee", device="cpu")
rng = np.random.default_rng(0)

atoms = bulk("Si", cubic=True)
for sigma in (0.0, 0.05, 0.3):
    a = atoms.copy()
    a.rattle(sigma, rng=rng)
    a.calc = calc
    a.get_forces()
    r = calc.results
    print(f"rattle {sigma:4.2f} A  "
          f"energy_std {r['energy_std'] * 1000:6.1f} meV  "
          f"max_force_dev {r['max_force_dev']:.3f} eV/A")
```

```output
rattle 0.00 A  energy_std   50.6 meV  max_force_dev 0.000 eV/A
rattle 0.05 A  energy_std   48.0 meV  max_force_dev 0.039 eV/A
rattle 0.30 A  energy_std   80.9 meV  max_force_dev 0.133 eV/A
```

`force_dev` is the per-atom spread of the force and `max_force_dev` its largest value. Use the force spread: the five energies differ by an almost constant offset (50 meV here), which says nothing about the forces.

## Flag frames

Run the committee as the calculator of an MD run, or loop over a test set, and compare `max_force_dev` with a threshold. Take the threshold from a calm run of the same material.

```python
import numpy as np
from ase import units
from ase.build import bulk
from ase.md.langevin import Langevin
from ilmlip import load_calculator

calc = load_calculator("OAM-L-omat-committee", device="cpu")
atoms = bulk("Cu", cubic=True).repeat(2)
atoms.rattle(0.15, rng=np.random.default_rng(2))
atoms.calc = calc
dyn = Langevin(atoms, 2 * units.fs, temperature_K=3000, friction=0.02,
               rng=np.random.default_rng())


def check():
    dev = calc.results["max_force_dev"]
    print(f"step {dyn.nsteps:3d}  max_force_dev {dev:.3f}", "<- flagged" * (dev > 0.03))


dyn.attach(check, interval=5)
dyn.run(30)
```

```output
step   0  max_force_dev 0.033 <- flagged
step   5  max_force_dev 0.023
step  10  max_force_dev 0.011
step  15  max_force_dev 0.008
step  20  max_force_dev 0.010
step  25  max_force_dev 0.013
step  30  max_force_dev 0.015
```

The run is random, so your numbers will differ.

## Choose frames to fine-tune on

Rank a pool of candidate structures by `max_force_dev`, label the top ones with your DFT code, and use them as the `--train` file of the [fine-tuning guide](guide-finetune.html). `examples/uncertainty/select_frames.py` does the ranking. Mix in a few random frames, because the largest spreads tend to be one kind of outlier.

## Limits

- The spread is not an error bar: the members share their data, so they can all be wrong together.
- Every call evaluates five models.
- `get_hessian` is not available for a committee; use `calc.members[0]`.
