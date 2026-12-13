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
    print(f"rattle {sigma:4.2f} A  energy_std {r['energy_std'] * 1000:6.1f} meV  "
          f"max_force_dev {r['max_force_dev']:.3f} eV/A")
