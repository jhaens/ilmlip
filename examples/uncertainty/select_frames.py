import numpy as np
from ase.build import bulk
from ase.io import write
from ilmlip import load_calculator

N_PICK = 3

calc = load_calculator("OAM-L-omat-committee", device="cpu")
rng = np.random.default_rng(1)

pool, spread = [], []
for i in range(12):
    a = bulk("Si", cubic=True)
    a.rattle(rng.uniform(0.02, 0.4), rng=rng)
    a.calc = calc
    a.get_forces()
    pool.append(a)
    spread.append(calc.results["max_force_dev"])

best = np.argsort(spread)[::-1][:N_PICK]
write("to_label.extxyz", [pool[i].copy() for i in sorted(best)])
print("picked", sorted(best.tolist()), "spreads",
      [round(spread[i], 3) for i in sorted(best)])
