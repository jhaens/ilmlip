# Many small MDs on CPU cores

For short runs of small systems, a few tens of atoms, a CPU is often enough: at 48 atoms, two cores of a laptop reach 54 % of the speed of a B200 ([performance](performance.html#speed-on-gpu-and-cpu)).

Start one independent process per core, each with its own calculator on one thread:

```python title="cpu_farm.py"
from multiprocessing import Pool

import numpy as np
from ase import units
from ase.build import bulk
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import thermalize_momenta
from ilmlip import load_calculator


def md(T):                            # module level: the workers import this file
    atoms = bulk("Cu", cubic=True).repeat(2)
    atoms.calc = load_calculator("OAM-S-omat", device="cpu", threads=1)
    rng = np.random.default_rng()
    thermalize_momenta(atoms, temperature_K=T, rng=rng)
    Bussi(atoms, 2 * units.fs, temperature_K=T, taut=100 * units.fs, rng=rng).run(100)
    return T, atoms.get_potential_energy()


if __name__ == "__main__":
    with Pool(4) as pool:
        for T, epot in pool.imap_unordered(md, [300, 400, 500, 600]):
            print(f"{T} K done, potential energy {epot:.2f} eV")
```

The first call on a machine compiles the C++ engine, which takes a few minutes. For long runs, or when one process should use more cores, use a GPU instead ([molecular dynamics](guide-md.html)).
