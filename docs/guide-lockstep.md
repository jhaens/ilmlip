# Many MDs on one GPU

Many small MDs or relaxations can share one model on one GPU: at every step it computes the forces of all of them in one call.

```python title="lockstep.py"
import numpy as np
from ase import units
from ase.build import bulk
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import thermalize_momenta
from ilmlip.lockstep import imap


# runs in its own process; define it at module level
def md(calc, T):
    atoms = bulk("Cu", cubic=True).repeat(2)
    atoms.calc = calc
    rng = np.random.default_rng()
    thermalize_momenta(atoms, temperature_K=T, rng=rng)
    Bussi(atoms, 2 * units.fs, temperature_K=T, taut=100 * units.fs, rng=rng).run(100)
    return T, atoms.get_potential_energy()


if __name__ == "__main__":            # the processes import this file
    for T, epot in imap("OAM-S-omat", md, [300, 400, 500]):
        print(f"{T} K done, potential energy {epot:.2f} eV")
```

Each item runs in a process of its own, with its own calculator. The calling process holds the model and computes the forces of all MDs that are waiting for them in one call. Results come back as the runs finish. The steps of one MD depend on each other, so one MD cannot be batched; many can.

On a B200 with the S model, 16 water MDs of 96 atoms take 1.47 ms per step in lockstep. Sixteen processes with a model each take 5.86 ms, and one MD after the other 6.83 ms. That is 4.0x and 4.6x faster. With two MDs, processes are faster (0.66 ms against 0.90 ms); with four, lockstep is. The same pattern works for anything that asks a calculator for forces, such as relaxations or NEB images.

The script also runs on a CPU, where it only shows the mechanics.

> **Example** `examples/lockstep/md.py` runs five water and KOH MDs on one GPU.
