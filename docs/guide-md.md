# Molecular dynamics with ASE

An ILMlip calculator is a normal ASE calculator, so every ASE integrator, thermostat and optimiser works with it. This guide runs an NVT simulation and shows how to check which engine ran it.

## A first run

The script builds a copper crystal, starts it at 300 K and runs 500 steps of Nose-Hoover NVT. It needs no input file.

```python title="md.py"
import numpy as np
from ase import units
from ase.build import bulk
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.velocitydistribution import Stationary, thermalize_momenta
from ilmlip import load_calculator

atoms = bulk("Cu", cubic=True).repeat(2)            # 32 atoms
atoms.calc = load_calculator("OAM-S-omat")
thermalize_momenta(atoms, temperature_K=300, rng=np.random.default_rng())
Stationary(atoms)

dyn = NoseHooverChainNVT(atoms, 2 * units.fs, temperature_K=300, tdamp=100 * units.fs,
                         trajectory="md.traj", logfile="md.log", loginterval=100)
dyn.run(500)
```

`md.traj` holds the trajectory and `md.log` the energy and temperature every 100 steps. The log of one run on a laptop CPU:

```output
Time[ps]      Etot[eV]     Epot[eV]     Ekin[eV]    T[K]
0.0000        -118.9186    -119.9662       1.0477   253.3
0.2000        -118.3793    -119.2005       0.8211   198.5
0.4000        -117.4750    -119.1408       1.6658   402.7
0.6000        -117.1883    -118.6182       1.4300   345.7
0.8000        -117.7226    -118.9575       1.2349   298.6
1.0000        -117.4143    -118.7952       1.3809   333.8
```

The temperature of 32 atoms fluctuates strongly. To use your own structure, replace the `bulk(...)` line with `read("structure.xyz")`; for a fine-tuned model, replace the name with the path to its `model.pt`.

The same script runs on a laptop and on a GPU. Models are listed on the [models](models.html) page; other ensembles are in the [command builder](builder.html). Pass `rng=np.random.default_rng()` to the Langevin, Bussi and Andersen thermostats too: ASE's default generator is slow.

## Which engine runs

`load_calculator` picks the fastest engine that works on the machine: JAX on an NVIDIA GPU, the compiled C++ engine on a CPU.

```python
calc = load_calculator("OAM-S-omat")
print(calc.engine, calc.device, getattr(calc, "kernels", None))
```

For long runs use a GPU with the JAX extra (`pip install "ilmlip[cuda12]"`); for a few tens of atoms the [CPU](guide-cpu.html) is often enough.

## The first step is slow

JAX compiles the step on a GPU and the C++ engine is built on a CPU the first time, so time a run after a warm-up of a few steps. The GPU kernels are kept on disk for later processes; with `ILMLIP_JAX_CACHE=1` JAX's programs are too ([environment variables](reference.html#environment-variables)).

## The neighbour list

The neighbour list holds pairs up to a skin of 1.5 Å beyond the cutoff (`skin`) and is rebuilt when atoms have moved too far: on the GPU with JAX, else in a background thread (`neighbour_list="host"`). Both options are in the [reference](reference.html#load_calculator).

## Other things you may want

- Stress, NPT and cell relaxation work with every model except the released OMOL and SOLIDACID models, which were trained without stresses.
- Several MDs at once: [on one GPU](guide-lockstep.html) or [on CPU cores](guide-cpu.html). Millions of atoms: [one GPU or several](guide-large.html).
- Path integrals: [i-PI](guide-ipi.html); several GPUs for one run: [LAMMPS](guide-lammps.html).

> **Example** `examples/lisi/md.py` runs 1000 steps of Li13Si4 (204 atoms) at 300 K with the foundation model or a fine-tuned one. It needs the repository's `train.xyz`, so run it from a clone.
