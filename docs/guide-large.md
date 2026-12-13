# Millions of atoms

One GPU holds millions of atoms, and several GPUs share one run through LAMMPS.

On one GPU, a system above 100,000 atoms is split into chunks with a halo when one call would not fit. The result is the same as without chunks. This is on by default (`chunk_atoms="auto"`) and needs the fused kernels. The S model runs 10 million atoms on one B200 at 11,965,578 atom-steps per second ([performance](performance.html#speed-on-gpu-and-cpu)).

```python
atoms.calc = load_calculator("OAM-S-omat", engine="jax", kernels="fused")
```

For several GPUs, use LAMMPS with its domain decomposition: [LAMMPS guide](guide-lammps.html). The options of `load_calculator` are in the [reference](reference.html#load_calculator).
