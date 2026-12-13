# LAMMPS

LAMMPS is the choice for very large systems and for several GPUs working on one run. This guide is a template: LAMMPS needs a special build.

Export the model once. The command takes a checkpoint file, not a model name; `python -m ilmlip.pretrained NAME` prints the path of a pretrained one.

```sh
python -m ilmlip.lammps model.pt model.mliap
```

This writes an ML-IAP file that runs the model in JAX inside LAMMPS. Use it in an input script like this:

```text
newton          on
pair_style      mliap unified model.mliap 0
pair_coeff      * * Na Cl
```

Run on one or more GPUs with the KOKKOS package:

```sh
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lmp
```

LAMMPS must be built with KOKKOS (CUDA), ML-IAP, ML-SNAP, PYTHON and MLIAP_ENABLE_PYTHON, and ILMlip, JAX and CuPy must be installed in the Python that LAMMPS uses. Several GPUs use LAMMPS's domain decomposition, the only way to spread one simulation over several GPUs.

Charge and spin of an OMOL model are fixed when you export (`--charge`, `--spin`). A model without stresses gives invalid pressures in LAMMPS, and NPT and box relaxation are not valid with it; the export warns. All export options are in the [reference](reference.html#lammps).
