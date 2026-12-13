# Hessians and vibrations

The Hessian, the matrix of second derivatives of the energy with respect to the positions, gives vibrational frequencies and tells a minimum from a saddle point. ILMlip computes it analytically, not by finite differences.

## Compute a Hessian

```python
from ase.build import molecule
from ase.optimize import BFGS
from ase.vibrations import VibrationsData
from ilmlip import load_calculator

calc = load_calculator("OMOL-S", engine="torch", dtype="float64")
atoms = molecule("NH3")
atoms.calc = calc
BFGS(atoms, logfile=None).run(fmax=1e-5)

H = calc.get_hessian(atoms)                       # (3N, 3N), eV/A^2
print(VibrationsData.from_2d(atoms, H).tabulate())
```

`get_hessian` returns a symmetric `(3N, 3N)` matrix in eV/Å² at fixed cell, using the neighbour list of this geometry. Translations, and rotations of a molecule, appear as eigenvalues close to zero. Each negative eigenvalue is an imaginary mode.

The calculator must use the JAX or the PyTorch engine. The C++ engine and committees raise `NotImplementedError`; for a committee, use `calc.members[0]`. Systems that run in chunks are not supported.

> **Note** The example sets `dtype="float64"`. The default on a GPU is TF32, a reduced precision for the network's matrix products.

## Minimum and transition state of ammonia

`examples/hessian/hessian_nh3.py` relaxes ammonia to its pyramidal minimum and to the planar transition state of the umbrella inversion, then prints both sets of modes and the barrier.

```output
pyramidal
---------------------
  #    meV     cm^-1
---------------------
  0    0.0       0.0
  1    0.0       0.0
  2    0.0       0.0
  3    0.1       0.7
  4    0.1       0.8
  5    0.1       0.8
  6  125.8    1014.3
  7  207.0    1669.3
  8  207.0    1669.3
  9  433.8    3498.8
 10  447.0    3605.6
 11  447.0    3605.6
---------------------
Zero-point energy: 0.934 eV

planar
---------------------
  #    meV     cm^-1
---------------------
  0   93.3i    752.9i
  1    0.0i      0.0i
  2    0.0       0.0
  3    0.0       0.0
  4    0.1       0.5
  5    0.1       0.5
  6    0.1       0.5
  7  199.2    1606.9
  8  199.2    1606.9
  9  457.6    3690.6
 10  475.8    3837.7
 11  475.8    3837.7
---------------------
Zero-point energy: 0.904 eV

inversion barrier: 0.186 eV
```

The first six modes of the minimum are the translations and rotations. The planar structure has one imaginary mode, the inversion, which is what makes it a transition state.

## Large systems

For a system too large for the dense matrix, ask for the lowest modes only:

```python
# the 7 lowest eigenvalues and modes
lam, vec = calc.get_hessian(atoms, method="lanczos", k=7)
```

The Lanczos method uses Hessian-vector products and never builds the matrix. See [get_hessian](reference.html#get_hessian) for all arguments.
