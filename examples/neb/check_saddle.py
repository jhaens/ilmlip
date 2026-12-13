"""Check the climbing image of cu_vacancy.py: forces and the Hessian's imaginary modes."""
import numpy as np
from ase.io import read

from ilmlip import load_calculator

calc = load_calculator("OAM-S-omat", engine="torch", dtype="float64")
saddle = read("cu_vacancy_saddle.xyz")
saddle.calc = calc
print(f"max force on the saddle image: {np.abs(saddle.get_forces()).max():.3f} eV/A")
eig = np.linalg.eigvalsh(calc.get_hessian(saddle))
print("lowest Hessian eigenvalues (eV/A^2):", np.round(eig[:3], 3))
print("imaginary modes:", int((eig < -1e-3).sum()))
