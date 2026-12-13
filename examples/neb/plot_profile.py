"""Energy profile of the band written by cu_vacancy.py, as light and dark SVGs."""
import sys

import matplotlib
import numpy as np
from ase.io import read
from ase.utils.forcecurve import fit_images
from scipy.interpolate import PchipInterpolator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fit = fit_images(read("cu_vacancy_band.xyz", ":"))
x, E = fit.path, fit.energies - fit.energies[0]
xs = np.linspace(x[0], x[-1], 200)
out = sys.argv[1] if len(sys.argv) > 1 else "."
for mode, fg in (("light", "#333333"), ("dark", "#dddddd")):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(xs, PchipInterpolator(x, E)(xs), color="#7b6ef0", lw=2)
    ax.plot(x, E, "o", color="#7b6ef0", ms=5)
    ax.set_xlabel("distance along the path (A)", color=fg)
    ax.set_ylabel("energy (eV)", color=fg)
    ax.set_title(f"Cu vacancy hop, barrier {E.max():.2f} eV", color=fg, fontsize=10)
    ax.tick_params(colors=fg)
    for sp in ax.spines.values():
        sp.set_color(fg)
    fig.tight_layout()
    fig.savefig(f"{out}/neb-cu-{mode}.svg", transparent=True)
    if len(sys.argv) > 2:
        fig.savefig(f"{sys.argv[2]}_{mode}.png", dpi=120, facecolor="white" if mode == "light" else "#0d1117")
