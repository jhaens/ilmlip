"""Result of an equation-of-state run for the side panel (input: ase.eos.EquationOfState and the atoms)."""
import warnings

import numpy as np
from ase import units


def analyse(eos, atoms, pressure=None):
    """The result dict of report_eos: points and fitted curve per atom, V0, E0, B, a0, fit quality, notes."""
    n, v_in = len(atoms), atoms.get_volume()
    v, e = np.asarray(eos.v, float), np.asarray(eos.e, float)
    out = dict(eos=eos.eos_string, n_atoms=n, v_in=float(v_in), pressure_GPa=pressure, notes=[],
               v=(v / n).tolist(), e=(e / n).tolist())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v0, e0, B = eos.fit()
            curve = eos.getplotdata()
        fit_e = eos.fit0(v ** (-1 / 3)) if eos.eos_string == "sj" else eos.func(v, *eos.eos_parameters)
    except Exception as exc:
        out["notes"].append(f"The {eos.eos_string} fit failed ({type(exc).__name__}). Try another fit type, "
                            "or a wider strain range with more points.")
        return out
    scale = float((v0 / v_in) ** (1 / 3))
    rms = float(np.sqrt(np.mean((np.asarray(fit_e) - e) ** 2)) / n)
    out.update(v0=float(v0), v0_atom=float(v0 / n), e0=float(e0), e0_atom=float(e0 / n), B_eV=float(B),
               B_GPa=float(B / units.GPa), scale=scale, rms=rms, curve=dict(v=(curve[4] / n).tolist(), e=(curve[5] / n).tolist()))
    try:
        lat = atoms.cell.get_bravais_lattice()
        if lat.name in ("CUB", "FCC", "BCC"):
            out["a0"] = float(lat.a * scale)
            out["lattice"] = lat.name
    except Exception:
        pass
    if not v.min() < v0 < v.max():
        out["notes"].append(f"The minimum (V0 = {v0:.2f} A^3) lies outside the sampled volumes "
                            f"({v.min():.2f} to {v.max():.2f} A^3): the numbers are an extrapolation. "
                            "Relax the structure first, or widen the strain range.")
    if B <= 0:
        out["notes"].append("The fitted bulk modulus is not positive: this is not a minimum.")
    if rms > 2e-3:
        out["notes"].append(f"The fit is poor (rms {1000 * rms:.1f} meV/atom): use a smaller strain range, "
                            "more points or another fit type.")
    return out
