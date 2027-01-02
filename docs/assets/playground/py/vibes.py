"""Vibrational analysis for the side panel: modes, zero-point energy, density of states, mode frames."""
import numpy as np
from ase import units

THZ_PER_CM1 = 100 * units._c / 1e12      # 1 cm^-1 in THz


def rigid_basis(atoms):
    """Orthonormal mass-weighted rigid translations and (for non-periodic atoms) rotations, one per row."""
    m, pos = atoms.get_masses(), atoms.positions
    sq = np.sqrt(m)[:, None]
    basis = [sq * np.eye(3)[k] for k in range(3)]
    if not atoms.pbc.any():
        r = pos - (m[:, None] * pos).sum(0) / m.sum()
        basis += [sq * np.cross(np.eye(3)[k], r) for k in range(3)]
    _, s, vt = np.linalg.svd(np.array([b.ravel() for b in basis]), full_matrices=False)
    return vt[s > 1e-8 * s.max()]


def solve(atoms, hessian, rigid=True):
    """Frequencies (complex eV, imaginary for negative curvature) and displacement modes (n, N, 3) of a
    Hessian in eV/A^2.  With rigid, the rigid
    translations (and rotations) are projected out first, so they come out as zero."""
    n = len(atoms)
    isq = 1 / np.sqrt(np.repeat(atoms.get_masses(), 3))
    H = np.asarray(hessian, float).reshape(3 * n, 3 * n)
    H = 0.5 * (H + H.T) * isq[:, None] * isq[None, :]
    Q = rigid_basis(atoms) if rigid else np.empty((0, 3 * n))
    P = np.eye(3 * n) - Q.T @ Q
    w2, v = np.linalg.eigh(P @ H @ P)
    scale = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    energies = scale * np.sqrt(w2.astype(complex))
    return energies, (v.T * isq[None, :]).reshape(3 * n, n, 3), v.T


def rigid_modes(atoms, vectors):
    """Indices of the rigid motions among the (mass-weighted, normalised) mode vectors, by overlap."""
    Q = rigid_basis(atoms)
    n_rigid = min(len(Q), len(vectors))
    return np.sort(np.argsort(-((vectors @ Q.T) ** 2).sum(1))[:n_rigid])


def dos(cm1, sigma, points=600):
    """Gaussian-broadened density of states, each mode with weight one: the area is the number of modes."""
    cm1 = np.asarray(cm1, float)
    if not len(cm1):
        return dict(x_cm1=[], y_cm1=[])
    pad = 5 * sigma
    x = np.linspace(cm1.min() - pad, cm1.max() + pad, points)
    y = np.exp(-0.5 * ((x[:, None] - cm1[None, :]) / sigma) ** 2).sum(1) / (sigma * np.sqrt(2 * np.pi))
    return dict(x_cm1=x.tolist(), y_cm1=y.tolist())


def analyse(atoms, hessian, sigma=10.0):
    """(result dict of report_vibrations, state for frames()) from a Hessian in eV/A^2."""
    energies, modes, vectors = solve(atoms, hessian)
    rigid = set(rigid_modes(atoms, vectors).tolist())
    imag = [bool(energies[k].imag != 0 and k not in rigid) for k in range(len(energies))]
    cm1 = np.where(energies.imag != 0, -energies.imag, energies.real) / units.invcm
    rows = [dict(index=k, cm1=float(c), thz=float(c * THZ_PER_CM1), imaginary=imag[k], rigid=k in rigid)
            for k, c in enumerate(cm1)]
    real = [k for k in range(len(cm1)) if k not in rigid and not imag[k]]
    kept = np.array([k for k in range(len(cm1)) if k not in rigid], int)
    result = dict(n_rigid=len(rigid), n_imaginary=int(sum(r["imaginary"] for r in rows)), modes=rows,
                  zpe_eV=float(0.5 * energies.real[real].sum()), dos=dos(cm1[kept], sigma))
    return result, dict(atoms=atoms.copy(), modes=modes)


def frames(state, mode, amplitude=0.5, n=12):
    """n frames of one oscillation period of a mode (maximum atomic displacement `amplitude` in A)."""
    atoms = state["atoms"]
    d = state["modes"][int(mode)].copy()
    d *= amplitude / max(np.linalg.norm(d, axis=1).max(), 1e-12)
    out = []
    for k in range(n):
        a = atoms.copy()
        a.positions = atoms.positions + np.sin(2 * np.pi * k / n) * d
        out.append(a)
    return out
