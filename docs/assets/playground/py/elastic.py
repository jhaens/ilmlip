"""Elastic constants from the stress response to small strains (numpy only)."""
import numpy as np


def analyse(C, stress0=None, unconverged=0):
    """Result dict from a 6x6 stiffness matrix in GPa: symmetrised matrix, Voigt/Reuss/Hill averages, E, nu, stability.
    stress0 (GPa, Voigt) is the stress of the reference cell; a large one means the constants are for a pre-stressed cell."""
    C = 0.5 * (np.asarray(C, float) + np.asarray(C, float).T)
    out = dict(C=C.tolist(), notes=[])
    eig = np.linalg.eigvalsh(C)
    if stress0 is not None and np.abs(stress0).max() > 0.1:
        out["notes"].append(f"The reference cell is under a stress of up to {np.abs(stress0).max():.2f} GPa: the constants are "
                            "for a pre-stressed cell. Turn relax on to get them at zero stress.")
    if unconverged:
        out["notes"].append(f"The ion relaxation did not converge at {unconverged} of 12 strain points: those constants are less accurate.")
    out["eigenvalues"] = eig.tolist()
    out["stable"] = bool(eig.min() > 0)
    if not out["stable"]:
        out["notes"].append("The stiffness matrix is not positive definite: the structure is mechanically "
                            "unstable (Born criterion). Relax it first, or it is not a minimum.")
        return out
    S = np.linalg.inv(C)
    d, o = C[:3, :3], C[3:, 3:]
    t, off = np.trace(d), (d.sum() - np.trace(d)) / 2       # C11+C22+C33, C12+C13+C23
    Bv, Gv = d.sum() / 9, (t - off + 3 * np.trace(o)) / 15
    s, so = S[:3, :3], S[3:, 3:]
    ts, offs = np.trace(s), (s.sum() - np.trace(s)) / 2
    Br, Gr = 1 / s.sum(), 15 / (4 * ts - 4 * offs + 3 * np.trace(so))
    B, G = (Bv + Br) / 2, (Gv + Gr) / 2
    out.update(B_V=Bv, G_V=Gv, B_R=Br, G_R=Gr, B=B, G=G, E=9 * B * G / (3 * B + G), nu=(3 * B - 2 * G) / (2 * (3 * B + G)))
    cubic = (np.allclose(C[[0, 1, 2], [0, 1, 2]], C[0, 0], rtol=5e-3, atol=0.5) and
             np.allclose(C[[3, 4, 5], [3, 4, 5]], C[3, 3], rtol=5e-3, atol=0.5) and
             np.allclose(d[np.triu_indices(3, 1)], d[0, 1], rtol=5e-3, atol=0.5) and abs(C[:3, 3:]).max() < 5e-3 * C[0, 0] + 0.5)
    if cubic:
        c11, c12, c44 = d.diagonal().mean(), d[np.triu_indices(3, 1)].mean(), o.diagonal().mean()
        out["cubic"] = dict(C11=c11, C12=c12, C44=c44, zener=2 * c44 / (c11 - c12),
                            born=[bool(c11 > abs(c12)), bool(c11 + 2 * c12 > 0), bool(c44 > 0)])
    return out
