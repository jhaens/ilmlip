"""Transition-state search by partitioned rational function optimisation (P-RFO, Baker 1986).

It climbs along one Hessian eigenmode and goes downhill along all others. The Hessian comes from finite
differences of the forces and is updated between recomputations with Bofill's formula.
"""
import numpy as np


def fd_hessian(atoms, idx, delta=0.01):
    """Central differences of the forces on the atoms idx. Yields (columns done, columns, Hessian) after every
    column; the Hessian (eV/A^2, not symmetrised) is complete when columns done equals columns."""
    x0, n = atoms.get_positions(), 3 * len(idx)
    H = np.empty((n, n))
    for k in range(n):
        f = []
        for sign in (1, -1):
            x = x0.copy()
            x[idx[k // 3], k % 3] += sign * delta
            atoms.set_positions(x, apply_constraint=False)
            f.append(atoms.get_forces()[idx].ravel().copy())
        atoms.set_positions(x0, apply_constraint=False)
        H[:, k] = (f[1] - f[0]) / (2 * delta)
        yield k + 1, n, H


def prfo(atoms, fmax=0.02, steps=200, direction=None, trust=0.2, delta=0.01, recompute=20):
    """Move `atoms` to a first-order saddle point. FixAtoms atoms stay where they are.

    direction: (n_atoms, 3) guess of the reaction coordinate; None follows the softest mode.
    Yields ("hessian", columns done, columns) and ("step", step, largest force), so that the caller
    can show progress and stop, and at the end ("done", steps, converged): the largest force is below fmax
    and the Hessian has one negative eigenvalue.
    """
    free = np.ones(len(atoms), bool)
    for c in atoms.constraints:
        free[c.get_indices()] = False
    idx = np.flatnonzero(free)
    mode = None if direction is None else np.asarray(direction, float)[idx].ravel()

    def gradient():
        return -atoms.get_forces()[idx].ravel()

    def move(dx):
        x = atoms.get_positions()
        x[idx] += dx.reshape(-1, 3)
        atoms.set_positions(x, apply_constraint=False)

    def internal():
        """Orthonormal basis without the rigid translations (and rotations, if not periodic)."""
        n = 3 * len(idx)
        if len(idx) < len(atoms):       # fixed atoms already hold the system
            return np.eye(n)
        rigid = [np.tile(e, len(idx)) for e in np.eye(3)]
        if not atoms.pbc.any():
            r = atoms.positions - atoms.get_center_of_mass()
            rigid += [np.cross(e, r).ravel() for e in np.eye(3)]
        u, s, _ = np.linalg.svd(np.array(rigid).T)
        return u[:, (s > 1e-6).sum():]

    H, age, last, saddle = None, 0, np.inf, False
    for step in range(steps + 1):
        g = gradient()
        largest = np.linalg.norm(g.reshape(-1, 3), axis=1).max()
        yield "step", step, float(largest)
        if (largest < fmax and saddle) or step == steps:
            break

        if H is None or age >= recompute or largest > 2 * last:      # fresh finite-difference Hessian
            for done, n, H in fd_hessian(atoms, idx, delta):
                yield "hessian", done, n
            H, age = (H + H.T) / 2, 0
        last = largest

        B = internal()
        h, V = np.linalg.eigh(B.T @ H @ B)
        gv = V.T @ (B.T @ g)
        modes = B @ V
        k = 0 if mode is None else int(np.argmax(np.abs(modes.T @ mode)))
        mode = modes[:, k]                                           # follow the same mode next step
        downhill = np.flatnonzero(h < -0.01)
        saddle = len(downhill) == 1                                  # none: a minimum; several: not a transition state
        if largest < fmax:
            if saddle:
                break
            # zero force gives no step: push off a minimum along the followed mode, else along a surplus one
            push = mode if not len(downhill) else modes[:, downhill[downhill != k][0]]
            push = push * np.sign(push[np.argmax(np.abs(push))])
            move(push * trust / 2 / np.linalg.norm(push.reshape(-1, 3), axis=1).max())
            age += recompute
            continue

        # uphill along mode k, downhill along the rest, each with its own level shift
        s = np.zeros_like(h)
        up = (h[k] + np.hypot(h[k], 2 * gv[k])) / 2
        s[k] = -gv[k] / (h[k] - up) if abs(h[k] - up) > 1e-12 else 0.0
        rest = np.arange(len(h)) != k
        if rest.any():
            augmented = np.block([[np.diag(h[rest]), gv[rest, None]], [gv[None, rest], np.zeros((1, 1))]])
            down = np.linalg.eigvalsh(augmented)[0]
            gap = h[rest] - down
            s[rest] = np.where(gap > 1e-12, -gv[rest] / np.maximum(gap, 1e-12), 0.0)
        dx = modes @ s
        longest = np.linalg.norm(dx.reshape(-1, 3), axis=1).max()
        dx *= min(1.0, trust / max(longest, 1e-12))

        move(dx)
        y = gradient() - g
        xi = y - H @ dx
        ss, sx, xx = dx @ dx, dx @ xi, xi @ xi
        if ss > 1e-16 and xx > 1e-16 and abs(sx) > 1e-12:            # Bofill: mix of SR1 and PSB
            phi = sx * sx / (ss * xx)
            psb = (np.outer(xi, dx) + np.outer(dx, xi)) / ss - sx * np.outer(dx, dx) / ss**2
            H += phi * np.outer(xi, xi) / sx + (1 - phi) * psb
        age += 1
    yield "done", step, bool(largest < fmax and saddle)
