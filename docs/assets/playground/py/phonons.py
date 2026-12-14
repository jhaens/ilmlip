"""Phonon band structure and density of states from finite displacements in a supercell (numpy only)."""
import itertools

import numpy as np
from ase import Atoms, units

TO_THZ = np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi * 1e12)     # sqrt(eV / (A^2 amu)) in THz


def primitive_cell(atoms, tol=1e-3):
    """The primitive cell of a fully periodic structure: pure translations that map every atom onto an atom of the
    same species (within tol, A) are folded out. Molecules and slabs come back unchanged."""
    N, V = len(atoms), abs(np.linalg.det(atoms.cell.array))
    if N < 2 or not atoms.pbc.all() or V < 1e-8:
        return atoms.copy()
    cell, num = atoms.cell.array, atoms.numbers
    s = atoms.get_scaled_positions(wrap=False)
    same = num[:, None] == num[None]
    species = np.unique(num)
    ref = species[np.argmin([(num == z).sum() for z in species])]
    j0 = np.flatnonzero(num == ref)[0]
    ts = []
    for t in s[num == ref] - s[j0]:
        d = s[:, None] - (s + t)[None]
        d = (d - np.round(d)) @ cell
        hit = (np.linalg.norm(d, axis=-1) < tol) & same
        if hit.any(1).all():
            ts.append(t - np.round(t))
    if len(ts) < 2:
        return atoms.copy()
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    vecs = np.concatenate([(np.array(ts)[:, None] + shifts[None]).reshape(-1, 3), np.eye(3)]) @ cell
    vecs = vecs[np.argsort(np.linalg.norm(vecs, axis=1))]
    basis = []
    for v in vecs:
        if np.linalg.norm(v) > tol and np.linalg.matrix_rank(np.array(basis + [v]), tol=1e-3 * np.linalg.norm(v)) > len(basis):
            basis.append(v)
        if len(basis) == 3:
            break
    new = np.array(basis)
    if len(basis) < 3 or abs(abs(np.linalg.det(new)) * len(ts) - V) > 1e-2 * V:
        return atoms.copy()
    if np.linalg.det(new) < 0:
        new[2] *= -1
    q = atoms.positions @ np.linalg.inv(new)
    q -= np.floor(q + tol / np.linalg.norm(new, axis=1))
    keep = []
    for i in range(N):
        d = q[i] - q[keep]
        d = (d - np.round(d)) @ new
        if not ((np.linalg.norm(d, axis=-1) < 10 * tol) & (num[keep] == num[i])).any():
            keep.append(i)
    return Atoms(numbers=num[keep], positions=q[keep] @ new, cell=new, pbc=True)


def supercell(atoms, n):
    """The n1 x n2 x n3 supercell (atom index = cell * len(atoms) + basis atom) and its cell vectors (cells, 3)."""
    R = np.array(list(itertools.product(*(range(k) for k in n))))
    pos = (atoms.positions[None] + (R @ atoms.cell.array)[:, None]).reshape(-1, 3)
    cell = atoms.cell.array * np.array(n)[:, None]
    return Atoms(numbers=np.tile(atoms.numbers, len(R)), positions=pos, cell=cell, pbc=atoms.pbc), R


def image_vectors(atoms, n, R):
    """Candidate lattice vectors (A) per pair (a, cell, b) and a weight that is 1/m on the m nearest images (ties
    at the supercell boundary share the force constant): vec (na, cells, na, 27, 3), weight (na, cells, na, 27)."""
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) * np.array(n) * atoms.pbc     # no images across a non-periodic axis
    cand = (R[:, None] + shifts[None]) @ atoms.cell.array                      # (cells, 27, 3)
    p = atoms.positions
    vec = cand[None, :, None] + (p[None, None, :, None] - p[:, None, None, None])
    d = np.linalg.norm(vec, axis=-1)
    w = (d < d.min(-1, keepdims=True) + 1e-6).astype(float)
    return np.broadcast_to(cand[None, :, None], vec.shape), w / w.sum(-1, keepdims=True)


def merge_labels(special, labels):
    """Points at the same x (a jump in the path) become one tick labelled like K|U."""
    xs, out = [], []
    for s, l in zip(special, labels):
        l = l.replace("G", "Γ")
        if xs and abs(s - xs[-1]) < 1e-9:
            out[-1] += "|" + l
        else:
            xs.append(float(s))
            out.append(l)
    return xs, out


class Phonons:
    """Force constants of the primitive `atoms` from central differences in an n1 x n2 x n3 supercell. irun(calc)
    yields after every force evaluation (6 per atom), so a caller can report progress or stop. The on-site block
    is fixed by the acoustic sum rule."""

    def __init__(self, atoms, n, delta=0.01, reduced_from=None):
        self.atoms, self.n, self.delta = atoms.copy(), tuple(int(k) for k in n), delta
        self.reduced_from = reduced_from
        self.supercell, self.R = supercell(self.atoms, self.n)
        self.total = 6 * len(atoms)
        self.vec, self.w = image_vectors(self.atoms, self.n, self.R)
        m = np.sqrt(self.atoms.get_masses())
        self.mass = 1 / (m[:, None] * m[None, :])

    def irun(self, calc):
        na, sc = len(self.atoms), self.supercell
        sc.calc = calc
        x0 = sc.positions.copy()
        self.phi = np.zeros((na, 3, len(self.R), na, 3))
        done = 0
        for a, c in itertools.product(range(na), range(3)):
            f = []
            for sign in (1, -1):
                sc.positions = x0.copy()
                sc.positions[a, c] += sign * self.delta
                f.append(sc.get_forces().reshape(len(self.R), na, 3).copy())
                done += 1
                yield done
            self.phi[a, c] = -(f[0] - f[1]) / (2 * self.delta)
        sc.positions = x0
        for a in range(na):
            self.phi[a, :, 0, a, :] -= self.phi[a].sum(axis=(1, 2))

    def frequencies(self, q):
        """Frequencies in THz at Cartesian wave vectors q (rad/A, shape (k, 3)), ascending, negative if imaginary."""
        k, na = len(q), len(self.atoms)
        D = np.zeros((k, na, 3, na, 3), complex)
        for i in range(0, k, 32):
            ph = (np.exp(1j * np.einsum("kz,axbmz->kaxbm", q[i:i + 32], self.vec)) * self.w).sum(-1)
            D[i:i + 32] = np.einsum("kaxb,acxbd->kacbd", ph, self.phi)
        D = (D * self.mass[None, :, None, :, None]).reshape(k, 3 * na, 3 * na)
        D = 0.5 * (D + D.conj().transpose(0, 2, 1))
        w2 = np.linalg.eigvalsh(D)
        return np.sign(w2) * np.sqrt(np.abs(w2)) * TO_THZ

    def q(self, kpts):
        return 2 * np.pi * np.asarray(kpts) @ np.linalg.inv(self.atoms.cell.array).T

    def dos(self, mesh, sigma=0.1, points=300):
        """Gaussian-broadened density of states per mode (area 1) on a Gamma-centred mesh."""
        g = np.stack(np.meshgrid(*(np.arange(m) / m for m in mesh), indexing="ij"), -1).reshape(-1, 3)
        f = self.frequencies(self.q(g)).ravel()
        lo, hi = min(f.min(), 0) - 5 * sigma, f.max() + 5 * sigma
        x = np.linspace(lo, hi, max(points, int(np.ceil(2 * (hi - lo) / sigma)) + 1))      # grid step <= sigma / 2
        y = np.zeros_like(x)
        for i in range(0, len(f), chunk := max(1, 2_000_000 // len(x))):
            y += np.exp(-0.5 * ((x[:, None] - f[None, i:i + chunk]) / sigma) ** 2).sum(1)
        y /= sigma * np.sqrt(2 * np.pi) * len(f)
        return x, y

    def analyse(self, path, mesh, sigma=0.1):
        """Result dict: bands along an ase BandPath, labelled points, DOS per mode, imaginary-mode check."""
        f = self.frequencies(self.q(path.kpts))
        x, special, labels = path.get_linear_kpoint_axis()
        gx, gy = self.dos(mesh, sigma)
        special, labels = merge_labels(special, labels)
        out = dict(x=x.tolist(), bands=f.T.tolist(), special=special, labels=labels,
                   dos=dict(f=gx.tolist(), g=gy.tolist()), f_min=float(f.min()), f_max=float(f.max()),
                   n_atoms=len(self.atoms), supercell=list(self.n), notes=[])
        if self.reduced_from and self.reduced_from != len(self.atoms):
            out["notes"].insert(0, f"Reduced to the primitive cell: {self.reduced_from} -> {len(self.atoms)} atoms.")
        if f.min() < -0.05:
            out["notes"].append(f"Imaginary modes down to {f.min():.2f} THz: the structure is not a minimum "
                                "(relax it with its cell first), or the supercell is too small.")
        return out
