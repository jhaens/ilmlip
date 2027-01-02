"""MD analysis of a recorded run: MSD and autocorrelations (tidynamics) and the RDF (ase neighbour list)."""
import math

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.neighborlist import natural_cutoffs, neighbor_list

MAX_ATOM_FRAMES = 5_000_000     # positions and velocities of this many atom-frames, about 120 MB
VACF_PS = 2.0                   # longest lag of the velocity autocorrelation
RDF_FRAMES = 200
RDF_MAX = 6.0                   # Angstrom


class Record:
    """Positions, velocities and cell every `stride` steps: about 1 fs apart with H, else 5 fs, more to stay in budget."""

    def __init__(self, atoms, dt_fs, steps):
        n = len(atoms)
        target = 1.0 if 1 in atoms.numbers else 5.0
        self.stride = max(1, int(target / dt_fs + 1e-9), math.ceil(steps / max(1, MAX_ATOM_FRAMES // n - 1)))
        size = steps // self.stride + 1
        self.pos, self.vel = (np.empty((size, n, 3), np.float32) for _ in range(2))
        self.cell = np.empty((size, 3, 3), np.float32)
        self.dt_ps = self.stride * dt_fs / 1000
        self.numbers, self.masses, self.pbc = atoms.numbers.copy(), atoms.get_masses(), atoms.pbc.copy()
        self.fixed = bool(atoms.constraints)
        self.free = np.ones(n, bool)        # not held by FixAtoms
        for c in atoms.constraints:
            if isinstance(c, FixAtoms):
                self.free[c.get_indices()] = False
        self.atoms, self.n = atoms, 0

    def __call__(self):
        k = self.n
        if k < len(self.pos) and len(self.atoms) == len(self.numbers):
            self.pos[k], self.vel[k], self.cell[k] = self.atoms.positions, self.atoms.get_velocities(), self.atoms.cell.array
            self.n += 1

    def summary(self):
        return dict(frames=self.n, spacing_fs=1000 * self.dt_ps, length_ps=max(0, self.n - 1) * self.dt_ps)


def _start(rec, skip_ps):
    k = int(round(max(0.0, float(skip_ps)) / rec.dt_ps))
    if rec.n - k < 4:
        raise ValueError("too few samples after the skipped time: skip less or run longer")
    return k


def _drift_free(rec, x):
    """x (frames, atoms, 3) without the motion of the centre of mass; untouched when atoms are fixed."""
    if rec.fixed:
        return lambda i: x[:, i].astype(float)
    com = np.einsum("tij,i->tj", x, rec.masses / rec.masses.sum(), dtype=float)
    return lambda i: x[:, i] - com


def _elements(rec):
    """(symbol, indices) of the atoms free to move, per element."""
    if not rec.free.any():
        raise ValueError("all atoms are fixed")
    return [(s, np.flatnonzero((rec.numbers == z) & rec.free)) for s, z in
            sorted((Atoms(numbers=[z]).get_chemical_symbols()[0], z) for z in set(rec.numbers[rec.free].tolist()))]


def msd(rec, skip_ps=0.0):
    """MSD (A^2) per element against the lag time (ps)."""
    import tidynamics
    k = _start(rec, skip_ps)
    get = _drift_free(rec, rec.pos[k:rec.n])
    series = [(s, np.maximum(sum(tidynamics.msd(get(i)) for i in ids) / len(ids), 0)) for s, ids in _elements(rec)]     # FFT noise at lag 0
    return _result(rec, series)


def vacf(rec, skip_ps=0.0):
    """Normalised velocity autocorrelation per element."""
    import tidynamics
    k = _start(rec, skip_ps)
    get = _drift_free(rec, rec.vel[k:rec.n])
    lags = min((rec.n - k) // 2, int(VACF_PS / rec.dt_ps) + 1)
    series = []
    for s, ids in _elements(rec):
        c = sum(tidynamics.acf(get(i))[:lags] for i in ids) / len(ids)
        if c[0] > 0:
            series.append((s, c / c[0]))
    return _result(rec, series)


def bonds(rec, a, b):
    """The (i, j) atom pairs of elements a-b that are neighbours in the first recorded frame."""
    first = Atoms(numbers=rec.numbers, positions=rec.pos[0], cell=rec.cell[0], pbc=rec.pbc)
    i, j = neighbor_list("ij", first, natural_cutoffs(first, mult=1.2))     # 1.0 misses C-H and thermally stretched bonds
    za, zb = atomic_numbers[a], atomic_numbers[b]
    keep = (rec.numbers[i] == za) & (rec.numbers[j] == zb) & ((i < j) if za == zb else True)
    return sorted(set(zip(i[keep].tolist(), j[keep].tolist())))


def rotation(rec, a, b, skip_ps=0.0):
    """C1 = <u(0).u(t)> and C2 = <P2(u(0).u(t))> of the unit vectors along the a-b bonds."""
    import tidynamics
    k = _start(rec, skip_ps)
    pairs = bonds(rec, a, b)
    if not pairs:
        raise ValueError(f"no {a}-{b} bonds in the first frame")
    i, j = np.array(pairs).T
    d = (rec.pos[k:rec.n, j] - rec.pos[k:rec.n, i]).astype(float)       # (frames, bonds, 3)
    if rec.pbc.any():
        for t in range(len(d)):
            d[t] = find_mic(d[t], rec.cell[k + t], rec.pbc)[0]
    u = d / np.linalg.norm(d, axis=2, keepdims=True)
    lags = (rec.n - k) // 2
    c1 = sum(tidynamics.acf(u[:, m])[:lags] for m in range(len(pairs))) / len(pairs)
    c2 = sum(tidynamics.acf((u[:, m, :, None] * u[:, m, None, :]).reshape(len(u), 9))[:lags] for m in range(len(pairs))) / len(pairs)
    series = [("C1", c1), ("C2", 1.5 * c2 - 0.5)]
    out = _result(rec, series)
    out.update(bonds=len(pairs), decay=[_decay(out["x"], y) for _, y in series])
    return out


def _decay(t, c):
    """The first time c falls to 1/e, or None."""
    below = np.flatnonzero(c <= 1 / math.e)
    if not len(below):
        return None
    k = int(below[0])
    return float(np.interp(1 / math.e, [c[k], c[k - 1]], [t[k], t[k - 1]])) if k else 0.0


def rdf(rec, skip_ps=0.0):
    """g(r) to RDF_MAX of all atoms and of every pair of elements, averaged over up to RDF_FRAMES frames."""
    k = _start(rec, skip_ps)
    if not rec.pbc.all():
        raise ValueError("the radial distribution function needs a cell that is periodic in all three directions")
    frames = np.unique(np.linspace(k, rec.n - 1, min(RDF_FRAMES, rec.n - k)).astype(int))
    cells = rec.cell[frames].astype(float)
    volume = np.abs(np.linalg.det(cells))
    width = min((volume / np.linalg.norm(np.cross(cells[:, (m + 1) % 3], cells[:, (m + 2) % 3]), axis=1)).min() for m in range(3))
    # every unordered pair once (g_ab = g_ba); None stands for all atoms
    species = sorted((chemical_symbols[z], rec.numbers == z) for z in set(rec.numbers.tolist()))
    every = np.ones(len(rec.numbers), bool)
    pairs = [("all", every, every)] + [(f"{a}-{b}", x, y) for m, (a, x) in enumerate(species) for b, y in species[m:]]
    edges = np.linspace(0, RDF_MAX, 151)
    shell = 4 * math.pi / 3 * np.diff(edges ** 3)
    g = np.zeros((len(pairs), len(shell)))
    # not ase's get_rdf: it drops an atom whose only partner has index 0.  The list counts all periodic images,
    # so a cell smaller than 2 RDF_MAX gives the g(r) of its supercell
    for t, v in zip(frames, volume):
        i, j, d = neighbor_list("ijd", Atoms(numbers=rec.numbers, positions=rec.pos[t], cell=rec.cell[t], pbc=True), RDF_MAX)
        for row, (_, x, y) in zip(g, pairs):
            row += np.histogram(d[x[i] & y[j]], edges)[0] * v / (x.sum() * y.sum() * shell)
    out = dict(x=((edges[:-1] + edges[1:]) / 2).tolist(), series=[[name, (row / len(frames)).tolist()] for (name, _, _), row in zip(pairs, g)])
    if width < 2 * RDF_MAX:
        out["note"] = f"The cell is narrower than {2 * RDF_MAX:.0f} Å: beyond half its width g(r) repeats periodic images."
    return out


def _result(rec, series):
    t = np.arange(len(series[0][1])) * rec.dt_ps
    return dict(x=t.tolist(), series=[[s, np.asarray(y).tolist()] for s, y in series])
