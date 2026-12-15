"""ILMlip checkpoint (.pt) to the engine .bin, numpy only (no torch, no scipy, no ilmlip).

    from ptconvert import convert
    bin_bytes = convert(open("model.pt", "rb").read())

Same bytes as docs/wasm/export_model.py --own: all trained elements, charge 0 and multiplicity 1 folded in.
The checkpoint is read with a restricted unpickler (tensors and plain containers only); everything the
package derives from the hyperparameters is rebuilt here, and the stored coupling tables are checked against it.
"""
import collections
import io
import itertools
import json
import pickle
import struct
import zipfile
from functools import lru_cache
from math import factorial, sqrt

import numpy as np

MAGIC, VERSION, CPU_TAG = 0x67686370, 5, 3000
N_GROUPS = 32

SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
           "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
           "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
COVALENT = [0.2, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05,
            1.02, 1.06, 2.03, 1.76, 1.7, 1.6, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.2, 1.19,
            1.2, 1.2, 1.16, 2.2, 1.95, 1.9, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
            1.39, 1.38, 1.39, 1.4, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92,
            1.89, 1.9, 1.87, 1.87, 1.75, 1.7, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.4,
            1.5, 1.5, 2.6, 2.21, 2.15, 2.06, 2.0, 1.96, 1.9, 1.87, 1.8, 1.69] + [2.0] * 19


# reading the checkpoint

_STORAGES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8", "IntStorage": "<i4",
             "ShortStorage": "<i2", "ByteStorage": "u1", "CharStorage": "i1", "BoolStorage": "?",
             "HalfStorage": "<f2"}


def _rebuild_tensor(storage, offset, size, stride, *_):
    size, stride = tuple(size), tuple(stride)
    if not size:
        return storage[offset].copy()
    item = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], size, [s * item for s in stride]).copy()


class _Unpickler(pickle.Unpickler):
    def __init__(self, fh, zf, prefix):
        super().__init__(fh)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch" and name in _STORAGES:
            return np.dtype(_STORAGES[name])
        raise ValueError(f"checkpoint refused: it references {module}.{name}")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and pid[0] == "storage"):
            raise ValueError("checkpoint refused: unknown persistent id")
        dtype, key = pid[1], pid[2]
        return np.frombuffer(self.zf.read(f"{self.prefix}data/{key}"), dtype)


def read_checkpoint(data):
    """The checkpoint dict with tensors as numpy arrays."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("not a PyTorch zip checkpoint (re-save it with a recent torch.save)") from None
    pkl = [n for n in zf.namelist() if n.endswith("data.pkl")]
    if len(pkl) != 1:
        raise ValueError("not a PyTorch zip checkpoint")
    prefix = pkl[0][:-len("data.pkl")]
    if prefix + "byteorder" in zf.namelist() and zf.read(prefix + "byteorder") != b"little":
        raise ValueError("big-endian checkpoints are not supported")
    return _Unpickler(io.BytesIO(zf.read(pkl[0])), zf, prefix).load()


# couplings (ilmlip/coupling.py)

Table = collections.namedtuple("Table", "meta rows_a rows_b factors dest")
Function = collections.namedtuple("Function", "l path rows")
ZERO = 1e-12
DUP_LMAX = 5
PAIR00 = ((), 0, (), 0)


def angular(u, lmax):
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    one = np.ones_like(z)
    cos_part, sin_part = [one], [np.zeros_like(z)]
    for _ in range(lmax):
        c, s = cos_part[-1], sin_part[-1]
        cos_part.append(x * c - y * s)
        sin_part.append(y * c + x * s)
    deriv = {}
    for k in range(lmax + 1):
        deriv[k, k] = float(np.prod(np.arange(1, 2 * k, 2))) * one
        if k < lmax:
            deriv[k + 1, k] = (2 * k + 1) * z * deriv[k, k]
        for l in range(k + 2, lmax + 1):
            deriv[l, k] = ((2 * l - 1) * z * deriv[l - 1, k] - (l + k - 1) * deriv[l - 2, k]) / (l - k)
    rows = []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            k = abs(m)
            scale = sqrt((2 - (m == 0)) * (2 * l + 1) * factorial(l - k) / factorial(l + k))
            rows.append(scale * deriv[l, k] * (sin_part[k] if m < 0 else cos_part[k]))
    return np.stack(rows, -1)


@lru_cache(maxsize=None)
def _sphere(degree):
    z, wz = np.polynomial.legendre.leggauss(degree // 2 + 1)
    phi = 2 * np.pi * np.arange(degree + 1) / (degree + 1)
    rho = np.sqrt(1.0 - z * z)[:, None]
    points = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.repeat(z[:, None], len(phi), 1)], -1)
    return points.reshape(-1, 3), np.repeat(wz / (2 * len(phi)), len(phi))


@lru_cache(maxsize=None)
def coupling_tensor(l1, l2, L):
    u, w = _sphere(l1 + l2 + L)
    Y = angular(u, max(l1, l2, L))
    y1, y2, yL = (Y[:, l * l:(l + 1) * (l + 1)] for l in (l1, l2, L))
    proj = np.einsum("p,pM,pa,pb->Mab", w, yL, y1, y2)
    image = np.einsum("Mab,pa,pb->pM", proj, y1, y2)
    scale = np.einsum("p,pM,pM->", w, image, yL) / (2 * L + 1)
    C = proj / scale
    C[np.abs(C) < ZERO] = 0.0
    return C


def uncoupled(lmax):
    return [(l, m, ()) for l in range(lmax + 1) for m in range(-l, l + 1)]


def functions(basis):
    found = {}
    for row, (l, m, path) in enumerate(basis):
        found.setdefault((l, path), {}).setdefault(m, row)
    out = []
    for (l, path), rows in found.items():
        if sorted(rows) != list(range(-l, l + 1)):
            raise ValueError(f"function {path} of degree {l}: components {sorted(rows)}")
        out.append(Function(l, path, np.array([rows[m] for m in range(-l, l + 1)])))
    return out


def couple(A, B, lmax, Lmax, symmetric=False, drop=None):
    drop = duplicates() if drop is None else drop
    fa = [f for f in functions(A) if f.l <= lmax]
    if symmetric:
        first = lambda f: (-f.l, f.path)
        pairs = [tuple(sorted((f, g), key=first)) for f, g in itertools.combinations_with_replacement(fa, 2)]
    else:
        pairs = list(itertools.product(fa, [f for f in functions(B) if f.l <= lmax]))
    meta, parts = [], []
    for f, g in pairs:
        path = (f.path, f.l, g.path, g.l)
        square = symmetric and f is g
        for L in range(abs(f.l - g.l), min(f.l + g.l, Lmax) + 1):
            if (f.l + g.l + L) % 2 or (path, L) in drop:
                continue
            C = coupling_tensor(f.l, g.l, L)
            if square:
                C = np.triu(C + C.transpose(0, 2, 1)) - C * np.eye(len(f.rows))
            for M in range(-L, L + 1):
                a, b = np.nonzero(np.abs(C[M + L]) > ZERO)
                if len(a):
                    parts.append((f.rows[a], g.rows[b], C[M + L][a, b], len(meta)))
                    meta.append((L, M, path))
    if not meta:
        raise ValueError("no coupling survived the filters")
    rows_a, rows_b, factors = (np.concatenate([p[k] for p in parts]) for k in range(3))
    dest = np.concatenate([np.full(len(p[0]), p[3]) for p in parts])
    return Table(meta, rows_a.astype(np.int64), rows_b.astype(np.int64), factors.astype(float),
                 dest.astype(np.int64))


def evaluate(t, x, y):
    """Functions of table t on x[sample, rows_a], y[sample, rows_b]; dest is non-decreasing, one run per output."""
    starts = np.flatnonzero(np.r_[True, np.diff(t.dest) != 0])
    step = max(1, 20_000_000 // len(t.dest))
    return np.concatenate([np.add.reduceat((x[i:i + step, t.rows_a] * y[i:i + step, t.rows_b]) * t.factors,
                                           starts, axis=1) for i in range(0, len(x), step)])


@lru_cache(maxsize=None)
def duplicates():
    A = uncoupled(DUP_LMAX)
    aa = couple(A, A, DUP_LMAX, DUP_LMAX, symmetric=True, drop=())
    x = np.random.default_rng(0).normal(size=(16, len(A)))
    xaa = evaluate(aa, x, x)
    out = set()
    for t, y in ((couple(aa.meta, A, DUP_LMAX, DUP_LMAX, drop=()), x),
                 (couple(aa.meta, aa.meta, DUP_LMAX, DUP_LMAX, symmetric=True, drop=()), xaa)):
        v, values = evaluate(t, xaa, y), {}
        for k, (L, M, path) in enumerate(t.meta):
            values.setdefault((L, path), np.zeros((len(x), 2 * L + 1)))[:, M + L] = v[:, k]
        for L in {L for L, _ in values}:
            group = sorted((h for l, h in values if l == L),
                           key=lambda h: (not (h[0] == PAIR00 and h[1] == 0), h[3], h))
            u = np.array([values[L, h].ravel() / np.linalg.norm(values[L, h]) for h in group])
            same = np.abs(u @ u.T) > 1 - 1e-9
            for i, h in enumerate(group):
                if same[i, :i].any():
                    out.add((h, L))
    return frozenset(out)


# model structure (ilmlip/model.py)

class Products:
    def __init__(self, base, lmax, lmax_feat, order, Lmax):
        self.meta, self.couplings = {1: base}, {}
        if order >= 2:
            t = self.couplings["c2"] = couple(base, base, lmax, Lmax[2], symmetric=True)
            self.meta[2] = t.meta
        if order >= 3:
            t = self.couplings["c3"] = couple(self.meta[2], base, lmax_feat, Lmax[3])
            self.meta[3] = t.meta
        if order >= 4:
            t = self.couplings["c4"] = couple(self.meta[2], self.meta[2], lmax_feat, Lmax[4], symmetric=True)
            self.meta[4] = t.meta


class Reduce:
    def __init__(self, prod, lmax_out, partial, mix):
        """mix(l, n_functions) gives the weights [function, in, out] of degree l."""
        self.n_lm, self.parts, self.mix, self.pick = (lmax_out + 1) ** 2, {}, {}, {}
        for l in range(lmax_out + 1):
            self.parts[l] = []
            for order, rows in prod.meta.items():
                picked = [f.rows for f in functions(rows) if f.l == l]
                if picked:
                    self.pick[l, order] = np.stack(picked).reshape(-1)
                    self.parts[l].append((order, len(picked)))
            n_fun = sum(n for _, n in self.parts[l])
            if not n_fun:
                if not partial:
                    raise ValueError(f"no product function of degree {l} for the messages")
                continue
            self.mix[l] = mix(l, n_fun)
        self.orders = sorted({o for parts in self.parts.values() for o, _ in parts})

    def per_function(self, order):
        rows, slots, weights = [], [], []
        for l, parts in self.parts.items():
            first = 0
            for o, n in parts:
                if o == order:
                    rows.append(self.pick[l, o])
                    slots.append(np.tile(l * l + np.arange(2 * l + 1), n))
                    weights.append(np.repeat(self.mix[l][first:first + n], 2 * l + 1, axis=0))
                first += n
        return np.concatenate(rows), np.concatenate(slots), np.concatenate(weights)


HPARAMS = dict(rcut=5.0, lmax=3, lmax_feat=1, n_basis=8, n_channels=12, product_order=3, lmax_ind=1, n_layers=2,
               n_message=12, hidden=(64,), embed_dim=8, zbl=False, zbl_factor=0.65, rcut_elem=None,
               charge_spin=False, max_charge=10, max_spin=11, taper=None, gram_rank=16, bispec_rank=8, stress=True,
               bound=None, bond_scale=0.05, feat_bound=None, zbl_switch=None)


def silu(x):
    return x / (1.0 + np.exp(-x))


class Module:
    """What pack() reads from an ILMlip module, built from the hyperparameters and the state dict."""

    def __init__(self, ck):
        sd = ck.get("model", ck)
        if not isinstance(sd, dict) or not any(k.split(".")[0] == "edge_weights" for k in sd):
            raise ValueError(f"not an ilmlip checkpoint (keys {list(ck)[:8]})")
        sd = dict(sd)

        def take(name):
            if name not in sd:
                raise ValueError(f"checkpoint lacks {name}")
            x = np.asarray(sd.pop(name))
            return x.astype(np.float64) if x.dtype.kind == "f" else x

        def table(name, t):
            """Rebuilt coupling table; the stored one must agree (as model.load checks)."""
            for key, mine in (("rows_a", t.rows_a), ("rows_b", t.rows_b), ("dest", t.dest)):
                if not np.array_equal(take(f"{name}.{key}"), mine):
                    raise ValueError(f"{name}.{key} is not the table this package builds")
            if not np.allclose(take(f"{name}.factors"), t.factors, rtol=1e-6, atol=1e-7):
                raise ValueError(f"{name}.factors is not the table this package builds")
            return t

        def products(name, P):
            for key, t in P.couplings.items():
                table(f"{name}.couplings.{key}", t)
            return P

        hp = dict(HPARAMS)
        hp.update({k: v for k, v in (ck.get("hparams") or {}).items() if k in HPARAMS})
        self.species = list(ck["species"])
        self.hp = hp
        self.rcut, self.lmax, self.n_layers = float(hp["rcut"]), int(hp["lmax"]), int(hp["n_layers"])
        self.lmax_feat, self.lmax_ind = int(hp["lmax_feat"]), int(hp["lmax_ind"])
        self.n_basis, self.n_channels, self.n_message = int(hp["n_basis"]), int(hp["n_channels"]), int(hp["n_message"])
        order, taper = int(hp["product_order"]), hp["taper"]
        lmax, lmax_feat, lmax_ind, L, n_message = self.lmax, self.lmax_feat, self.lmax_ind, self.n_layers, self.n_message
        hidden = tuple(hp["hidden"])
        if not lmax_ind <= lmax_feat <= lmax or L < 2 or not hidden:
            raise ValueError("unsupported hyperparameters")
        if taper is not None:
            taper = [int(c) for c in taper]
            self.n_channels = taper[0]
        self.taper = taper
        self.chan = taper or [self.n_channels] * (lmax + 1)
        self.groups = [(lmax, 0, self.n_channels)] if taper is None else [
            (g, taper[g + 1] if g < lmax else 0, taper[g]) for g in range(lmax + 1)
            if taper[g] > (taper[g + 1] if g < lmax else 0)]
        Lmax = {2: lmax_feat, 3: max(lmax_ind, 1), 4: 0}
        self.zbl, self.zbl_factor = bool(hp["zbl"]), float(hp["zbl_factor"])
        self.bound, self.feat_bound, self.zbl_switch = hp["bound"], hp["feat_bound"], hp["zbl_switch"]
        self.bond_scale, self.stress = float(hp["bond_scale"]), bool(hp["stress"])
        self.charge_spin, self.max_charge, self.max_spin = bool(hp["charge_spin"]), int(hp["max_charge"]), int(hp["max_spin"])

        # weights
        if taper is None:
            self.edge_weights, self.film_weights = list(take("edge_weights")), list(take("film_weights"))
        else:
            self.edge_weights = [take(f"edge_weights.{l}") for l in range(len(taper))]
            self.film_weights = [take(f"film_weights.{l}") for l in range(len(taper))]
        self.type_feat, self.embed_w, self.chem0_w = take("type_feat"), take("embed_proj.weight"), take("chem0.weight")
        self.film = [take(f"film.{i}.{p}") for i in (0, 2) for p in ("weight", "bias")]

        # products and messages
        if taper is None:
            self.prod0 = [products("prod0", Products(uncoupled(lmax), lmax, lmax_feat, order, Lmax))]
            names = ["prod0"]
        else:
            self.prod0 = [products(f"prod0.{b}", Products(uncoupled(g), g, lmax_feat, order, Lmax))
                          for b, (g, _, _) in enumerate(self.groups)]
            names = [f"prod0.{b}" for b in range(len(self.groups))]
        c = couple(uncoupled(lmax_feat), uncoupled(lmax_ind), lmax_feat, lmax_feat)
        self.ycouple = []
        for t in range(1, L):
            self.ycouple.append(table(f"ycouple.{t - 1}", c))
        self.prods = [products(f"prods.{t - 1}", Products(c.meta, lmax_feat, lmax_feat, order, Lmax))
                      for t in range(1, L - 1)]
        self.reduces, prev = [], self.prod0
        for t in range(1, L):
            if t == 1 and taper is not None:
                self.reduces.append([Reduce(P, lmax_ind, True,
                                            lambda l, n, b=b: take(f"reduces.0.{b}.mix{l}"))
                                     for b, P in enumerate(self.prod0)])
            else:
                self.reduces.append([Reduce(prev[0], lmax_ind, False, lambda l, n, t=t: take(f"reduces.{t - 1}.mix{l}"))])
            if t < L - 1:
                prev = [self.prods[t - 1]]

        # the L = 0 rows of every product, read out
        self.n_features, self.inv_keys, self.group_keys, self.inv = 0, [], [], {}

        def read(name, keys, key, P, n_ch):
            for o, meta in P.meta.items():
                if any(r[0] == 0 for r in meta):
                    self.inv[f"{name}_{o}"] = take(f"{name}_{o}")
                    keys.append((key, o))
                    self.n_features += n_ch * len(self.inv[f"{name}_{o}"])

        if taper is None:
            read("inv0", self.inv_keys, 0, self.prod0[0], self.n_channels)
        else:
            for b, (P, (_, lo, hi)) in enumerate(zip(self.prod0, self.groups)):
                read(f"inv0g{b}", self.group_keys, b, P, hi - lo)
        for t, P in enumerate(self.prods, 1):
            read(f"inv{t}", self.inv_keys, t, P, n_message)

        # the last layer's readout features
        r, rb = min(int(hp["gram_rank"]), n_message), int(hp["bispec_rank"])
        self.gram_rows, self.gram_proj, self.bispec_proj = [], [], []
        for l in range(lmax_feat + 1):
            rows = np.stack([f.rows for f in functions(c.meta) if f.l == l])
            self.gram_rows.append(rows.reshape(-1))
            self.gram_proj.append(take(f"gram_proj.{l}"))
            self.bispec_proj.append(take(f"bispec_proj.{l}"))
            if self.gram_proj[-1].shape != (len(rows) * n_message, r) or self.bispec_proj[-1].shape[1] != rb:
                raise ValueError("gram_proj/bispec_proj do not match the hyperparameters")
            if l == 0:
                self.n_features += len(rows) * n_message
        self.bispec = products("bispec", Products(uncoupled(lmax_feat), lmax_feat, lmax_feat, 3,
                                                  {2: lmax_feat, 3: 0, 4: 0}))
        self.n_features += (lmax_feat + 1) * r * (r + 1) // 2 + rb * len(self.bispec.meta[3])

        self.readout = [(take(f"readout.{2 * h}.weight"), take(f"readout.{2 * h}.bias")) for h in range(len(hidden))]
        self.elem_bias, self.head, self.atomic_energies = take("elem_bias"), take("head"), take("atomic_energies")
        self.energy_scale = float(take("energy_scale"))
        self.feat_mean, self.feat_std = take("feat_mean"), take("feat_std")
        if len(self.feat_mean) != self.n_features or self.readout[0][0].shape[1] != self.n_features:
            raise ValueError("feature count mismatch")
        self.bond_rms = take("bond_rms") if self.bound else None
        sd.pop("vc_cutoffs", None)
        if self.charge_spin:
            self.charge = {k: take(k) for k in ("charge_embed", "spin_embed", "charge_bias", "spin_bias")}
        if sd:
            raise ValueError(f"unexpected entries in the checkpoint: {sorted(sd)[:6]}")
        self.rcut_elem = {str(k): float(v) for k, v in hp["rcut_elem"].items()} if hp["rcut_elem"] else None

    def keep_trained(self):
        """Only the elements with a reference energy (export_model.subset)."""
        keep = [k for k, e in enumerate(self.atomic_energies) if e != 0]
        self.species = [self.species[k] for k in keep]
        self.elem_bias, self.head, self.atomic_energies = self.elem_bias[keep], self.head[keep], self.atomic_energies[keep]
        self.type_feat = self.type_feat[keep]
        if self.rcut_elem:
            self.rcut_elem = {s: self.rcut_elem[s] for s in self.species}

    def n_parameters(self):
        arrays = (self.edge_weights + self.film_weights + self.film + self.gram_proj + self.bispec_proj
                  + [self.embed_w, self.chem0_w, self.elem_bias, self.head, self.atomic_energies]
                  + [w for red in self.reduces for r in red for w in r.mix.values()]
                  + [x for wb in self.readout for x in wb] + (list(self.charge.values()) if self.charge_spin else []))
        return sum(int(a.size) for a in arrays)

    def film_table(self, z):
        S = len(self.species)
        x = np.concatenate([np.broadcast_to(z[:, None], (S, S, z.shape[1])),
                            np.broadcast_to(z[None], (S, S, z.shape[1]))], -1).reshape(S * S, -1)
        (w0, b0, w2, b2) = self.film
        return silu(x @ w0.T + b0) @ w2.T + b2

    def fold_charge_spin(self, charge=None, spin=None):
        """The plain model for this charge and multiplicity; returns (charge, spin) or None."""
        self.film_z = self.type_feat @ self.embed_w.T
        if not self.charge_spin:
            return None
        charge, spin = (0 if charge is None else charge), (1 if spin is None else spin)
        q, s = int(charge) + self.max_charge, int(spin) - 1
        if not (0 <= q <= 2 * self.max_charge and 0 <= s < self.max_spin):
            raise ValueError(f"charge {charge} / multiplicity {spin} outside the model's tables")
        ch = self.charge
        self.embed_w = self.embed_w.copy()
        self.embed_w[:, :N_GROUPS] += (ch["charge_embed"][q] + ch["spin_embed"][s])[:, None]
        w, b = self.readout[0]
        self.readout[0] = (w, b + ch["charge_bias"][q] + ch["spin_bias"][s])
        return int(charge), int(spin)


# pair cutoffs (ilmlip/vcut.py)

def pair_cutoffs(species, rcut, rcut_elem):
    rc = np.array([float(rcut_elem.get(s, rcut)) for s in species])
    if not ((rc > 0) & (rc <= rcut)).all():
        raise ValueError(f"rcut_elem: every cutoff must lie in (0, rcut] = (0, {rcut:g}]")
    return np.maximum(rc[:, None], rc[None, :])


# the engine arrays (ilmlip/cpu.py)

def _rows(P, need):
    need = {o: set(need.get(o, ())) for o in (1, 2, 3, 4)}
    terms = {}
    for o, key, lb, rb in ((4, "c4", 2, 2), (3, "c3", 2, 1), (2, "c2", 1, 1)):
        if key not in P.couplings:
            if need[o]:
                raise ValueError(f"rows of order {o} read but not computed")
            continue
        c = P.couplings[key]
        keep = np.isin(c.dest, sorted(need[o]))
        terms[o] = [(int(a), int(b), float(g), int(s)) for a, b, g, s in
                    zip(c.rows_a[keep], c.rows_b[keep], c.factors[keep], c.dest[keep])]
        for a, b, _, _ in terms[o]:
            need[lb].add(a)
            need[rb].add(b)
    nbase = len(P.meta[1])
    where, nrows = {1: {r: r for r in range(nbase)}}, nbase
    for o in (2, 3, 4):
        where[o] = {r: nrows + k for k, r in enumerate(sorted(need[o]))}
        nrows += len(need[o])
    src = {2: (1, 1), 3: (2, 1), 4: (2, 2)}
    return where, nrows, [(where[src[o][0]][a], where[src[o][1]][b], where[o][s], g)
                          for o in (2, 3, 4) for a, b, g, s in terms.get(o, [])]


def _put_block(I, D, C, lo, nbase, nrows, nl, flat, frows):
    I += [C, lo, nbase, nrows, nl, len(flat), len(frows)]
    for a, b, o, _ in flat:
        I += [a, b, o]
    D.append(np.array([g for *_, g in flat]))
    I += frows


def pack(m):
    S, L = len(m.species), m.n_layers
    hidden = m.readout
    I = [MAGIC, VERSION, S, L, m.lmax, m.lmax_feat, m.n_basis, 5, int(m.zbl), len(hidden)]
    D = [[m.rcut, m.zbl_factor, m.energy_scale]]

    z = m.type_feat @ m.embed_w.T
    chem0 = z @ m.chem0_w.T
    weights = m.edge_weights

    blocks = [[(P, hi - lo, lo, g + 1,
                [((b, o), m.inv[f"inv0g{b}_{o}"]) for bb, o in m.group_keys if bb == b] if m.taper else
                [((0, o), m.inv[f"inv0_{o}"]) for t, o in m.inv_keys if t == 0])
               for b, (P, (g, lo, hi)) in enumerate(zip(m.prod0, m.groups))]]
    for t in range(1, L):
        P = m.prods[t - 1] if t <= len(m.prods) else None
        blocks.append([(P, m.n_message, 0, m.lmax_feat + 1,
                        [((t, o), m.inv[f"inv{t}_{o}"]) for tt, o in m.inv_keys if tt == t])])
    reduces = m.reduces

    cols, at = {}, 0
    for b, o in m.group_keys:
        cols[(0, b, o)] = at
        at += blocks[0][b][1] * len(m.inv[f"inv0g{b}_{o}"])
    for t, o in m.inv_keys:
        cols[(t, 0, o)] = at
        at += (m.n_channels if t == 0 else m.n_message) * len(m.inv[f"inv{t}_{o}"])
    scalars = m.gram_rows[0].tolist()
    gram_col = at + m.n_message * len(scalars)

    rowmaps, feat_cols = [], []
    for t in range(L):
        I.append(1000 + t)
        I.append(len(blocks[t]))
        maps = []
        for b, (P, C, lo, nl, read) in enumerate(blocks[t]):
            need = {}
            for (_, o), rows in read:
                need.setdefault(o, set()).update(int(x) for x in rows)
            if t < L - 1:
                for o in reduces[t][b].orders:
                    need.setdefault(o, set()).update(int(x) for x in reduces[t][b].per_function(o)[0])
            if P is None:
                nbase = len(m.ycouple[t - 1].meta)
                where, nrows, flat = {1: {r: r for r in range(nbase)}}, nbase, []
            else:
                nbase = len(P.meta[1])
                where, nrows, flat = _rows(P, need)
            maps.append(where)
            frows = []
            for (a, o), rows in read:
                key = (t, a if t == 0 and m.taper else 0, o)
                for rr, r in enumerate(int(x) for x in rows):
                    frows.append(where[o][r])
                    feat_cols += [cols[key] + c * len(rows) + rr for c in range(C)]
            if P is None:
                for f, r in enumerate(scalars):
                    frows.append(r)
                    feat_cols += [at + c * len(scalars) + f for c in range(C)]
            _put_block(I, D, C, lo, nbase, nrows, nl, flat, frows)
        rowmaps.append(maps)
        if t > 0:
            rows = []
            for b, red in enumerate(reduces[t - 1]):
                for o in red.orders:
                    used, slot, w = red.per_function(o)
                    rows += [(b, rowmaps[t - 1][b][o][r], s, w[f])
                             for f, (r, s) in enumerate(zip(used.tolist(), slot.tolist()))]
            yc = m.ycouple[t - 1]
            I += [reduces[t - 1][0].n_lm, len(rows), len(yc.dest)]
            for b, s_, t_, w in rows:
                I += [b, s_, t_]
                D.append(w)
            for lm, r, g, o in zip(yc.rows_a.tolist(), yc.rows_b.tolist(), yc.factors, yc.dest.tolist()):
                I += [lm, r, o]
                D.append(g)

    r, rb = m.gram_proj[0].shape[1], m.bispec_proj[0].shape[1]
    I += [1400, r, rb]
    for l in range(m.lmax_feat + 1):
        rows = m.gram_rows[l]
        I += [len(rows) // (2 * l + 1)] + rows.tolist()
        D += [m.gram_proj[l], m.bispec_proj[l]]
    n3 = len(m.bispec.meta[3])
    where, nrows, flat = _rows(m.bispec, {3: set(range(n3))})
    bis_col = gram_col + (m.lmax_feat + 1) * r * (r + 1) // 2
    feat_cols += list(range(gram_col, bis_col))
    frows = [where[3][k] for k in range(n3)]
    for k in range(n3):
        feat_cols += [bis_col + c * n3 + k for c in range(rb)]
    _put_block(I, D, rb, 0, len(m.bispec.meta[1]), nrows, 0, flat, frows)

    n_bf = m.lmax_ind + 1
    I += [1500, n_bf] + [int(c) for c in m.chan]
    D += weights + [chem0] + m.film_weights + [m.film_table(m.film_z)]
    for l in range(n_bf):
        red = m.reduces[0]
        if not m.taper:
            D.append(red[0].mix[l][0])
        else:
            parts = sorted(((lo, r_.mix[l][0]) for r_, (gmax, lo, hi) in zip(red, m.groups) if gmax >= l),
                           key=lambda p: p[0])
            D.append(np.concatenate([w for _, w in parts], 0))

    if sorted(feat_cols) != list(range(m.n_features)):
        raise ValueError("feature count mismatch")
    I += [2000, m.n_features]
    w1, b1 = hidden[0]
    if not m.feat_bound:
        w1 = w1 / m.feat_std[None, :]
        b1 = b1 - w1 @ m.feat_mean
    w1 = w1[:, np.asarray(feat_cols)]
    bias = b1[None, :] + m.elem_bias
    for h, (w, b) in enumerate(hidden):
        w = w1 if h == 0 else w
        I += [w.shape[1], w.shape[0]]
        D += [w, bias if h == 0 else b]
    D += [m.head, m.atomic_energies]
    if m.zbl:
        zs = np.array([SYMBOLS.index(s) for s in m.species], float)
        D += [zs, np.asarray(COVALENT, float)[zs.astype(int)]]
    else:
        D += [np.zeros(S), np.zeros(S)]
    I += [2500, int(bool(m.bound)), int(bool(m.feat_bound)), int(bool(m.zbl_switch))]
    D.append(np.array([m.bond_scale, m.bound or 0.0, m.feat_bound or 0.0, m.zbl_switch or 0.0]))
    if m.bound:
        D.append(m.bond_rms)
    if m.feat_bound:
        D += [m.feat_mean[feat_cols], m.feat_std[feat_cols]]
    rc = pair_cutoffs(m.species, m.rcut, m.rcut_elem) if m.rcut_elem else None
    if rc is not None:
        I.append(CPU_TAG)
        D += [(m.rcut / rc).reshape(-1), (rc * rc).reshape(-1)]
    I.append(MAGIC)
    return (np.asarray(I, np.int64), np.concatenate([np.asarray(x, np.float64).reshape(-1) for x in D]), rc)


def convert(data, charge=None, spin=None):
    """The engine .bin (bytes) of a checkpoint (bytes): all trained elements, charge/spin folded in."""
    m = Module(read_checkpoint(data))
    m.keep_trained()
    state = m.fold_charge_spin(charge, spin)
    if not m.charge_spin and (charge, spin) != (None, None):
        raise ValueError("charge and spin are inputs of the OMOL models only; this model has none")
    ints, floats, rc = pack(m)
    floats = floats.astype("<f4")
    arrays = [dict(name="ints", dtype="int64", shape=[len(ints)]),
              dict(name="floats", dtype="float32", shape=[len(floats)])]
    head = dict(species=[SYMBOLS.index(s) for s in m.species], rcut=float(m.rcut),
                pair_rcut=None if rc is None else rc.tolist(), precision="f32", stress=m.stress,
                charge_spin=None if state is None else list(state), n_params=m.n_parameters(), arrays=arrays)
    off = 0
    for a, x in zip(arrays, (ints, floats)):
        a["offset"], off = off, off + x.nbytes
    raw = json.dumps(head, separators=(",", ":")).encode()
    raw += b" " * (-(4 + len(raw)) % 8)
    return struct.pack("<I", len(raw)) + raw + ints.astype("<i8").tobytes() + floats.tobytes()
