"""ASE calculator over the ILMlip engine (WebAssembly in the browser).

The neighbour list is built by the wasm module next to the engine (docs/wasm/neighbours.cpp) and stays in the
engine's memory; without the module, or with the GPU readout, ase.neighborlist builds it. Rebuilt once an atom
has moved skin/2. Contracts: JsEngine, IlmlipWebCalculator.
"""
import time

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes
from ase.neighborlist import primitive_neighbor_list

MIN_DISTANCE = 0.1


def reverse_pairs(i, j, S):
    """Index of the reverse pair (j, i, -S) of every pair, and which pairs have one."""
    S = np.asarray(S, np.int64)
    n, b = int(max(i.max(initial=0), j.max(initial=0))) + 1, 2 * int(np.abs(S).max(initial=0)) + 1
    if n * n * b ** 3 <= 2 ** 63:
        def key(a, c, s):
            return (((np.asarray(a, np.int64) * n + c) * b + s[:, 0]) * b + s[:, 1]) * b + s[:, 2] + (b ** 3 - 1) // 2
        kf = key(i, j, S)
        of = np.argsort(kf)
        kf, kr = kf[of], key(j, i, -S)
        at = np.minimum(np.searchsorted(kf, kr), max(len(kf) - 1, 0))
        ok = kf[at] == kr
        return np.where(ok, of[at], -1), ok
    index = {k: c for c, k in enumerate(zip(i.tolist(), j.tolist(), map(tuple, S.tolist())))}
    rev = np.array([index.get((b_, a_, (-s[0], -s[1], -s[2])), -1)
                    for a_, b_, s in zip(i.tolist(), j.tolist(), S.tolist())], np.int64)
    return rev, rev >= 0


class MissingElements(ValueError):
    def __init__(self, symbols):
        self.symbols = list(symbols)
        super().__init__(f"elements not in this model: {self.symbols}")


class JsEngine:
    """The JavaScript engine (host.engine, looked up per call) behind a Python signature."""

    def __init__(self, host):
        self.host = host
        self._key, self._sent = 0, None

    def native_list(self):
        """True when the wasm module builds the list and the GPU does not read out."""
        return bool(self.host.pgNl()) and not self.host.pgGpuOn()

    def build_list(self, pos, mu, cell, pbc, rc, reach, skin):
        """Builds the list inside the engine; returns the smallest pair distance and the list's key."""
        from pyodide.ffi import to_js
        d = {"positions": np.ascontiguousarray(pos, np.float64).ravel(), "species": np.asarray(mu, np.int32),
             "cell": np.ascontiguousarray(cell, np.float64).ravel(), "pbc": np.asarray(pbc, np.int32),
             "rc": None if rc is None else np.ascontiguousarray(rc, np.float64).ravel(),
             "nsp": 0 if rc is None else len(rc), "reach": float(reach), "skin": float(skin)}
        self._key += 1
        self._sent = None
        d["key"] = self._key
        return float(self.host.pgNlBuild(to_js(d, dict_converter=_obj))), self._key

    def set_cell(self, cell):
        """New shifts for the same pairs; returns the new key."""
        from pyodide.ffi import to_js
        self._key += 1
        self._sent = None
        self.host.pgNlCell(to_js(np.ascontiguousarray(cell, np.float64).ravel()), self._key)
        return self._key

    def has_list(self, key):
        return self.host.engine.nbKey == key

    def gpu_list(self, n):
        """True when the neighbour list for n atoms is built on the GPU."""
        return bool(self.host.pgGpuOn() and self.host.pgGpuNl(n))

    def hint(self, info):
        """Cell, cutoffs and the last build time, for the GPU list's timing at the first GPU step."""
        self.nl_info = info if self.host.pgGpuOn() else None

    def _input(self, pos, mu, nb, info, key=None):
        from pyodide.ffi import to_js
        d = {"positions": np.ascontiguousarray(pos, np.float64).ravel(), "species": np.asarray(mu, np.int32)}
        if key is not None:
            d["nbKey"] = key
        if nb is not None:
            d["neighbors"] = nb
        if info is not None:
            d["nl"] = info
        return to_js(d, dict_converter=_obj)

    def compute_nl(self, pos, mu, info):
        """Like compute, with the list built on the GPU; None when the GPU path gave it up."""
        from pyodide.ffi import run_sync
        r = run_sync(self.host.pgComputeNl(self._input(pos, mu, None, info)))
        return None if r is None else self._unpack(r, len(mu))

    def compute_cached(self, pos, mu, key):
        """CPU engine step on the list the engine holds under key."""
        return self._unpack(self.host.engine.compute(self._input(pos, mu, None, None, key)), len(mu))

    def compute(self, pos, mu, off, cj, csh, rev):
        arrays = (off, cj, csh, rev)
        nb = None
        # the arrays are sent once; the engine keeps them under a key until the calculator hands over new ones
        if not (self._sent is not None and all(a is b for a, b in zip(self._sent, arrays)) and self.has_list(self._key)):
            self._key += 1
            self._sent = arrays
            nb = {"off": np.asarray(off, np.float64), "cj": np.asarray(cj, np.int32),
                  "csh": np.ascontiguousarray(csh, np.float64).ravel(), "rev": np.asarray(rev, np.int32)}
        inp = self._input(pos, mu, nb, getattr(self, "nl_info", None), self._key)
        if self.host.pgGpuOn():
            # the GPU readout is awaited from the synchronous calculator: needs JSPI (Chrome, Edge)
            from pyodide.ffi import can_run_sync, run_sync
            if can_run_sync():
                r = run_sync(self.host.pgCompute(inp))
            else:
                self.host.pgGpuOff("This browser cannot wait for the GPU here (no JSPI)")
                r = self.host.engine.compute(inp)
        else:
            r = self.host.engine.compute(inp)
        return self._unpack(r, len(mu))

    @staticmethod
    def _unpack(r, n):
        return (float(r.energy), np.asarray(r.energyPerAtom.to_py(), float),
                np.asarray(r.forces.to_py(), float).reshape(n, 3),
                np.asarray(r.virial.to_py(), float).reshape(3, 3), int(r.nbPairs))


def _obj(pairs):
    from js import Object
    from pyodide.ffi import to_js
    return Object.fromEntries(to_js(list(pairs)))


class IlmlipWebCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, engine, meta, skin=0.5, **kw):
        super().__init__(**kw)
        self.engine, self.skin = engine, float(skin)
        self.species = [int(z) for z in meta["species"]]
        self.rcut = float(meta["rcut"])
        pr = meta.get("pair_rcut")
        # a JSON null arrives as JsNull, which has no length
        self.pair_rcut = None if not hasattr(pr, "__len__") else np.asarray(pr, float).reshape(len(self.species), -1)
        self.model_stress = bool(meta.get("stress", False))
        self.charge_spin_state = tuple(meta["charge_spin"]) if meta.get("charge_spin") else None
        self.z2mu = np.full(119, -1, np.int64)
        self.z2mu[self.species] = np.arange(len(self.species))
        self._nl = None
        self.n_rebuilds = 0
        self.build_ms = 0.0
        self.rcm = np.full((len(self.species),) * 2, self.rcut) if self.pair_rcut is None else self.pair_rcut

    def _native(self):
        f = getattr(self.engine, "native_list", None)
        return bool(f and f())

    def _build_native(self, atoms, mu, cell, pbc, pos, cutoff, t0):
        d_min, key = self.engine.build_list(pos, mu, cell, pbc, self.pair_rcut, cutoff + self.skin, self.skin)
        if not d_min >= 0:
            return False            # a distance cannot be negative or NaN: the wasm list is unusable
        if d_min < MIN_DISTANCE:
            raise ValueError(f"two atoms {d_min:.3g} A apart (below {MIN_DISTANCE} A): "
                             "coincident or overlapping atoms")
        vol = abs(float(np.linalg.det(cell)))
        self.n_rebuilds += 1
        self._nl = dict(native=True, key=key, numbers=atoms.numbers.copy(), cell=cell, pbc=pbc, ref=pos.copy(), vol=vol,
                        cur=cell.copy(), reach=cutoff + self.skin, mu=mu.astype(np.int32),
                        stress=self.model_stress and vol > 0 and bool(pbc.any()))
        self.build_ms = 1e3 * (time.perf_counter() - t0)
        return True

    def _build(self, atoms, mu):
        t0 = time.perf_counter()
        cell = atoms.cell.array.copy()
        pbc = atoms.pbc & cell.any(1)
        pos = atoms.positions
        rc = self.pair_rcut
        cutoff = self.rcut if rc is None else float(rc[np.ix_(np.unique(mu), np.unique(mu))].max())
        if self._native() and self._build_native(atoms, mu, cell, pbc, pos, cutoff, t0):
            return
        i, j, S, d = primitive_neighbor_list("ijSd", pbc, cell, pos, cutoff + self.skin, self_interaction=False)
        if rc is not None:
            keep = d < rc[mu[i], mu[j]] + self.skin
            i, j, S, d = i[keep], j[keep], S[keep], d[keep]
        if len(d) and d.min() < MIN_DISTANCE:
            raise ValueError(f"two atoms {float(d.min()):.3g} A apart (below {MIN_DISTANCE} A): "
                             "coincident or overlapping atoms")
        order = np.argsort(i, kind="stable")
        i, j, S = i[order], j[order], S[order]
        rev, ok = reverse_pairs(i, j, S)
        if not ok.all():
            keep = np.flatnonzero(ok)
            new = np.full(len(i), -1, np.int64)
            new[keep] = np.arange(len(keep))
            i, j, S, rev = i[keep], j[keep], S[keep], new[rev[keep]]
        n = len(atoms)
        off = np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(i, minlength=n), out=off[1:])
        vol = abs(float(np.linalg.det(cell)))
        self.n_rebuilds += 1
        self._nl = dict(native=False, numbers=atoms.numbers.copy(), cell=cell, pbc=pbc, ref=pos.copy(), vol=vol, S=S, cur=cell.copy(),
                        reach=cutoff + self.skin,
                        mu=mu.astype(np.int32), off=off, cj=j.astype(np.int32), rev=rev.astype(np.int32),
                        csh=np.ascontiguousarray(S @ cell, np.float64),
                        stress=self.model_stress and vol > 0 and bool(pbc.any()))
        self.build_ms = 1e3 * (time.perf_counter() - t0)

    def _valid(self, atoms):
        """True when the list still holds every pair within the cutoff.  A changed cell (NPT, EOS) keeps
        the pairs and only recomputes shifts and volume while 2 * (largest displacement from the
        deformed reference) + strain * reach stays below the skin."""
        st = self._nl
        cell = atoms.cell.array
        if (st is None or st["native"] != self._native() or len(st["numbers"]) != len(atoms)
                or not np.array_equal(st["numbers"], atoms.numbers)
                or not np.array_equal(st["pbc"], atoms.pbc & cell.any(1))
                # another calculator (NEB images, say) has built its list since: this one must not be updated
                or st["native"] and not self.engine.has_list(st["key"])):
            return False
        ref, strain, old = st["ref"], 0.0, st["cell"]
        if not np.array_equal(old, cell):
            if abs(np.linalg.det(old)) < 1e-12 or abs(np.linalg.det(cell)) < 1e-12:
                return False
            ref = ref @ np.linalg.inv(old) @ cell
            strain = float(np.linalg.norm(np.linalg.inv(old) @ cell - np.eye(3), 2))
        d = atoms.positions - ref
        move = float(np.sqrt(np.einsum("ij,ij->i", d, d).max(initial=0.0)))
        if 2 * move + strain * st["reach"] >= self.skin:
            return False
        if not np.array_equal(st["cur"], cell):
            vol = abs(float(np.linalg.det(cell)))
            st.update(cur=cell.copy(), vol=vol, stress=self.model_stress and vol > 0 and bool(st["pbc"].any()))
            if st["native"]:
                st["key"] = self.engine.set_cell(cell)
            else:
                st["csh"] = np.ascontiguousarray(st["S"] @ cell, np.float64)
        return True

    def _nl_info(self, atoms):
        cell = atoms.cell.array
        return dict(cell=np.ascontiguousarray(cell, np.float64).ravel(), pbc=atoms.pbc & cell.any(1),
                    rc=np.ascontiguousarray(self.rcm, np.float64).ravel(), nsp=len(self.species), skin=self.skin)

    def check_state(self, atoms, tol=1e-15):
        """What changed since the last calculation; exact comparisons, ASE's tolerant ones cost ms at thousands of atoms."""
        old = self.atoms
        extra = ("initial_magmoms", "initial_charges")
        if old is None or any(k in a.arrays for a in (atoms, old) for k in extra):
            return super().check_state(atoms, tol)
        return [name for name, same in (("pbc", np.array_equal(atoms.pbc, old.pbc)),
                                        ("positions", np.array_equal(atoms.positions, old.positions)),
                                        ("numbers", np.array_equal(atoms.numbers, old.numbers)),
                                        ("cell", np.array_equal(atoms.cell.array, old.cell.array))) if not same]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        cs = self.charge_spin_state
        if cs is not None:
            got = (int(atoms.info.get("charge", cs[0])), int(atoms.info.get("spin", cs[1])))
            if got != cs:
                raise ValueError(f"atoms.info has charge {got[0]}, spin {got[1]}, but this model copy is for "
                                 f"charge {cs[0]}, spin {cs[1]}")
        if "stress" in properties and not self.model_stress:
            raise PropertyNotImplementedError("this model has no stress")
        pos = atoms.positions
        if not np.isfinite(pos).all():
            raise FloatingPointError("non-finite atomic positions")
        mu = self.z2mu[atoms.numbers]
        if (mu < 0).any():
            missing = sorted(set(atoms.get_chemical_symbols()[k] for k in np.flatnonzero(mu < 0)))
            raise MissingElements(missing)
        gl = getattr(self.engine, "gpu_list", None)
        info = self._nl_info(atoms) if gl is not None else None
        res = None
        if gl is not None and gl(len(atoms)):
            res = self.engine.compute_nl(pos, mu, info)
            if res is not None:
                vol = abs(float(np.linalg.det(atoms.cell.array)))
                st = dict(vol=vol, stress=self.model_stress and vol > 0 and bool(info["pbc"].any()))
        if res is None:
            if not self._valid(atoms):
                self._build(atoms, mu)
            st = self._nl
            if st["native"]:
                res = self.engine.compute_cached(np.ascontiguousarray(pos, np.float64), st["mu"], st["key"])
            else:
                if gl is not None:
                    info["buildMs"] = self.build_ms
                    self.engine.hint(info)
                res = self.engine.compute(
                    np.ascontiguousarray(pos, np.float64), st["mu"], st["off"], st["cj"], st["csh"], st["rev"])
        e, e_atom, forces, vir, _ = res
        if not np.isfinite(e):
            raise FloatingPointError(f"non-finite energy {e}")
        self.results = dict(energy=e, free_energy=e, forces=forces, energies=e_atom)
        if st["stress"]:
            sig = 0.5 * (vir + vir.T) / st["vol"]
            self.results["stress"] = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[1, 2], sig[0, 2], sig[0, 1]])
