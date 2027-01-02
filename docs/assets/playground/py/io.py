"""Structures in and out: presets, uploads, exports (all through ase.io / ase.build)."""
import itertools
import math
from pathlib import Path

import numpy as np
from ase import Atoms
import ase.build
import ase.data
import ase.io

EXPORT = {"extxyz": ("extxyz", "extxyz"), "xyz": ("xyz", "xyz"), "traj": ("traj", "traj"), "poscar": ("vasp", "POSCAR")}
EXT = {".xyz": "extxyz", ".extxyz": "extxyz", ".cif": "cif", ".traj": "traj", ".json": "json",
       ".pdb": "proteindatabank", ".vasp": "vasp", ".poscar": "vasp", ".contcar": "vasp", ".gen": "gen",
       ".res": "res", ".cube": "cube"}
MAX_ATOMS = 50000
MAX_FRAMES = 2000
MAX_ATOM_FRAMES = 2_000_000
MAX_BYTES = 20_000_000
MAX_LAYERS = 40
MAX_MILLER = 6
ADSORBATE_HEIGHT = 2.2        # A
GAP = 5.0                     # A of empty space along a cell vector count as vacuum
COMPOUND_A = {"NaCl": 5.64, "MgO": 4.21, "GaAs": 5.653, "GaN": 4.5, "LiF": 4.03, "KCl": 6.29, "ZnS": 5.41, "SiC": 4.36}
EDITS = ("vacancy", "rattle", "repeat", "substitute", "vacuum", "slab")


def _lattice_guess(symbols, structure):
    """Lattice constant from the elements' reference volume per atom."""
    cells = [ase.build.bulk(s) for s in symbols]
    v = sum(c.get_volume() / len(c) for c in cells) / len(cells)
    per_cell = {"fcc": 4, "bcc": 2, "sc": 1, "diamond": 8, "hcp": 2, "rocksalt": 8, "zincblende": 8}[structure]
    if structure == "hcp":
        return (v * per_cell / (np.sqrt(3) / 2 * 1.633)) ** (1 / 3)
    return (v * per_cell) ** (1 / 3)


def make_bulk(name, crystalstructure=None, a=None, cubic=False):
    """ase.build.bulk with a lattice constant guessed when ASE has none; returns (atoms, note)."""
    cs = crystalstructure or None
    symbols = Atoms(name).get_chemical_symbols()
    note = None
    kw = {}
    if cs == "hcp":
        kw["orthorhombic"], cubic = cubic, False
    if a is None and cs is not None:
        known = ase.data.reference_states[ase.data.atomic_numbers[symbols[0]]]
        if name in COMPOUND_A and cs in ("rocksalt", "zincblende"):
            a = COMPOUND_A[name]
        elif len(symbols) == 1 and known and known.get("symmetry") != cs:
            a = _lattice_guess(symbols, cs)
            note = f"lattice constant {a:.3f} A estimated from the reference volume per atom"
        elif len(symbols) == 2 and cs in ("rocksalt", "zincblende"):
            a = _lattice_guess(symbols, cs)
            note = f"lattice constant {a:.3f} A estimated from the reference volumes"
    try:
        atoms = ase.build.bulk(name, cs, a=a, cubic=cubic, **kw)
    except (ValueError, KeyError, RuntimeError) as exc:
        raise ValueError(f"cannot build {name} as {cs}: {exc}") from None
    return atoms, note


def _cap(atoms, what=""):
    """atoms, or a number of atoms to be built, if there are not too many."""
    n = len(atoms) if hasattr(atoms, "__len__") else atoms
    if n > MAX_ATOMS:
        raise ValueError(f"{what}{n} atoms is more than the Playground handles ({MAX_ATOMS}); reduce the size")
    return atoms


def _count(atoms, repeat):
    rep = [int(k) for k in np.atleast_1d(repeat)]
    if min(rep) < 1:
        raise ValueError("a repeat must be 1 or more")
    _cap(len(atoms) * math.prod(rep))


def _fetch(url, timeout=10):
    from js import XMLHttpRequest
    x = XMLHttpRequest.new()
    x.open("GET", url, False)
    x.timeout = int(timeout * 1000)
    x.send()
    if x.status != 200:
        raise ValueError(f"HTTP {x.status}")
    return x.responseText


def parse_sdf(text):
    """Atoms (with the total charge in info) from the first record of a V2000 molfile."""
    lines = text.splitlines()
    n = int(lines[3][:3])
    atoms = Atoms([lines[4 + k][31:34].strip() for k in range(n)],
                  positions=[[float(lines[4 + k][c:c + 10]) for c in (0, 10, 20)] for k in range(n)])
    charge = 0
    for line in lines[4 + n:]:
        if line.startswith("M  CHG"):
            parts = line.split()
            charge += sum(int(v) for v in parts[4::2])
        elif line.startswith("M  END"):
            break
    atoms.info["charge"] = charge
    return atoms


def smiles_to_atoms(text, strict=False):
    """3D structure of a SMILES string or name (PubChem, then NCI CACTUS); the text leaves the browser.
    strict: read the text as SMILES only, never as a name."""
    import urllib.parse
    q = urllib.parse.quote(text, safe="")
    urls = [f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{q}/SDF?record_type=3d",
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/SDF?record_type=3d",
            f"https://cactus.nci.nih.gov/chemical/structure/{q}/file?format=sdf&get3d=true"]
    if strict:
        urls = [urls[0], urls[2] + "&resolver=smiles"]
    for url in urls:
        try:
            body = _fetch(url)
            if "V2000" in body[:400]:
                return parse_sdf(body)
        except Exception:
            continue
    if strict:
        raise ValueError(f"PubChem and CACTUS returned no 3D structure for the SMILES {text!r} (check it and the network connection)")
    raise ValueError(f"{text!r} is neither an ase.build.molecule name nor a molecule the PubChem and CACTUS "
                     "services return in 3D (they need a network connection)")


def _lookup(text, args, strict=False):
    if not args.get("lookup"):
        raise ValueError(f"lookup needed: {text!r} is not in ase.build.molecule; "
                         "press Look up to fetch it from PubChem / NCI")
    return smiles_to_atoms(text, strict)


def _adsorb(slab, args):
    """The slab with one molecule (args["adsorbate"], a SMILES) just above its top, centred in-plane."""
    smiles = str(args.get("adsorbate") or "").strip()
    if not smiles:
        return slab
    mol = _lookup(smiles, args, strict=True)
    top, height = slab.positions[:, 2].max(), slab.cell[2, 2]
    mol.positions += (slab.cell[0] + slab.cell[1]) / 2 - (mol.positions.max(0) + mol.positions.min(0)) / 2
    mol.positions[:, 2] += top + ADSORBATE_HEIGHT - mol.positions[:, 2].min()      # lowest atom above the highest slab atom
    # the cell is periodic: the molecule also keeps its distance from the image of the bottom layer
    if mol.positions[:, 2].max() > min(height, height + slab.positions[:, 2].min() - ADSORBATE_HEIGHT):
        raise ValueError(f"the molecule does not fit into the {height - top:.1f} A of vacuum above the slab; use more vacuum")
    inplane = slab.cell.scaled_positions(mol.positions)[:, :2]
    if inplane.min() < 0 or inplane.max() > 1:
        raise ValueError("the molecule does not fit into the cell in-plane; use a larger in-plane repeat")
    # "molecule" marks its atoms through relaxation, edits and extxyz (the adsorption energy task needs it)
    mol.set_array("molecule", np.ones(len(mol), bool))
    out = _cap(slab + mol)
    out.pbc = True
    return out


def _cut(miller, layers):
    """Checked Miller indices and number of layers of a slab."""
    miller, layers = [int(k) for k in miller], int(layers)
    if len(miller) != 3 or max(abs(k) for k in miller) > MAX_MILLER:
        raise ValueError(f"give three Miller indices, each between -{MAX_MILLER} and {MAX_MILLER}")
    if not any(miller):
        raise ValueError("the Miller indices must not all be zero")
    if not 1 <= layers <= MAX_LAYERS:
        raise ValueError(f"layers must be between 1 and {MAX_LAYERS}")
    return miller, layers


def build(spec, current=None):
    """spec = {kind, args, ops}; kind is bulk, molecule, surface, atoms or smiles; ops are edits
    applied afterwards (rattle, repeat, ...). Returns (atoms, note)."""
    kind, args = spec["kind"], dict(spec.get("args") or {})
    note = None
    if kind in EDITS:
        if current is None:
            raise ValueError("load a structure first")
        o = {"op": kind, **args}
        if kind == "repeat":
            o["n"] = args.get("repeat", args.get("n"))
        atoms = edit(current, o)
        if kind != "slab":
            return atoms, None
        if is_slab(current):
            return atoms, "Molecule placed on the loaded slab; Miller indices, layers and in-plane repeat apply to crystals only."
        which = "loaded" if conventional(current) is current else "conventional"
        return atoms, f"Miller indices refer to the {which} cell."
    adsorbate = kind == "surface" and {k: args.pop(k, None) for k in ("adsorbate", "lookup")}
    repeat = args.pop("repeat", None)
    if kind == "bulk":
        name = args.pop("name")
        a = args.pop("a", None)
        atoms, note = make_bulk(name, args.pop("crystalstructure", None), None if a in ("", None) else float(a),
                                bool(args.pop("cubic", False)))
    elif kind == "molecule":
        name = str(args.pop("name")).strip()
        vacuum, pbc = args.pop("vacuum", None), args.pop("pbc", False)
        try:
            atoms = ase.build.molecule(name)
        except (KeyError, ValueError):
            atoms = _lookup(name, args)
        if vacuum is not None:
            atoms.center(vacuum=float(vacuum))
        atoms.pbc = pbc
    elif kind == "smiles":
        atoms = _lookup(str(args["smiles"]).strip(), args)
        atoms.center(vacuum=float(args.get("vacuum", 6)))
    elif kind == "surface":
        name = args.pop("name")
        a = args.pop("a", None)
        lattice, note = make_bulk(name, args.pop("crystalstructure", None), None if a in ("", None) else float(a))
        miller, layers = _cut(args.pop("miller", (1, 1, 1)), args.pop("layers", 4))
        size = [int(k) for k in args.pop("size", (1, 1, 1))][:3]
        size += [1] * (3 - len(size))
        if size[2] != 1:
            raise ValueError("the surface repeat along z must be 1, use more layers")
        try:
            atoms = _surface(lattice, miller, layers, args.pop("vacuum", 8))
        except Exception as exc:
            raise ValueError(f"cannot cut the {tuple(miller)} surface: {exc}") from None
        repeat = repeat or size
    elif kind == "atoms":
        atoms = Atoms(args["symbols"], positions=args["positions"], cell=args.get("cell"), pbc=args.get("pbc", False))
    else:
        raise ValueError(f"unknown structure kind {kind!r}")
    _cap(atoms)
    if repeat is not None:
        atoms = edit(atoms, {"op": "repeat", "n": repeat})
    for o in spec.get("ops") or []:
        atoms = edit(atoms, o)
    if adsorbate:
        atoms = _adsorb(atoms, adsorbate)
    return atoms, note


def edit(atoms, o):
    return _cap(_edit(atoms, o))


def _edit(atoms, o):
    op = o["op"]
    if op == "repeat":
        n = o["n"]
        n = [int(n)] * 3 if np.isscalar(n) else [int(k) for k in n]
        _count(atoms, n)
        return atoms * n
    if op == "rattle":
        atoms = atoms.copy()
        atoms.rattle(float(o.get("stdev", 0.05)), rng=np.random.default_rng(o.get("seed")))
        return atoms
    if op == "vacancy":
        atoms = atoms.copy()
        del atoms[[int(k) for k in np.atleast_1d(o["index"])]]
        if not len(atoms):
            raise ValueError("at least one atom must stay")
        return atoms
    if op == "substitute" and "element" in o:
        atoms = atoms.copy()
        old, new = o["element"], o.get("symbol")
        if new and (new not in ase.data.atomic_numbers or new == "X"):
            raise ValueError(f"{new!r} is not an element symbol")
        mol = atoms.arrays.get("molecule", np.zeros(len(atoms), bool))      # the adsorbed molecule is not a site
        sites = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == old and not mol[i]]
        if not sites:
            raise ValueError(f"the structure has no {old}")
        n = round(float(o["percent"]) / 100 * len(sites))
        if not 1 <= n <= len(sites):
            raise ValueError(f"{o['percent']}% of {len(sites)} {old} sites is {n} atoms; repeat the cell or change the fraction")
        picked = np.random.default_rng(int(o.get("seed", 0))).choice(sites, n, replace=False)
        if not new:
            return _edit(atoms, {"op": "vacancy", "index": picked})
        atoms.symbols[picked] = new
        return atoms
    if op == "slab":
        return _slab(atoms, o)
    if op == "substitute":
        atoms = atoms.copy()
        for k in np.atleast_1d(o["index"]):
            atoms.symbols[int(k)] = o["symbol"]
        return atoms
    if op == "vacuum":
        atoms = atoms.copy()
        atoms.center(vacuum=float(o["vacuum"]), axis=o.get("axis", (2,)))
        return atoms
    raise ValueError(f"unknown edit {op!r}")


def _repeated(atoms):
    """True if a translation smaller than the cell maps the atoms onto themselves."""
    s, z = atoms.get_scaled_positions(), atoms.numbers.tolist()

    def keys(shift):
        return ((k, *p) for k, p in zip(z, (np.rint((s + shift) * 1000).astype(int) % 1000).tolist()))

    have = set(keys(0))
    return any(all(key in have for key in keys(s[i] - s[0])) for i in range(1, len(z)) if z[i] == z[0])


def conventional(atoms):
    """The conventional cell of a centred cubic, tetragonal or orthorhombic lattice and the hexagonal cell of a
    rhombohedral one, else the atoms unchanged."""
    name = atoms.cell.get_bravais_lattice().name
    if name not in ("FCC", "BCC", "BCT", "ORCF", "ORCI", "ORCC", "RHL"):
        return atoms
    # a repeated cell has the lattice of the repetition, not of the crystal; uniform FCC and BCC repeats keep theirs
    if name not in ("FCC", "BCC") and _repeated(atoms):
        return atoms
    n = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    n = n[n.any(axis=1)]
    v = n @ atoms.cell.array
    length = np.linalg.norm(v, axis=1)
    right = np.abs(v @ v.T) < 1e-4 * np.outer(length, length)
    if name == "RHL":
        return _hexagonal(atoms, n, v, length, right)
    best = None
    for i, j in zip(*np.nonzero(np.triu(right))):
        for k in np.nonzero(right[i] & right[j])[0]:
            det = abs(round(np.linalg.det(n[[i, j, k]])))
            key = (det, length[[i, j, k]].sum())
            if name in ("FCC", "BCC") and not np.allclose(length[[j, k]], length[i], rtol=1e-4):
                continue
            if det and (best is None or key < best[0]):
                best = key, [i, j, k]
    if best is None:
        return atoms
    # the odd length goes last (the c axis of a tetragonal cell)
    axes = sorted(best[1], key=lambda i: length[i])
    if np.isclose(length[axes[1]], length[axes[2]]):
        axes = axes[1:] + axes[:1]
    P = n[axes]
    if np.linalg.det(P) < 0:
        P[0] = -P[0]
    _cap(len(atoms) * best[0][0])
    return ase.build.make_supercell(atoms, P)


def _hexagonal(atoms, n, v, length, right):
    """The three times larger hexagonal cell (a = b, gamma = 120) of a rhombohedral one."""
    norm = np.outer(length, length)
    pair = (np.abs(v @ v.T / norm + 0.5) < 1e-4) & (np.abs(length[:, None] - length) < 1e-4 * length)
    best = None
    for i, j in zip(*np.nonzero(np.triu(pair))):
        for k in np.nonzero(right[i] & right[j])[0]:
            det = np.linalg.det(n[[i, j, k]])
            key = (round(abs(det)), length[[i, j, k]].sum())
            if det > 0.5 and (best is None or key < best[0]):
                best = key, n[[i, j, k]]
    if best is None:
        return atoms
    _cap(len(atoms) * best[0][0])
    return ase.build.make_supercell(atoms, best[1])


def _surface(lattice, miller, layers, vacuum):
    """ase.build.surface with `vacuum` A on each side, periodic in all three directions."""
    if float(vacuum) < 1:
        raise ValueError("a periodic slab needs vacuum: at least 1 A on each side")
    slab = ase.build.surface(lattice, miller, layers, vacuum=float(vacuum), periodic=False)
    slab.pbc = True
    return slab


def vacuum_axes(atoms):
    """Per cell vector: True if the atoms leave a gap of GAP or more along it."""
    if atoms.cell.rank < 3 or not len(atoms):
        return [False] * 3
    s, height = atoms.get_scaled_positions() % 1, 1 / np.linalg.norm(atoms.cell.reciprocal(), axis=1)
    gaps = [np.diff(x, append=x[0] + 1).max() for x in np.sort(s, axis=0).T]
    return [bool(g * h >= GAP) for g, h in zip(gaps, height)]


def is_slab(atoms):
    """c along z, in one piece, with vacuum above and below (a molecule on it does not count)."""
    mol = atoms.arrays.get("molecule")
    z = atoms.positions[~mol if mol is not None else slice(None), 2]
    c = atoms.cell.array
    return bool(len(z) and c[2, 2] - np.ptp(z) >= GAP and np.allclose(c[:2, 2], 0) and np.allclose(c[2, :2], 0))


def _slab(atoms, o):
    if is_slab(atoms):
        if not str(o.get("adsorbate") or "").strip():
            raise ValueError("this is already a slab: enter a molecule (SMILES) to place on it, or load a crystal to cut")
        mol = atoms.arrays.get("molecule")      # a new molecule replaces the one on the slab
        slab = atoms[~mol] if mol is not None else atoms.copy()
        slab.arrays.pop("molecule", None)
        return _adsorb(slab, o)
    if atoms.cell.rank < 3 or not atoms.pbc.all():
        raise ValueError("a slab is cut from a crystal that is periodic in all three directions")
    miller, layers = _cut(o["miller"], o["layers"])
    cell = conventional(atoms)
    _count(cell, [1, 1, layers])
    slab = _surface(cell, miller, layers, o["vacuum"])
    slab = edit(slab, {"op": "repeat", "n": [*o.get("size", (1, 1))[:2], 1]})
    return _adsorb(slab, o)


def read(name, data):
    """Read an uploaded file (bytes or str); returns its frames."""
    raw = data.encode() if isinstance(data, str) else bytes(data)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{name}: {len(raw) / 1e6:.0f} MB is more than the Playground reads ({MAX_BYTES // 10**6} MB)")
    path = Path("/tmp/upload") / Path(name).name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(raw)
    low = path.name.lower()
    fmt = EXT.get(path.suffix.lower())
    if fmt is None and low.startswith(("poscar", "contcar")):
        fmt = "vasp"
    frames = []
    try:
        for a in ase.io.iread(path, index=":", format=fmt):
            if len(frames) == MAX_FRAMES:
                raise ValueError(f"{name}: more than {MAX_FRAMES} frames; cut the trajectory first")
            frames.append(_cap(a, f"{name}: frame {len(frames)} has "))
            if len(frames) * len(a) > MAX_ATOM_FRAMES:
                raise ValueError(f"{name}: {len(frames)} frames of {len(a)} atoms is more than the Playground "
                                 f"keeps ({MAX_ATOM_FRAMES:,} atom-frames); cut the trajectory first")
    finally:
        path.unlink(missing_ok=True)
    if not frames:
        raise ValueError(f"{name}: no structure found")
    return frames


def write(fmt, frames):
    """Bytes of the frames (the last one for single-structure formats) in an export format."""
    if fmt not in EXPORT:
        raise ValueError(f"unknown export format {fmt!r}")
    aseformat, label = EXPORT[fmt]
    path = Path("/tmp") / f"export.{label}"
    try:
        ase.io.write(path, frames if aseformat in ("extxyz", "xyz", "traj") else frames[-1], format=aseformat)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def adsorbed(atoms):
    """A molecule built from SMILES and something it sits on are both still there."""
    mask = atoms.arrays.get("molecule")
    return mask is not None and bool(mask.any()) and not mask.all()


def info(atoms, species=None):
    sym = sorted(set(atoms.get_chemical_symbols()), key=lambda s: ase.data.atomic_numbers[s])
    out = dict(n=len(atoms), formula=atoms.get_chemical_formula(), cell=atoms.cell.array.ravel().tolist(),
               pbc=[bool(b) for b in atoms.pbc], elements=sym, adsorbed=adsorbed(atoms), vacuum=any(vacuum_axes(atoms)), volume=float(atoms.get_volume()) if atoms.cell.rank == 3 else None)
    if species is not None:
        bad = [s for s in sym if ase.data.atomic_numbers[s] not in species]
        out.update(supported=not bad, unsupported=bad)
    return out
