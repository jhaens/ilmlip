"""Structures in and out: presets, uploads, exports (all through ase.io / ase.build)."""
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
COMPOUND_A = {"NaCl": 5.64, "MgO": 4.21, "GaAs": 5.653, "GaN": 4.5, "LiF": 4.03, "KCl": 6.29, "ZnS": 5.41, "SiC": 4.36}
EDITS = ("vacancy", "rattle", "repeat", "substitute", "vacuum")


def _volume_per_atom(symbol):
    return ase.build.bulk(symbol).get_volume() / len(ase.build.bulk(symbol))


def _lattice_guess(symbols, structure):
    """Lattice constant from the elements' reference volume per atom."""
    v = sum(_volume_per_atom(s) for s in symbols) / len(symbols)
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
    if len(atoms) > MAX_ATOMS:
        raise ValueError(f"{what}{len(atoms)} atoms is more than the Playground handles ({MAX_ATOMS}); reduce the size")
    return atoms


def _count(atoms, repeat):
    rep = [int(k) for k in np.atleast_1d(repeat)]
    if min(rep) < 1:
        raise ValueError("a repeat must be 1 or more")
    n = len(atoms)
    for k in rep:
        n *= k
        if n > MAX_ATOMS:
            raise ValueError(f"{n} atoms is more than the Playground handles ({MAX_ATOMS}); reduce the size")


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


def smiles_to_atoms(text):
    """3D structure of a SMILES string or name (PubChem, then NCI CACTUS); the text leaves the browser."""
    import urllib.parse
    q = urllib.parse.quote(text, safe="")
    urls = [f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{q}/SDF?record_type=3d",
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/SDF?record_type=3d",
            f"https://cactus.nci.nih.gov/chemical/structure/{q}/file?format=sdf&get3d=true"]
    for url in urls:
        try:
            body = _fetch(url)
            if "V2000" in body[:400]:
                return parse_sdf(body)
        except Exception:
            continue
    raise ValueError(f"{text!r} is neither an ase.build.molecule name nor a molecule the PubChem and CACTUS "
                     "services return in 3D (they need a network connection)")


def _lookup(text, args):
    if not args.get("lookup"):
        raise ValueError(f"lookup needed: {text!r} is not in ase.build.molecule; "
                         "press Look up to fetch it from PubChem / NCI")
    return smiles_to_atoms(text)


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
        return edit(current, o), None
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
        miller = [int(k) for k in args.pop("miller", (1, 1, 1))]
        layers = int(args.pop("layers", 4))
        if len(miller) != 3 or max(abs(k) for k in miller) > MAX_MILLER:
            raise ValueError(f"give three Miller indices, each between -{MAX_MILLER} and {MAX_MILLER}")
        if not 1 <= layers <= MAX_LAYERS:
            raise ValueError(f"layers must be between 1 and {MAX_LAYERS}")
        size = [int(k) for k in args.pop("size", (1, 1, 1))][:3]
        size += [1] * (3 - len(size))
        if not any(miller):
            raise ValueError("the Miller indices must not all be zero")
        if size[2] != 1:
            raise ValueError("the surface repeat along z must be 1, use more layers")
        try:
            atoms = ase.build.surface(lattice, miller, layers, vacuum=float(args.pop("vacuum", 8)), periodic=False)
        except Exception as exc:
            raise ValueError(f"cannot cut the {tuple(miller)} surface: {exc}") from None
        _cap(atoms)
        _count(atoms, size)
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
        return atoms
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


def info(atoms, species=None):
    sym = sorted(set(atoms.get_chemical_symbols()), key=lambda s: ase.data.atomic_numbers[s])
    out = dict(n=len(atoms), formula=atoms.get_chemical_formula(), cell=atoms.cell.array.ravel().tolist(),
               pbc=[bool(b) for b in atoms.pbc], elements=sym, volume=float(atoms.get_volume()) if atoms.cell.rank == 3 else None)
    if species is not None:
        bad = [s for s in sym if ase.data.atomic_numbers[s] not in species]
        out.update(supported=not bad, unsupported=bad)
    return out
