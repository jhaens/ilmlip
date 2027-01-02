"""Templates: readable ASE code per task. template(task, params) returns the source; it runs with
atoms, calc, images, make_calc, emit, report_vibrations, report_eos, report_phonons, report_elastic,
report_saddle, report_adsorption, recorder, prfo, fd_hessian, hessian_progress and Phonons."""

import ast
import json
import math
import re
from pathlib import Path

DOCS = "https://docs.ase-lib.org/ase/"


def _num(p, key, default, lo, hi):
    """Source text of a numeric parameter, checked to be finite and within [lo, hi]."""
    try:
        v = float(p.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo:g} and {hi:g}")
    return str(int(v)) if v == int(v) else repr(v)


def _int(p, key, default, lo, hi):
    v = float(_num(p, key, default, lo, hi))
    if v != int(v):
        raise ValueError(f"{key} must be a whole number")
    return int(v)


def _choice(p, key, default, options):
    v = p.get(key, default)
    if v not in options:
        raise ValueError(f"{key} must be one of {', '.join(options)}")
    return v


def _optimizer(p, default):
    opt = _choice(p, "optimizer", default, ("BFGS", "LBFGS", "FIRE"))
    return opt, "ase.optimize.fire" if opt == "FIRE" else "ase.optimize"


def single(_p):
    return f'''# {DOCS}atoms.html#ase.Atoms.get_potential_energy
from ase import units

atoms.calc = calc
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
print(f"energy {{energy:.6f}} eV ({{energy / len(atoms):.6f}} eV/atom)")
print(f"max |force| {{abs(forces).max():.4f}} eV/A")
if atoms.pbc.any():
    try:
        print("stress (GPa):", atoms.get_stress() / units.GPa)
    except Exception as exc:
        print("no stress:", exc)
emit(atoms, step=0)
'''


def relax(p):
    opt, mod = _optimizer(p, "BFGS")
    fmax, steps = _num(p, "fmax", 0.05, 1e-6, 100), _int(p, "steps", 200, 1, 100000)
    cell = bool(p.get("cell", False))
    head = "import numpy as np\nfrom ase.filters import FrechetCellFilter\n" if cell else ""
    guard = ('assert atoms.cell.rank == 3 and atoms.cell.volume > 0, "cell relaxation needs a cell: add vacuum"\n'
             "if not atoms.pbc.any():\n    atoms.pbc = True        # the vacuum box is the cell\n") if cell else ""
    target = "FrechetCellFilter(atoms)" if cell else "atoms"
    # the cell filter's forces include the stress: that is what fmax is compared with
    shown = "fmax=float(np.sqrt((target.get_forces() ** 2).sum(1).max())), " if cell else ""
    setup = f"target = {target}\nopt = {opt}(target)" if cell else f"opt = {opt}(atoms)"
    return f'''# {DOCS}optimize.html
from {mod} import {opt}
{head}{guard}
atoms.calc = calc
{setup}
opt.attach(lambda: emit(atoms, step=opt.nsteps, {shown}total={steps}), interval=1)
for converged in opt.irun(fmax={fmax}, steps={steps}):
    pass
print("converged" if converged else "not converged", "after", opt.nsteps, "steps")
print(f"energy {{atoms.get_potential_energy():.6f}} eV")
'''


ENSEMBLES = {
    "bussi": ("NVT, Bussi stochastic velocity rescaling", "ase.md.bussi", "Bussi", "md.html#module-ase.md.bussi"),
    "nvt": ("NVT, Nose-Hoover chain", "ase.md.nose_hoover_chain", "NoseHooverChainNVT",
            "md.html#module-ase.md.nose_hoover_chain"),
    "npt": ("NPT, MTK barostat with Nose-Hoover chains, isotropic cell", "ase.md.nose_hoover_chain",
            "IsotropicMTKNPT", "md.html#module-ase.md.nose_hoover_chain"),
    "mtk": ("NPT, MTK barostat with Nose-Hoover chains, cell shape follows the stress", "ase.md.nose_hoover_chain",
            "MTKNPT", "md.html#module-ase.md.nose_hoover_chain"),
    "langevin": ("NVT, Langevin", "ase.md.langevin", "Langevin", "md.html#module-ase.md.langevin"),
    "nve": ("NVE, velocity Verlet", "ase.md.verlet", "VelocityVerlet", "md.html#module-ase.md.verlet"),
}


def md(p):
    ens = _choice(p, "ensemble", "bussi", tuple(ENSEMBLES))
    title, mod, cls, link = ENSEMBLES[ens]
    T, steps, dt, every = (_num(p, "temperature", 300, 0, 1e5), _int(p, "steps", 1000, 1, 1000000),
                           _num(p, "timestep", 1, 0.01, 50), _int(p, "every", 5, 1, 100000))
    tdamp = _num(p, "tdamp", 100 * float(dt), 0.01, 1e7)
    pdamp = _num(p, "pdamp", 1000 * float(dt), 0.01, 1e8)
    P = _num(p, "pressure", 1, -1e7, 1e7)
    if ens == "nve":
        make = f"dyn = {cls}(atoms, {dt} * units.fs)"
    elif ens == "langevin":
        make = f"dyn = {cls}(atoms, {dt} * units.fs, temperature_K={T}, friction={_num(p, 'friction', 0.01, 1e-8, 100)} / units.fs, fixcm=False, rng=rng)"
    elif ens == "bussi":
        make = f"dyn = {cls}(atoms, {dt} * units.fs, temperature_K={T}, taut={tdamp} * units.fs, rng=rng)"
    elif ens == "nvt":
        make = f"dyn = {cls}(atoms, {dt} * units.fs, temperature_K={T}, tdamp={tdamp} * units.fs)"
    else:
        make = (f"dyn = {cls}(atoms, {dt} * units.fs, temperature_K={T}, pressure_au={P} * units.bar,\n"
                f"          tdamp={tdamp} * units.fs, pdamp={pdamp} * units.fs)")
    npt = ens in ("npt", "mtk")
    guard = 'assert atoms.pbc.all(), "NPT needs a periodic cell in all three directions"\n' if npt else ""
    start = ""
    if p.get("thermalize", True):
        start = f"""thermalize_momenta(atoms, temperature_K={T}, rng=rng)
if len(atoms) > 1:
    Stationary(atoms)
if not atoms.pbc.any() and len(atoms) > 2:
    ZeroRotation(atoms)
"""
    return f'''# {title}: {DOCS}{link}
import numpy as np
from ase import units
from ase.md.velocitydistribution import Stationary, ZeroRotation, thermalize_momenta
from {mod} import {cls}

rng = np.random.default_rng()
atoms.calc = calc
{guard}{start}{make}
record, stride = recorder(atoms, {dt}, {steps})     # what the page's analysis reads
dyn.attach(record, interval=stride)
dyn.attach(lambda: emit(atoms, step=dyn.nsteps, time_ps=dyn.nsteps * dyn.dt / units.fs / 1000, total={steps}), interval={every})
for _ in dyn.irun({steps}):
    pass
print(f"{{dyn.nsteps}} steps, T = {{atoms.get_temperature():.1f}} K")
'''


def neb(p):
    opt, mod = _optimizer(p, "FIRE")
    n, fmax, steps = _int(p, "n_images", 5, 1, 48), _num(p, "fmax", 0.05, 1e-6, 100), _int(p, "steps", 200, 1, 100000)
    climb = "True" if p.get("climb", True) else "False"
    ends = f"""for end in (initial, final):        # the path runs between two minima
    for _ in {opt}(end, logfile=None).irun(fmax={fmax}, steps={steps}):
        pass
""" if p.get("relax_ends", True) else ""
    return f'''# {DOCS}neb.html
import numpy as np
from ase.mep import NEB
from {mod} import {opt}

assert len(images) >= 2, "NEB needs the initial and the final structure"
initial, final = images[0], images[-1]
# the interpolation keeps an N x N distance matrix per image
assert len(initial) ** 2 * {n + 2} <= 6e7, f"{{len(initial)}} atoms with {n} images need too much memory: use fewer images or atoms"
chain = [initial] + [initial.copy() for _ in range({n})] + [final]
for image in chain:
    image.calc = make_calc()
{ends}neb = NEB(chain, k={_num(p, "k", 0.1, 1e-6, 100)}, climb={climb}, method="improvedtangent")
neb.interpolate(method="idpp", mic=True)

def report():
    band = [im.get_potential_energy() for im in chain]
    emit(chain[int(np.argmax(band))], store=False, step=opt.nsteps, band=[e - band[0] for e in band],
         atoms_per_step={n} * len(initial), total={steps})

def finish():       # also after Stop: one frame per image of the band as it is
    band = [im.get_potential_energy() for im in chain]
    print(f"barrier {{max(band) - band[0]:.4f}} eV, reaction energy {{band[-1] - band[0]:.4f}} eV")
    for k, image in enumerate(chain):
        emit(image, step=k, final=True, band=[e - band[0] for e in band])

opt = {opt}(neb)
opt.attach(report, interval=1)
try:
    for _ in opt.irun(fmax={fmax}, steps={steps}):
        pass
finally:
    finish()
'''


def vibrations(p):
    delta = _num(p, "delta", 0.005, 1e-4, 1)
    relax = bool(p.get("relax", True))
    head = "from ase.optimize import BFGS\n" if relax else ""
    first = """# relax first: the frequencies are only meaningful at a minimum
opt = BFGS(atoms, logfile=None)
opt.attach(lambda: emit(atoms, step=opt.nsteps, total=200), interval=1)
for converged in opt.irun(fmax=0.01, steps=200):
    pass
print("relaxed" if converged else "not converged", "after", opt.nsteps, "steps")
""" if relax else ""
    return f'''# {DOCS}vibrations/vibrations.html
# Central differences of the forces: the Hessian from 6 N force evaluations.
import numpy as np
{head}
atoms.calc = calc
{first}delta = {delta}
n = len(atoms)
x0 = atoms.positions.copy()
hessian = np.zeros((3 * n, 3 * n))
step, every = 0, max(1, n // 10)   # show about 60 structures, not every one
for a in range(n):
    for c in range(3):
        f = []
        for sign in (1, -1):
            atoms.positions[a, c] = x0[a, c] + sign * delta
            f.append(atoms.get_forces().copy())
            step += 1
            if step % every == 0:
                emit(atoms, store=False, step=step, total=6 * n)
        atoms.positions[a, c] = x0[a, c]
        hessian[3 * a + c] = (f[1] - f[0]).ravel() / (2 * delta)
report_vibrations(atoms, hessian, sigma={_num(p, "sigma", 10, 0.1, 1000)})
'''


EOS = ("sj", "birchmurnaghan", "vinet", "murnaghan", "birch", "pouriertarantola", "antonschmidt", "taylor", "p3")


def eos(p):
    pts, strain = _int(p, "points", 7, 3, 101), _num({"strain": float(p.get("strain", 5)) / 100}, "strain", 0.05, 0.001, 0.5)
    kind = _choice(p, "eos", "birchmurnaghan", EOS)
    return f'''# {DOCS}eos.html
import numpy as np
from ase import units
from ase.eos import EquationOfState

atoms.calc = calc
cell0 = atoms.get_cell().copy()
assert atoms.cell.rank == 3, "the equation of state needs a cell"
try:
    pressure = -atoms.get_stress()[:3].mean() / units.GPa
except Exception:
    pressure = None
volumes, energies = [], []
for k, s in enumerate(np.linspace(1 - {strain}, 1 + {strain}, {pts})):
    atoms.set_cell(cell0 * s, scale_atoms=True)
    volumes.append(atoms.get_volume())
    energies.append(atoms.get_potential_energy())
    emit(atoms, step=k + 1, store=False, total={pts})
atoms.set_cell(cell0, scale_atoms=True)
eos = EquationOfState(volumes, energies, eos="{kind}")
report_eos(eos, atoms, pressure)
'''


def _cell_relax(p):
    """(imports, code) of the optional relaxation with the cell before phonons and elastic constants."""
    if not p.get("relax", True):
        return "", ""
    return "from ase.filters import FrechetCellFilter\nfrom ase.optimize import BFGS\n", """# relax the cell first: the result is only meaningful at a minimum
target = FrechetCellFilter(atoms)
opt = BFGS(target, logfile=None)
opt.attach(lambda: emit(atoms, step=opt.nsteps, total=200), interval=1)
for converged in opt.irun(fmax=0.001, steps=200):
    pass
print("relaxed" if converged else "not converged", "after", opt.nsteps, "steps")
"""


# in the scripts: which cell vectors cross a vacuum gap (the cells of slabs are periodic all the same)
VACUUM = """s, height = atoms.get_scaled_positions() % 1, 1 / np.linalg.norm(atoms.cell.reciprocal(), axis=1)
vacuum = np.array([np.diff(x, append=x[0] + 1).max() for x in np.sort(s, axis=0).T]) * height >= 5.0    # gaps of 5 A or more
"""


def phonons(p):
    n = _int(p, "supercell", 3, 1, 8)
    delta, mesh = _num(p, "delta", 0.01, 0.001, 0.1), _int(p, "mesh", 12, 4, 30)
    sigma, points = _num(p, "sigma", 0.1, 0.01, 5), _int(p, "points", 150, 20, 1000)
    head, first = _cell_relax(p)
    prim = bool(p.get("primitive", True))
    reduce = ('n_input = len(atoms)\natoms = primitive_cell(atoms)\n'
              'print(f"reduced {n_input} -> {len(atoms)} atoms (primitive cell)")\n') if prim else ""
    return f'''# {DOCS}phonons.html
# Force constants from central differences in a {n}x{n}x{n} supercell (6 force calls per atom of the cell),
# then the dynamical matrix along the standard Brillouin-zone path and on a q-mesh for the density of states.
import numpy as np
{head}
{VACUUM}atoms = atoms.copy()
atoms.pbc = atoms.pbc & ~vacuum     # no supercell and no q-points across vacuum
{reduce}atoms.calc = calc
assert atoms.pbc.any() and atoms.cell.rank > 0, "phonons need a periodic structure (a cell with periodic boundaries)"
{first}n = [{n} if periodic else 1 for periodic in atoms.pbc]
assert len(atoms) * n[0] * n[1] * n[2] <= 500, "supercell too large for the browser: use a primitive cell or a smaller supercell"
ph = Phonons(atoms, n, delta={delta}{", reduced_from=n_input" if prim else ""})
for k in ph.irun(calc):
    emit(ph.supercell, store=False, step=k, total=ph.total)
report_phonons(ph, atoms.cell.bandpath(npoints={points}, pbc=atoms.pbc), mesh=[{mesh} if periodic else 1 for periodic in atoms.pbc], sigma={sigma})
'''


def elastic(p):
    eps = _num({"strain": float(p.get("strain", 0.5)) / 100}, "strain", 0.005, 1e-4, 0.05)
    head, first = _cell_relax(p)
    return f'''# {DOCS}atoms.html#ase.Atoms.get_stress
# Stiffness matrix C (GPa, Voigt order xx yy zz yz xz xy): the stress response to +-{eps} strains, 12 stress calls.
# With more than one atom per cell the atoms relax at every strain.
import numpy as np
from ase import units
from ase.optimize import BFGS
{head}
atoms.calc = calc
assert atoms.pbc.all() and atoms.cell.rank == 3, "elastic constants need a periodic cell in all three directions"
{VACUUM}assert not vacuum.any(), "elastic constants are for bulk crystals: this cell has vacuum"
assert len(atoms) <= 64, "too many atoms for the browser: use a primitive cell"
try:
    atoms.get_stress()
except Exception as e:
    raise RuntimeError(f"elastic constants need a model with stress ({{type(e).__name__}}: {{e}})") from e
{first}stress0 = atoms.get_stress() / units.GPa
cell0, frac = atoms.cell.array.copy(), atoms.get_scaled_positions()
voigt = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
C = np.zeros((6, 6))
step = bad = 0
for j, (a, b) in enumerate(voigt):
    stress = []
    for sign in (1, -1):
        strain = np.zeros((3, 3))
        strain[a, b] = strain[b, a] = sign * {eps} * (1 if j < 3 else 0.5)
        atoms.set_cell(cell0 @ (np.eye(3) + strain).T, scale_atoms=False)
        atoms.set_scaled_positions(frac)
        if len(atoms) > 1:
            opt = BFGS(atoms, logfile=None)
            for converged in opt.irun(fmax=0.001, steps=100):
                pass
            bad += not converged
        stress.append(atoms.get_stress())
        step += 1
        emit(atoms, store=False, step=step, total=12)
    C[:, j] = (stress[0] - stress[1]) / (2 * {eps}) / units.GPa
report_elastic(C, stress0, bad)
'''


def _direction(text):
    """(indices, vectors) from the page's drag, "[[atom, dx, dy, dz], ...]"; empty: none."""
    if not str(text or "").strip():
        return [], []
    try:
        rows = [[int(i), float(x), float(y), float(z)] for i, x, y, z in json.loads(text)]
    except (TypeError, ValueError):
        raise ValueError("direction: write rows like [[12, 0.5, 0, 0]]") from None
    if not all(r[0] >= 0 and all(map(math.isfinite, r[1:])) for r in rows):
        raise ValueError("direction: write rows like [[12, 0.5, 0, 0]]")
    return [r[0] for r in rows], [r[1:] for r in rows]


def saddle(p):
    fmax, steps = _num(p, "fmax", 0.02, 1e-4, 10), _int(p, "steps", 100, 1, 5000)
    trust, every = _num(p, "trust", 0.2, 0.01, 1), _int(p, "recompute", 20, 1, 5000)
    ids, vectors = _direction(p.get("direction", ""))
    guess = "direction = None      # no guess: follow the softest mode"
    if ids:
        guess = f"""direction = np.zeros((len(atoms), 3))       # the guess of the reaction coordinate
direction[{ids}] = {vectors}"""
    check = "True" if p.get("check", True) else "False"
    return f'''# Partitioned rational function optimisation (Baker 1986): https://doi.org/10.1002/jcc.540070402
# Climbs along one Hessian eigenmode and goes downhill along all others, to a first-order saddle point.
import numpy as np

atoms.calc = calc
free = np.ones(len(atoms), bool)
for c in atoms.constraints:
    free[c.get_indices()] = False
# a Hessian costs 6 force calls per free atom and is a dense 3N x 3N matrix
assert free.sum() <= 200, "at most 200 free atoms: fix the others (move_mask) or use NEB"
e0 = atoms.get_potential_energy()
{guess}
for kind, i, value in prfo(atoms, fmax={fmax}, steps={steps}, direction=direction, trust={trust}, recompute={every}):
    if kind == "hessian":
        hessian_progress(i, value)
    elif kind == "step":
        emit(atoms, step=i, total={steps})
    else:
        nsteps, converged = i, value
print("converged" if converged else "not converged", "after", nsteps, "steps")
print(f"saddle energy {{atoms.get_potential_energy():.6f}} eV, {{atoms.get_potential_energy() - e0:+.4f}} eV from the start")

eigenvalues = hessian = None
if {check}:
    # finite-difference Hessian of the free atoms (eV/A^2): a first-order saddle has exactly one negative eigenvalue
    for done, n, hessian in fd_hessian(atoms, np.flatnonzero(free)):
        hessian_progress(done, n)
    eigenvalues = np.linalg.eigvalsh((hessian + hessian.T) / 2)
    print(f"{{(eigenvalues < -0.01).sum()}} negative Hessian eigenvalue(s), lowest {{eigenvalues[0]:.3f}} eV/A^2")
report_saddle(atoms.get_potential_energy() - e0, bool(converged), nsteps, eigenvalues,
              atoms, np.flatnonzero(free), hessian)
'''


def adsorption(p):
    opt, mod = _optimizer(p, "BFGS")
    fmax, steps = _num(p, "fmax", 0.05, 1e-6, 100), _int(p, "steps", 200, 1, 100000)
    return f'''# {DOCS}optimize.html
# E_ads = E(slab + molecule) - E(slab) - E(molecule), all three relaxed with the same settings.
# atoms.arrays["molecule"] marks the molecule's atoms.
from {mod} import {opt}

assert "molecule" in atoms.arrays, "build a slab with a molecule from SMILES first"
mol = atoms.arrays["molecule"].astype(bool)
assert mol.any() and not mol.all(), "the structure needs both a slab and a molecule"
slab, molecule = atoms[~mol], atoms[mol]
molecule.pbc, molecule.cell = False, None
molecule.center(vacuum=8.0)     # the isolated molecule in a box
if "spin" in atoms.info:        # a model with charge and spin inputs: one state serves all three
    assert (atoms.info["charge"], atoms.info["spin"]) == (0, 1) and not slab.numbers.sum() % 2 and not molecule.numbers.sum() % 2, \\
        "the adsorption energy needs charge 0, multiplicity 1 and an even electron count of both slab and molecule"

slab.calc, molecule.calc, atoms.calc = make_calc(), make_calc(), calc
energies, done = [], True
for name, system in (("slab", slab), ("molecule", molecule), ("slab + molecule", atoms)):
    opt = {opt}(system, logfile=None)
    if system is atoms:
        opt.attach(lambda: emit(atoms, step=opt.nsteps, total={steps}), interval=1)
    for converged in opt.irun(fmax={fmax}, steps={steps}):
        pass
    done = done and bool(converged)
    energies.append(system.get_potential_energy())
    print(f"{{name}}: {{energies[-1]:.6f}} eV, {{'converged' if converged else 'not converged'}} after {{opt.nsteps}} steps")
report_adsorption(energies[2], energies[0], energies[1], done)
'''


def script(_p):
    return '''# Free script: atoms, calc, images, make_calc and emit(atoms, **props) are defined.
# ASE documentation: https://docs.ase-lib.org/
atoms.calc = calc
print(atoms.get_potential_energy())
'''


TASKS = dict(single=single, relax=relax, md=md, neb=neb, vibrations=vibrations, phonons=phonons, elastic=elastic, saddle=saddle, adsorption=adsorption, eos=eos, script=script)


def template(task, params=None):
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    return TASKS[task](params or {})


def _module_source(name):
    """A sibling module's code without its docstring, so the export inlines the page's own helpers."""
    src = (Path(__file__).parent / name).read_text()
    first = ast.parse(src).body[0]
    return src if not isinstance(first, ast.Expr) else "\n".join(src.splitlines()[first.end_lineno:]).strip("\n") + "\n"


HELPER_MODULES = {"Phonons": "phonons.py", "primitive_cell": "phonons.py", "report_elastic": "elastic.py", "prfo": "prfo.py", "fd_hessian": "prfo.py"}

STUBS = {
    "emit": "def emit(*args, **kwargs):\n    pass\n",
    "report_vibrations": '''def report_vibrations(atoms, hessian, sigma=10.0):
    h = (hessian + hessian.T) / 2
    m = np.repeat(atoms.get_masses(), 3)
    w2 = np.linalg.eigvalsh(h / np.sqrt(np.outer(m, m)))
    to_cm = np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi * units._c * 100)
    print("frequencies (cm^-1, negative = imaginary):")
    print(np.round(np.sign(w2) * np.sqrt(np.abs(w2)) * to_cm, 1))
''',
    "report_phonons": '''def report_phonons(ph, kpath, mesh=(12, 12, 12), sigma=0.1):
    r = ph.analyse(kpath, mesh, sigma)
    print(f"{r['n_atoms']} atoms, supercell {'x'.join(map(str, r['supercell']))}, "
          f"frequencies {r['f_min']:.3f} to {r['f_max']:.2f} THz")
    for note in r["notes"]:
        print(note)
    x, bands = np.array(r["x"]), np.array(r["bands"])
    print("frequencies (THz) at the high-symmetry points:")
    for s, label in zip(r["special"], r["labels"]):
        f = bands[:, np.argmin(abs(x - s))]
        print(f"  {label:>3}: " + " ".join(f"{v:7.3f}" for v in f))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(8, 4), gridspec_kw=dict(width_ratios=[3, 1]))
    a.plot(x, bands.T, color="C0", lw=1)
    a.set_xticks(r["special"], r["labels"])
    a.set_xlim(x[0], x[-1])
    a.set_ylabel("frequency (THz)")
    b.plot(r["dos"]["g"], r["dos"]["f"])
    b.set_xlabel("DOS")
    fig.tight_layout()
    fig.savefig("phonons.png", dpi=150)
    print("saved phonons.png")
''',
    "report_elastic": '''def report_elastic(C, stress0=None, unconverged=0):
    r = analyse(C, stress0, unconverged)
    print("C (GPa, Voigt order xx yy zz yz xz xy):")
    print(np.array2string(np.array(r["C"]), precision=1, suppress_small=True))
    if "cubic" in r:
        c = r["cubic"]
        print(f"C11 = {c['C11']:.1f}, C12 = {c['C12']:.1f}, C44 = {c['C44']:.1f} GPa, Zener {c['zener']:.2f}")
        print("Born stability (C11 > |C12|, C11 + 2 C12 > 0, C44 > 0):", c["born"])
    print("stable (Born criterion):", r["stable"])
    if r["stable"]:
        print(f"B = {r['B']:.1f} GPa, G = {r['G']:.1f} GPa (Voigt-Reuss-Hill), E = {r['E']:.1f} GPa, nu = {r['nu']:.3f}")
    for note in r["notes"]:
        print(note)
''',
    "report_saddle": '''def report_saddle(energy, converged, steps, eigenvalues=None, *mode):
    print(f"saddle {energy:+.4f} eV from the start, {'converged' if converged else 'not converged'} after {steps} steps")
''',
    "hessian_progress": "def hessian_progress(done, total):\n    pass\n",
    "report_adsorption": '''def report_adsorption(total, slab, molecule, converged=True):
    print(f"E_ads = {total - slab - molecule:.4f} eV" + ("" if converged else " (not converged)"))
''',
    "recorder": '''def recorder(atoms, dt_fs, steps):     # the page keeps the run for its analysis; nothing to do here
    return (lambda: None), max(1, steps)
''',
    "report_eos": '''def report_eos(eos, atoms, pressure=None):
    v0, e0, b = eos.fit()
    print(f"V0 {v0:.4f} A^3, E0 {e0:.6f} eV, B {b / units.GPa:.2f} GPa")
''',
}


def _setup(code, model, charge, spin, structures):
    """Source of the part before the task: structure, calculator and the stand-ins for the page's helpers."""
    kw = "" if charge is None else f", charge={int(charge)}, spin={int(spin)}"
    rd = "read(io.StringIO(XYZ), index=\":\", format=\"extxyz\")"
    out = ["import io", "import numpy as np", "from ase import units", "from ase.io import read"]
    if model is None:
        out += ["from ase.calculators.emt import EMT", ""]
        calc = "calc = EMT()\nmake_calc = EMT"
        note = "# Demo mode: the page used ASE's EMT stand-in. For a real model, use load_calculator as in the README."
    else:
        out += ["from ilmlip import load_calculator", ""]
        calc = f"make_calc = lambda: load_calculator({json.dumps(model)}{kw})\ncalc = make_calc()"
        note = None
    xyz = "".join(structures)
    out += [f"XYZ = {xyz!r}", f"images = {rd}", "atoms = images[0]", ""]
    out += ([note] if note else []) + [calc, ""]
    for name in dict.fromkeys(HELPER_MODULES[k] for k in HELPER_MODULES if k + "(" in code):
        out += [_module_source(name)]
    out += [STUBS[k] for k in STUBS if k + "(" in code or k == "emit"]
    return "\n".join(out)


def _pip_line(model, src):
    deps = (["ilmlip"] if model is not None else []) + ['"ase>=3.29"', "numpy"]
    if re.search(r"\bscipy\b|ase\.(eos|mep)\b", src):
        deps.append("scipy")
    if re.search(r"matplotlib|ase\.(vibrations|spectrum)\b", src):
        deps.append("matplotlib")
    return "pip install " + " ".join(deps)


def export_script(code, fmt="py", model=None, charge=None, spin=None, structures=(), title="ILMlip run",
                  image=None, page=None, page_note=None):
    """The page's run as a standalone ASE script (fmt "py") or notebook JSON (fmt "ipynb"): structures
    holds the extxyz of the start structure and for NEB also the final one; model None is demo mode.
    image is a base64 PNG of the viewer and page the Try-it URL that reopens this setup (page_note says what it lacks). The image and the
    link go into the notebook's first cell, the link also into the .py header."""
    if fmt not in ("py", "ipynb"):
        raise ValueError(f"unknown export format {fmt!r}")
    compile(code, "<export>", "exec")   # edited code with a syntax error fails here, not on the desktop
    setup = _setup(code, model, charge, spin, structures)
    pip = _pip_line(model, setup + code)
    if fmt == "py":
        link = f"# Open this exact setup in the browser: {page}" + (f" ({page_note})" if page_note else "") + "\n" if page else ""
        return f"# {title}\n{link}# {pip}\n\n{setup}\n\n{code}"
    def cell(kind, text):
        src = text.rstrip("\n").splitlines(keepends=True)
        c = {"cell_type": kind, "metadata": {}, "source": src}
        return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}
    head = cell("markdown", f"# {title}\n\n" + ("![viewer](attachment:viewer.png)\n\n" if image else "")
                + (f"Open this exact setup in the browser: [link]({page})" + (f" {page_note}" if page_note else "") + "\n\n" if page else "") + f"    {pip}")
    if image:
        head["attachments"] = {"viewer.png": {"image/png": image}}
    cells = [head, cell("code", setup), cell("code", code)]
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    return json.dumps({"nbformat": 4, "nbformat_minor": 4, "metadata": meta, "cells": cells}, indent=1) + "\n"
