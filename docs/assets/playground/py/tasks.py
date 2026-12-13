"""Templates: readable ASE code per task. template(task, params) returns the source; it runs with
atoms, calc, images, make_calc, emit, report_vibrations and report_eos."""

import math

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
    target = "FrechetCellFilter(atoms)" if cell else "atoms"
    # the cell filter's forces include the stress: that is what fmax is compared with
    shown = "fmax=float(np.sqrt((target.get_forces() ** 2).sum(1).max())), " if cell else ""
    setup = f"target = {target}\nopt = {opt}(target)" if cell else f"opt = {opt}(atoms)"
    return f'''# {DOCS}optimize.html
from {mod} import {opt}
{head}
atoms.calc = calc
{setup}
opt.attach(lambda: emit(atoms, step=opt.nsteps, {shown}total={steps}), interval=1)
for _ in opt.irun(fmax={fmax}, steps={steps}):
    pass
print("converged" if opt.converged() else "not converged", "after", opt.nsteps, "steps")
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
dyn.attach(lambda: emit(atoms, step=dyn.nsteps, time_ps=dyn.nsteps * dyn.dt / units.fs / 1000, total={steps}), interval={every})
for _ in dyn.irun({steps}):
    pass
print(f"{{dyn.nsteps}} steps, T = {{atoms.get_temperature():.1f}} K")
'''


def neb(p):
    opt, mod = _optimizer(p, "FIRE")
    n, fmax, steps = _int(p, "n_images", 5, 1, 50), _num(p, "fmax", 0.05, 1e-6, 100), _int(p, "steps", 200, 1, 100000)
    climb = "True" if p.get("climb", True) else "False"
    return f'''# {DOCS}neb.html
import numpy as np
from ase.mep import NEB
from {mod} import {opt}

assert len(images) >= 2, "NEB needs the initial and the final structure"
initial, final = images[0], images[-1]
chain = [initial] + [initial.copy() for _ in range({n})] + [final]
for image in chain:
    image.calc = make_calc()
neb = NEB(chain, k={_num(p, "k", 0.1, 1e-6, 100)}, climb={climb}, method="improvedtangent")
neb.interpolate(method="idpp", mic=True)

def report():
    band = [im.get_potential_energy() for im in chain]
    emit(chain[int(np.argmax(band))], store=False, step=opt.nsteps, band=[e - band[0] for e in band],
         atoms_per_step={n} * len(initial), total={steps})

opt = {opt}(neb)
opt.attach(report, interval=1)
for _ in opt.irun(fmax={fmax}, steps={steps}):
    pass
band = [im.get_potential_energy() for im in chain]
print(f"barrier {{max(band) - band[0]:.4f}} eV, reaction energy {{band[-1] - band[0]:.4f}} eV")
for k, image in enumerate(chain):
    emit(image, step=k, final=True, band=[e - band[0] for e in band])
'''


def vibrations(p):
    delta = _num(p, "delta", 0.005, 1e-4, 1)
    relax = bool(p.get("relax", True))
    head = "from ase.optimize import BFGS\n" if relax else ""
    first = """# relax first: the frequencies are only meaningful at a minimum
opt = BFGS(atoms, logfile=None)
opt.attach(lambda: emit(atoms, step=opt.nsteps, total=200), interval=1)
for _ in opt.irun(fmax=0.01, steps=200):
    pass
print("relaxed" if opt.converged() else "not converged", "after", opt.nsteps, "steps")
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
    pts, strain = _int(p, "points", 7, 3, 101), _num({"s": float(p.get("strain", 5)) / 100}, "s", 0.05, 0.001, 0.5)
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


def script(_p):
    return '''# Free script: atoms, calc, images, make_calc and emit(atoms, **props) are defined.
# ASE documentation: https://docs.ase-lib.org/
atoms.calc = calc
print(atoms.get_potential_energy())
'''


TASKS = dict(single=single, relax=relax, md=md, neb=neb, vibrations=vibrations, eos=eos, script=script)


def template(task, params=None):
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    return TASKS[task](params or {})
