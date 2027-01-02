"""Runs user code in the worker. Module-level loops yield every 25 ms and raise Stopped on a stop
request; code inside functions is not instrumented."""
import ast
import time
import traceback

import numpy as np
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from . import analysis, eosfit, elastic, phonons
from . import io as pgio
from . import vibes
from .prfo import fd_hessian, prfo

ATOM_FRAMES = 2_000_000     # stored trajectory budget in atom-frames; later frames are shown, not stored
VIEW_FRAMES = 500           # frames of a finished run on the slider
SERIES = ("epot", "ekin", "etot", "temperature", "fmax", "volume", "pressure_GPa")


class Stopped(BaseException):
    pass


class State:
    atoms = original = calc = make_calc = None
    images = []
    frames = []
    species = None
    cs_state = None
    cs_avail = set()
    charge, spin = 0, 1
    stop = False
    last_tick = last_frame = t0 = 0.0
    series = {}
    steps = emits = 0
    per_step = 0
    total = None
    time_ps = None
    vib = None
    rec = None
    held = None
    warned = False
    first = 0           # where the frames of this run start in `frames`
    last_stored = None  # the latest frame sent, if it belongs to the trajectory


S = State()
_js = {}


def attach(js_module):
    _js["js"] = js_module


def post(msg):
    from pyodide.ffi import to_js
    from js import Object
    _js["js"].pgPost(to_js(msg, dict_converter=Object.fromEntries))


def set_view(style=None, ortho=None, reset=False):
    """Switch the viewer style, orthographic projection or the camera from a script."""
    post({"type": "view", "style": style, "ortho": ortho, "reset": bool(reset)})


def log(text, level="info"):
    post({"type": "log", "text": text, "level": level})


def set_atoms(atoms, images=None):
    S.atoms, S.original, S.images, S.frames = atoms, atoms.copy(), list(images or []), []
    S.rec = None
    S.charge, S.spin = int(atoms.info.get("charge", S.charge)), int(atoms.info.get("spin", S.spin))


def frame_msg(atoms, props):
    res = atoms.calc.results if atoms.calc is not None else {}
    f = dict(numbers=atoms.numbers.astype(np.int32), positions=np.array(atoms.positions, np.float64).ravel(),
             cell=np.array(atoms.cell.array.ravel(), np.float64), pbc=[bool(b) for b in atoms.pbc], props=props)
    if "energy" in res:
        f["energy"] = float(res["energy"])
    if "forces" in res:
        f["forces"] = np.array(res["forces"], np.float64).ravel()
    if "stress" in res:
        f["stress"] = np.array(res["stress"], np.float64)
    if "molecule" in atoms.arrays:
        f["molecule"] = atoms.arrays["molecule"].astype(np.uint8)
    fixed = [i for c in atoms.constraints if isinstance(c, FixAtoms) for i in c.get_indices()]
    if fixed:      # the page writes it back into the structure it edits, links and exports
        f["move_mask"] = np.ones(len(atoms), np.uint8)
        f["move_mask"][fixed] = 0
    return f


def stats():
    wall = time.monotonic() - S.t0
    n = S.steps
    return dict(wall_s=wall, steps=n, ms_per_step=1000 * wall / n if n else None,
                atom_steps_per_s=n * S.per_step / wall if n and wall > 0 else None)


def emit(atoms, store=True, atoms_per_step=None, total=None, **props):
    """Store a structure in the trajectory, send a frame (about 30 per s, 10 per s above 5000 atoms) and plot points.
    props: step, time_ps, any number; atoms_per_step and total feed the progress statistics."""
    p = {k: (float(v) if np.isscalar(v) and not isinstance(v, (bool, str)) else v) for k, v in props.items()}
    if atoms.calc is not None:
        try:
            p.setdefault("epot", float(atoms.get_potential_energy()))
            p.setdefault("fmax", float(np.sqrt((atoms.get_forces() ** 2).sum(1).max())) if len(atoms) else 0.0)
        except Exception as exc:
            if not S.warned:
                S.warned = True
                log(f"The calculator failed while reporting a step ({type(exc).__name__}: {exc}); "
                    "energies and forces are missing from the plots.", "warn")
    if atoms.has("momenta") and np.any(atoms.get_momenta()):
        p.setdefault("ekin", float(atoms.get_kinetic_energy()))
        p.setdefault("temperature", float(atoms.get_temperature()))
        if "epot" in p:
            p.setdefault("etot", p["epot"] + p["ekin"])
    if atoms.cell.rank == 3:
        p.setdefault("volume", float(atoms.get_volume()))
    res = atoms.calc.results if atoms.calc is not None else {}
    if "stress" in res and atoms.cell.rank == 3:
        p.setdefault("pressure_GPa", float(-np.mean(res["stress"][:3]) / units.GPa))
    if not props.get("final"):
        S.emits += 1
        S.steps = int(p["step"]) if "step" in p else S.emits
        S.per_step = atoms_per_step or len(atoms)
    S.total = total or S.total
    S.time_ps = p.get("time_ps")
    frame = frame_msg(atoms, p)
    if store:
        limit = min(10000, max(2, ATOM_FRAMES // len(atoms)))
        if len(S.frames) < limit:
            a = atoms.copy()
            a.calc = SinglePointCalculator(a, **{k: v for k, v in res.items()
                                                 if k in ("energy", "forces", "stress", "free_energy")})
            a.page_props = p
            S.frames.append(a)
        elif len(S.frames) == limit:
            S.frames.append(None)
            log(f"trajectory limit of {limit} frames reached for {len(atoms)} atoms: further frames are shown, not stored", "warn")
    x = p["time_ps"] if "time_ps" in p else p.get("step", len(S.frames))
    for name in SERIES:
        if name in p:
            xs, ys = S.series.setdefault(name, ([], []))
            xs.append(float(x))
            ys.append(p[name])
    if "band" in p:
        post({"type": "series", "name": "neb", "x": list(range(len(p["band"]))), "y": [float(v) for v in p["band"]],
              "replace": True})
        p["band"] = [float(v) for v in p["band"]]
    now = time.monotonic()
    S.held = frame
    S.last_stored = frame if store else None
    if now - S.last_frame > (0.1 if len(atoms) > 5000 else 0.033) or not store or props.get("final"):
        S.last_frame = now
        S.held = None
        st = stats()
        post({"type": "frame", "frame": frame, "time_ps": S.time_ps, "stats": st})
        if S.total:
            rate = f", {st['ms_per_step']:.1f} ms per step" if st["ms_per_step"] else ""
            post({"type": "status", "stage": "run", "progress": min(1.0, S.steps / S.total),
                  "text": f"Step {S.steps} of {int(S.total)}{rate}"})
        flush_series()


def post_trajectory():
    """After a run the slider gets evenly spaced saved frames, the last one included: what it shows must not depend
    on how fast the run was (the frames sent while running do)."""
    saved = [a for a in S.frames[S.first:] if a is not None]
    if S.last_stored is None or len(saved) < 2:
        return
    n = len(saved[-1])
    frames = [frame_msg(a, a.page_props) for a in thin(saved, min(VIEW_FRAMES, max(2, ATOM_FRAMES // n)))]
    if S.frames[-1] is None:        # past the storage limit: the final state is still shown
        frames[-1] = S.last_stored
    post({"type": "trajectory", "frames": frames})


def thin(items, most):
    """Every k-th item and the last one, at most `most` in all."""
    k = max(1, -(-(len(items) - 1) // (most - 1)))
    picked = items[::k]
    return picked if (len(items) - 1) % k == 0 else picked + [items[-1]]


def flush_series():
    xl = "time (ps)" if S.time_ps is not None else "step"
    for name, (xs, ys) in S.series.items():
        if xs:
            post({"type": "series", "name": name, "x": list(xs), "y": list(ys), "xlabel": xl})
    S.series = {}


async def _tick():
    if S.stop:
        raise Stopped()
    now = time.monotonic()
    if now - S.last_tick > 0.025:
        flush_series()
        await _js["js"].pgYield()
        if S.stop:
            raise Stopped()
        S.last_tick = time.monotonic()


class _Ticker(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        return node
    visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = visit_FunctionDef

    def _loop(self, node):
        self.generic_visit(node)
        tick = ast.Expr(ast.Await(ast.Call(ast.Name("_tick", ast.Load()), [], [])))
        node.body.insert(0, ast.copy_location(tick, node.body[0]))
        return node
    visit_For = visit_While = _loop


def _where(exc):
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<script>"]
    return f" (line {lines[-1]})" if lines else ""


def preparing():
    post({"type": "status", "stage": "run", "progress": None, "text": "Preparing the plots..."})


def report_vibrations(atoms, hessian=None, sigma=10.0, temperature=None):
    """Send the mode table, zero-point energy and density of states for a Hessian (eV/A^2, 3N x 3N, from
    displacements of the atoms) to the page (message type 'vibrations').  An ase Vibrations object is accepted too."""
    preparing()
    if hessian is None:
        data = atoms.get_vibrations()
        atoms, hessian = data.get_atoms(), data.get_hessian_2d()
    result, S.vib = vibes.analyse(atoms, hessian, float(sigma))
    post({"type": "vibrations", "result": result})


def report_eos(eos, atoms, pressure=None):
    """Fit an ase.eos.EquationOfState, print the summary and send the result to the page (message type 'eos')."""
    preparing()
    r = eosfit.analyse(eos, atoms, pressure)
    if "v0" in r:
        print(f"V0 = {r['v0']:.3f} A^3 ({r['v0_atom']:.3f} A^3/atom), E0 = {r['e0']:.5f} eV, B = {r['B_GPa']:.1f} GPa")
    for note in r["notes"]:
        print(note)
    post({"type": "eos", "result": r})


def report_phonons(ph, kpath=None, mesh=(12, 12, 12), sigma=0.1):
    """Send the band structure along an ase BandPath (default: the lattice's standard path) and the density of states
    of a finished phonons.Phonons run to the page (message type 'phonons')."""
    preparing()
    path = kpath if kpath is not None else ph.atoms.cell.bandpath(npoints=150, pbc=ph.atoms.pbc)
    r = ph.analyse(path, mesh, sigma)
    print(f"{r['n_atoms']} atoms, supercell {'x'.join(map(str, r['supercell']))}, frequencies {r['f_min']:.3f} to {r['f_max']:.2f} THz")
    for note in r["notes"]:
        print(note)
    if ph.reduced_from and ph.reduced_from != len(ph.atoms):
        post({"type": "frame", "frame": frame_msg(ph.atoms, {"step": 0})})
        r["structure"] = {**pgio.info(ph.atoms, S.species), "primitive": True, "note": f"Reduced from {ph.reduced_from} atoms."}
    post({"type": "phonons", "result": r})


def report_elastic(C, stress0=None, unconverged=0):
    """Analyse a 6x6 stiffness matrix (GPa, Voigt order xx yy zz yz xz xy), print the summary and send it to the page.
    stress0 is the Voigt stress of the reference cell (GPa), unconverged the number of strain points whose relaxation stopped early."""
    preparing()
    r = elastic.analyse(C, stress0, unconverged)
    if r["stable"]:
        print(f"B = {r['B']:.1f} GPa, G = {r['G']:.1f} GPa (Voigt-Reuss-Hill), E = {r['E']:.1f} GPa, nu = {r['nu']:.3f}")
    for note in r["notes"]:
        print(note)
    post({"type": "elastic", "result": r})


def report_saddle(energy, converged, steps, eigenvalues=None, atoms=None, free=None, hessian=None):
    """Send the result of a saddle search to the page (message type 'saddle'): energy relative to the start (eV), the
    converged flag, the step count and, when checked, the eigenvalues of the free-atom Hessian (eV/A^2). With that
    Hessian and the indices of the free atoms, the most negative normal mode is kept for vib_frames(0)."""
    preparing()
    r = dict(energy=float(energy), converged=bool(converged), steps=int(steps), eigenvalues=None)
    if eigenvalues is not None:
        ev = np.asarray(eigenvalues, float)
        r.update(eigenvalues=ev[:6].tolist(), n_negative=int((ev < -0.01).sum()), n_modes=len(ev))
        if hessian is not None and r["n_negative"]:
            # mass-weighted; rigid motions are projected out only if no atom is fixed
            energies, modes, _ = vibes.solve(atoms[free], hessian, rigid=len(free) == len(atoms))
            full = np.zeros((1, len(atoms), 3))
            full[0, free] = modes[0]        # the lowest comes first
            S.vib = dict(atoms=atoms.copy(), modes=full)
            r["imag_cm1"] = float(energies[0].imag / units.invcm)
    post({"type": "saddle", "result": r})


def hessian_progress(done, total):
    """Status line while a saddle search builds a finite-difference Hessian, one column at a time."""
    now = time.monotonic()
    if now - S.last_frame > 0.1 or done == total:
        S.last_frame = now
        post({"type": "status", "stage": "run", "progress": done / total, "text": f"Hessian: column {done} of {total}"})


def report_adsorption(total, slab, molecule, converged=True):
    """Send the adsorption energy (eV) and the three energies it comes from to the page (message type 'adsorption')."""
    r = dict(e_ads=float(total - slab - molecule), total=float(total), slab=float(slab), molecule=float(molecule),
             converged=bool(converged))
    print(f"E_ads = {r['e_ads']:.4f} eV")
    post({"type": "adsorption", "result": r})


def recorder(atoms, dt_fs, steps):
    """(callback, interval) that keep what the analysis of an MD run needs, independent of the log interval."""
    if not S.keep:
        return (lambda: None), 1
    S.rec = analysis.Record(atoms, float(dt_fs), int(steps))
    return S.rec, S.rec.stride


def analyse(kind, skip_ps=0.0, a=None, b=None):
    """One analysis of the recorded MD run: msd, vacf, rotation (elements a-b) or rdf (all pairs)."""
    if S.rec is None:
        raise ValueError("nothing was recorded: run molecular dynamics first")
    if kind == "rotation":
        return analysis.rotation(S.rec, a, b, skip_ps)
    if kind == "rdf":
        return analysis.rdf(S.rec, skip_ps)
    return {"msd": analysis.msd, "vacf": analysis.vacf}[kind](S.rec, skip_ps)


def vib_frames(mode, amplitude=0.5, n=12):
    """Frames of one mode of the last reported vibrations."""
    if S.vib is None:
        raise ValueError("run the vibrations task first")
    out = []
    for a in vibes.frames(S.vib, int(mode), float(amplitude), int(n)):
        out.append(frame_msg(a, {"step": len(out)}))
    return out


def _q(charge):
    return f"{charge:+d}" if charge else "0"


def electrons(atoms, charge):
    return int(atoms.numbers.sum()) - int(charge)


def available_states():
    """The loadable states as 'charge -3 to 3: multiplicity 1 to 6'."""
    states = {tuple(S.cs_state)} | set(S.cs_avail)
    parts = []
    for q in sorted({q for q, _ in states}):
        v = sorted(s for p, s in states if p == q)
        text = f"{v[0]} to {v[-1]}" if v == list(range(v[0], v[-1] + 1)) and len(v) > 2 else ", ".join(map(str, v))
        if parts and parts[-1][2] == text and parts[-1][1] == q - 1:
            parts[-1][1] = q
        else:
            parts.append([q, q, text])
    return "; ".join(f"charge {_q(a) if a == b else f'{_q(a)} to {_q(b)}'}: multiplicity {t}" for a, b, t in parts)


def check_charge_spin(atoms, charge, spin, strict=False):
    """Raise ValueError when charge and multiplicity do not fit the structure or the model."""
    charge, spin = int(charge), int(spin)
    if spin < 1:
        raise ValueError(f"the spin multiplicity must be 1 or more (2S + 1), not {spin}")
    n = electrons(atoms, charge)
    name = atoms.get_chemical_formula()
    if n < 0:
        raise ValueError(f"{name} has only {int(atoms.numbers.sum())} electrons, it cannot have charge {_q(charge)}")
    if spin - 1 > n or (n - (spin - 1)) % 2:
        fits = [s for s in (1, 2, 3, 4) if s - 1 <= n and (n - (s - 1)) % 2 == 0]
        raise ValueError(f"{name} with charge {_q(charge)} has {n} electrons, which cannot make multiplicity {spin}"
                         f" (2S + 1 = {spin} means {spin - 1} unpaired). Choose from {', '.join(map(str, fits))}")
    if S.cs_state is not None:
        if abs(charge) > 10 or spin > 11:
            raise ValueError("the model covers |charge| <= 10 and multiplicity <= 11")
        if (charge, spin) != tuple(S.cs_state) and (strict or (charge, spin) not in S.cs_avail):
            raise ValueError(f"charge {_q(charge)} with multiplicity {spin} is not available in the browser. "
                             f"Available: {available_states()}")


def set_charge_spin(charge=0, spin=1):
    """Set charge and multiplicity after checking them; returns the electron count."""
    charge, spin = int(charge), int(spin)
    takes = S.cs_state is not None
    if not takes and (charge, spin) != (0, 1):
        raise ValueError("this model has no charge or spin input; it describes neutral, closed-shell-like "
                         "structures in the way its training data did")
    if takes and S.atoms is not None:
        check_charge_spin(S.atoms, charge, spin)
    S.charge, S.spin = charge, spin
    return dict(electrons=electrons(S.atoms, charge) if S.atoms is not None else None)


def apply_charge_spin():
    if S.cs_state is None or S.atoms is None:
        return
    for a in [S.atoms] + list(S.images):
        check_charge_spin(a, S.charge, S.spin, strict=True)
        a.info["charge"], a.info["spin"] = S.charge, S.spin


async def run(code, record=True):
    """Execute code; returns {ok, error?, stopped?, stats, time_ps}.  Globals: atoms, calc, images, emit,
    make_calc, report_vibrations, report_eos, report_phonons, report_elastic, report_saddle, report_adsorption, Phonons, primitive_cell,
    prfo, fd_hessian, hessian_progress."""
    S.warned = False
    S.last_tick = S.t0 = time.monotonic()
    S.steps = S.emits = S.per_step = 0
    S.total = S.time_ps = S.held = S.rec = None
    S.keep = bool(record)     # false: the page offers no analysis of this run
    S.first, S.last_stored = len(S.frames), None
    try:
        apply_charge_spin()
        tree = ast.fix_missing_locations(_Ticker().visit(ast.parse(code, "<script>")))
        compiled = compile(tree, "<script>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    except SyntaxError as e:
        return {"ok": False, "error": f"SyntaxError: {e.msg} (line {e.lineno})"}
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    g = {"__name__": "__main__", "atoms": S.atoms, "calc": S.calc, "images": S.images or [S.atoms], "set_view": set_view,
         "emit": emit, "make_calc": S.make_calc, "report_vibrations": report_vibrations, "report_eos": report_eos,
         "report_phonons": report_phonons, "report_elastic": report_elastic, "report_saddle": report_saddle,
         "report_adsorption": report_adsorption, "recorder": recorder, "prfo": prfo, "fd_hessian": fd_hessian, "hessian_progress": hessian_progress, "Phonons": phonons.Phonons, "primitive_cell": phonons.primitive_cell, "_tick": _tick}
    try:
        r = eval(compiled, g)
        if r is not None:
            await r
        out = {"ok": True}
    except Stopped:
        out = {"ok": True, "stopped": True}
    except BaseException as e:
        log("".join(traceback.format_exception(e)), "error")
        out = {"ok": False, "error": f"{type(e).__name__}: {e}{_where(e)}"}
        miss = next((x for x in (e, e.__cause__, e.__context__) if hasattr(x, "symbols")), None)
        if miss is not None:
            out["missing"] = list(miss.symbols)
    flush_series()
    if S.held is not None:
        post({"type": "frame", "frame": S.held, "time_ps": S.time_ps, "stats": stats()})
        S.held = None
    post_trajectory()
    out.update(stats=stats(), time_ps=S.time_ps)
    if S.rec is not None:
        out["record"] = S.rec.summary()
    post({"type": "status", "stage": "run", "progress": 1.0 if out["ok"] and not out.get("stopped") else None,
          "text": f"{S.steps} steps in {out['stats']['wall_s']:.1f} s"})
    if isinstance(g.get("atoms"), type(S.atoms)):
        S.atoms = g["atoms"]
    return out


def make_calculator(meta):
    """Calculator factory for the engine in js.engine; meta is the header of the model file."""
    from .ilmlip_web import IlmlipWebCalculator, JsEngine
    engine = JsEngine(_js["js"])
    return lambda: IlmlipWebCalculator(engine, meta)


def set_stop(value):
    S.stop = bool(value)


def release():
    """Drop the calculator of the previous model before the next one is built."""
    import gc
    S.calc = S.make_calc = None
    gc.collect()


def set_model(meta=None, avail=()):
    """meta is a model file header (None: EMT demo); avail lists further (charge, spin) files."""
    S.cs_state = None
    S.cs_avail = {(int(q), int(s)) for q, s in avail}
    if meta is None:
        from ase.calculators.emt import EMT, parameters
        from ase.data import atomic_numbers
        S.make_calc, S.species = EMT, [atomic_numbers[s] for s in parameters]
    else:
        S.make_calc, S.species = make_calculator(meta), [int(z) for z in meta["species"]]
        if meta.get("charge_spin"):
            S.cs_state = tuple(int(v) for v in meta["charge_spin"])
    S.calc = S.make_calc()
    return {"species": S.species}


def structure(source, payload, role="main"):
    note = None
    if source == "reset":
        frames = [S.original.copy()]
    elif source == "build":
        atoms, note = pgio.build(payload, S.atoms)
        frames = [atoms]
    elif source == "file":
        frames = pgio.read(payload["name"], payload["bytes"])
        if payload.get("repeat"):
            frames = [pgio.edit(frames[0], {"op": "repeat", "n": list(payload["repeat"])})]
    else:
        raise ValueError(f"unknown structure source {source!r}")
    atoms = frames[0]
    if role == "final":
        if S.atoms is None:
            raise ValueError("load the initial structure first")
        S.images = [S.atoms.copy(), atoms]
    else:
        set_atoms(atoms, frames if len(frames) > 1 else None)
    post({"type": "frame", "frame": frame_msg(atoms, {"step": 0})})
    return {**pgio.info(atoms, S.species), "note": note}


def template(task, params=None):
    from . import tasks
    return tasks.template(task, params)


def export_script(fmt, code, model, charge, spin, start, title, image=None, page=None, page_note=None):
    """start is the extxyz of the initial structure; NEB adds the final one."""
    from . import tasks
    final = S.images[-1] if len(S.images) > 1 else None
    structures = [start] + ([pgio.write("extxyz", [final]).decode()] if final is not None else [])
    return tasks.export_script(code, fmt, model, charge, spin, structures, title, image, page, page_note)


def call(name, args=()):
    """Entry points the page may call through the worker message 'call'."""
    fn = {"analyse": analyse, "vib_frames": vib_frames, "set_charge_spin": set_charge_spin}.get(name)
    if fn is None:
        raise ValueError(f"unknown call {name!r}")
    from pyodide.ffi import to_js
    from js import Object
    return to_js(fn(*args), dict_converter=Object.fromEntries)


def export(fmt):
    frames = [f for f in S.frames if f is not None] or [S.atoms]
    return pgio.write(fmt, frames)
