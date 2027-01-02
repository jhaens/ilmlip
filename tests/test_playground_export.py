"""The Try-it page's export (docs/assets/playground/py/tasks.py: export_script): standalone ASE script or notebook."""
import ast
import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write
from ase.mep import NEB
from ase.optimize import BFGS, FIRE

SPEC = importlib.util.spec_from_file_location(
    "pg_tasks", Path(__file__).parent.parent / "docs/assets/playground/py/tasks.py")
tasks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tasks)


def extxyz(atoms):
    import io
    buf = io.StringIO()
    write(buf, atoms, format="extxyz")
    return buf.getvalue()


CU = extxyz(bulk("Cu", cubic=True))
PARAMS = {"md": {"steps": 3, "every": 1}, "relax": {"steps": 5}, "neb": {"steps": 2}, "eos": {"points": 7}}


@pytest.mark.parametrize("task", sorted(tasks.TASKS))
@pytest.mark.parametrize("model", [None, "OAM-S-omat"])
def test_exports_parse(task, model):
    code = tasks.template(task, PARAMS.get(task))
    src = tasks.export_script(code, "py", model, structures=[CU, CU])
    ast.parse(src)
    assert ("load_calculator(" in src) == (model is not None)
    assert ("EMT()" in src) == (model is None)


def test_charge_spin_reaches_the_calculator():
    src = tasks.export_script("print(1)", "py", "OMOL-S", charge=-1, spin=2, structures=[CU])
    assert 'load_calculator("OMOL-S", charge=-1, spin=2)' in src


def test_notebook_is_nbformat_4():
    nb = json.loads(tasks.export_script(tasks.template("relax"), "ipynb", "OAM-S-omat", structures=[CU]))
    assert nb["nbformat"] == 4 and {"kernelspec", "language_info"} <= set(nb["metadata"])
    assert [c["cell_type"] for c in nb["cells"]] == ["markdown", "code", "code"]
    for c in nb["cells"]:
        assert isinstance(c["source"], list) and all(isinstance(x, str) for x in c["source"])
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            ast.parse("".join(c["source"]))
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


def test_notebook_first_cell_has_image_link_and_deps():
    png = base64.b64encode(b"\x89PNG").decode()
    nb = json.loads(tasks.export_script(tasks.template("eos", PARAMS["eos"]), "ipynb", "OAM-S-omat", structures=[CU],
                                        image=png, page="https://x.org/p.html#%7B%22c%22%3A%22f%28%29%22%7D", page_note="Load it by hand."))
    head = nb["cells"][0]
    text = "".join(head["source"])
    assert head["attachments"] == {"viewer.png": {"image/png": png}} and "![viewer](attachment:viewer.png)" in text
    assert "Open this exact setup in the browser: [link](https://x.org/p.html#%7B%22c%22%3A%22f%28%29%22%7D) Load it by hand." in text
    py = tasks.export_script("print(1)", "py", None, structures=[CU], page="https://x.org/p.html#a")
    assert py.splitlines()[1] == "# Open this exact setup in the browser: https://x.org/p.html#a"
    assert 'pip install ilmlip "ase>=3.29" numpy scipy' in text and "matplotlib" not in text
    plain = json.loads(tasks.export_script("print(1)", "ipynb", None, structures=[CU]))["cells"][0]
    assert "attachments" not in plain and "pip install \"ase>=3.29\" numpy" in "".join(plain["source"])
    assert "matplotlib" in tasks.export_script("import matplotlib\n", "py", None, structures=[CU]).splitlines()[1]


def test_bad_inputs():
    with pytest.raises(ValueError):
        tasks.export_script("pass", "docx")
    with pytest.raises(SyntaxError):
        tasks.export_script("def (", "py")


@pytest.mark.parametrize("task", ["single", "relax", "md", "eos", "vibrations", "neb"])
def test_demo_script_runs(task, tmp_path):
    code = tasks.template(task, {**PARAMS.get(task, {}), **({"relax": False} if task == "vibrations" else {})})
    two = extxyz(bulk("Cu", cubic=True)) if task != "neb" else None
    structures = [two] if two else [extxyz(_chain(0.0)), extxyz(_chain(1.0))]
    path = tmp_path / "run.py"
    path.write_text(tasks.export_script(code, "py", None, structures=structures))
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]


def _chain(x):
    from ase import Atoms
    a = Atoms("Cu2", positions=[(0, 0, 0), (2.5 + x, 0, 0)], cell=[8, 8, 8], pbc=True)
    return a


CU_PRIM = extxyz(bulk("Cu"))


def _run(code, tmp_path):
    path = tmp_path / "run.py"
    path.write_text(tasks.export_script(code, "py", None, structures=[CU_PRIM]))
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_phonons_script_runs_standalone(tmp_path):
    out = _run(tasks.template("phonons", {"supercell": 2, "mesh": 4, "points": 20}), tmp_path)
    assert "frequencies" in out and "high-symmetry points" in out and "THz" in out
    assert "G:" in out.replace("Γ", "G") or "X:" in out


def test_elastic_script_runs_standalone(tmp_path):
    out = _run(tasks.template("elastic"), tmp_path)
    assert "C11 =" in out and "Born stability" in out and "B = " in out


def test_phonons_notebook_helpers_in_setup_cell():
    nb = json.loads(tasks.export_script(tasks.template("phonons"), "ipynb", None, structures=[CU_PRIM]))
    setup, task = ("".join(c["source"]) for c in nb["cells"][1:])
    assert "class Phonons" in setup and "def report_phonons" in setup
    assert "class Phonons" not in task and "report_phonons(" in task
    for c in nb["cells"][1:]:
        ast.parse("".join(c["source"]))
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


def _al_hop():
    from ase.build import add_adsorbate, fcc100
    from ase.constraints import FixAtoms
    slab = fcc100("Al", (3, 3, 3), vacuum=6)
    add_adsorbate(slab, "Al", 1.9, "hollow")
    slab.set_constraint(FixAtoms(indices=range(18)))
    slab.calc = EMT()
    BFGS(slab, logfile=None).run(fmax=0.01)
    d = slab.cell[0, 0] / 3
    start = slab.copy()
    start.set_constraint(slab.constraints)
    start.positions[-1, 0] += 0.3 * d
    return slab, start, d


def test_saddle_script_matches_neb(tmp_path):
    slab, start, d = _al_hop()
    end = slab.copy()
    end.positions[-1, 0] += d
    end.calc = EMT()
    BFGS(end, logfile=None).run(fmax=0.01)
    chain = [slab] + [slab.copy() for _ in range(5)] + [end]
    for image in chain:
        image.calc = EMT()
    neb = NEB(chain, climb=True, method="improvedtangent")
    neb.interpolate(method="idpp", mic=True)
    FIRE(neb, logfile=None).run(fmax=0.02, steps=500)
    energies = [im.get_potential_energy() for im in chain]
    barrier = max(energies) - energies[0]
    code = tasks.template("saddle", {"direction": f"[[27, {0.5 * d}, 0, 0]]", "fmax": 0.01})
    path = tmp_path / "run.py"
    path.write_text(tasks.export_script(code, "py", None, structures=[extxyz(start)]) + "\nprint('POS', atoms.positions[-1].tolist(), 'E0', e0)\n")
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "1 negative Hessian eigenvalue" in r.stdout and "converged" in r.stdout
    e_saddle = float(r.stdout.split("saddle energy")[1].split()[0])
    assert abs(e_saddle - energies[0] - barrier) < 0.02, (barrier, r.stdout)
    pos = np.array(ast.literal_eval(r.stdout.split("POS")[1].split("E0")[0].strip()))
    assert np.linalg.norm(pos - chain[int(np.argmax(energies))].positions[-1]) < 0.1


def test_saddle_bad_inputs():
    assert "direction = None" in tasks.template("saddle", {})
    for bad in ({"direction": "a"}, {"direction": "[[1, 2]]"}, {"direction": "[[-1, 0, 0, 0]]"}, {"trust": 0}, {"steps": 0}):
        with pytest.raises(ValueError):
            tasks.template("saddle", bad)


def test_cell_relax_treats_the_vacuum_box_as_periodic(tmp_path):
    code = tasks.template("relax", {"cell": True, "steps": 3})
    assert 'cell.rank == 3 and atoms.cell.volume > 0, "cell relaxation needs a cell: add vacuum"' in code
    assert "atoms.pbc = True" in code
    ast.parse(code)
    assert "cell relaxation" not in tasks.template("relax", {"cell": False})
    from ase.build import molecule
    mol = molecule("H2O", vacuum=6.0)
    mol.pbc = False
    path = tmp_path / "run.py"
    path.write_text(tasks.export_script(code, "py", None, structures=[extxyz(mol)]) + "\nprint('PBC', atoms.pbc.tolist(), atoms.cell.lengths().tolist())\n")
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "PBC [True, True, True]" in r.stdout
    bare = molecule("H2O")
    bare.cell = None
    path.write_text(tasks.export_script(code, "py", None, structures=[extxyz(bare)]))
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode != 0 and "add vacuum" in r.stderr


def test_adsorption_script_runs_standalone(tmp_path):
    import numpy as np
    from ase.build import add_adsorbate, fcc111, molecule
    slab = fcc111("Cu", (2, 2, 2), vacuum=6.0)
    co = molecule("CO")
    co.set_array("molecule", np.ones(2, bool))
    add_adsorbate(slab, co, 2.0, "ontop")
    path = tmp_path / "run.py"
    path.write_text(tasks.export_script(tasks.template("adsorption", {"steps": 100}), "py", None, structures=[extxyz(slab)]))
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "E_ads = " in r.stdout and "not converged" not in r.stdout


@pytest.mark.parametrize("ensemble", ["nve", "bussi", "nvt", "langevin"])
def test_md_positions_are_never_wrapped(ensemble):
    """The MSD reads the recorded positions as they are: every ensemble it is offered for has to leave them unwrapped."""
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.set_velocities([[-1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0], [1.0, 0, 0]])     # atoms 0, 2 start on the x = 0 face
    code = tasks.template("md", {"ensemble": ensemble, "thermalize": False, "steps": 5, "temperature": 300})
    exec(code, {"atoms": atoms, "calc": EMT(), "emit": lambda *a, **k: None, "recorder": lambda *a: (lambda: None, 1)})
    assert atoms.positions[:, 0].min() < -0.1
