"""Drives harness.html in headless Chrome: python docs/assets/playground/test/run_tests.py [--engine]."""
import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[4]
PORT = 8817
timings = {}


def ev(page, js):
    return page.evaluate(js)


def call(page, typ, payload="{}", timeout=300000):
    return page.evaluate(f"call({json.dumps(typ)}, {payload}).then(r => r)")


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name, detail)
    if not ok:
        check.failed.append(name)


check.failed = []


def main():
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "-d", str(ROOT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome")
            ctx = b.new_context()
            page = ctx.new_page()
            sizes = {}
            page.on("response", lambda r: sizes.__setitem__(r.url, int(r.headers.get("content-length", 0) or 0)))
            page.set_default_timeout(600000)
            page.on("pageerror", lambda e: print("PAGEERROR", e))
            page.on("console", lambda m: print("CONSOLE", m.text) if m.type == "error" else None)
            page.goto(f"http://localhost:{PORT}/docs/assets/playground/test/harness.html")
            t = time.time()
            r = call(page, "init", "{base: new URL('../', location.href).href}")
            timings["boot_total_s"] = time.time() - t
            check("init", r["ok"], r.get("error", ""))
            st = ev(page, "log.status.map(s => [Math.round(s[0]), s[1]])")
            timings["stages_ms"] = st
            check("demo mode", r["value"]["demo"])
            r = call(page, "models")
            check("models", len(r["value"]["models"]) >= 1)
            r = call(page, "set_model", "{name: 'EMT'}")
            check("set_model", r["ok"], r.get("error", ""))

            def build(spec):
                return call(page, "structure", f"{{source: 'build', spec: {json.dumps(spec)}}}")

            r = build({"kind": "bulk", "args": {"name": "Cu", "cubic": True, "repeat": [2, 2, 2]}, "ops": [{"op": "rattle", "stdev": 0.05, "seed": 1}]})
            check("structure build Cu32", r["ok"] and r["value"]["n"] == 32 and r["value"]["supported"], str(r.get("value")))
            check("frame sent", ev(page, "log.frames") >= 1)

            def run_task(task, params="{}", code=None, name=None):
                ev(page, "reset()")
                if code is None:
                    code = call(page, "template", f"{{task: '{task}', params: {params}}}")["value"]
                t = time.time()
                res = call(page, "run", f"{{code: {json.dumps(code)}}}")
                return res, time.time() - t, code

            res, dt, _ = run_task("single")
            check("single", res["ok"], str(res) + " " + str(ev(page, "log.logs")))
            res, dt, _ = run_task("relax", "{optimizer:'BFGS', fmax:0.05, steps:100}")
            check("relax", res["ok"] and ev(page, "log.frames") > 1, f"{dt:.1f}s frames={ev(page, 'log.frames')} {res.get('error','')}")
            res, dt, _ = run_task("relax", "{optimizer:'FIRE', cell:true, steps:30}")
            check("relax FIRE cell filter", res["ok"], res.get("error", ""))
            res, dt, _ = run_task("md", "{ensemble:'langevin', steps:200, every:5}")
            n = len(ev(page, "log.series.epot ? log.series.epot.x : []"))
            check("md 200 steps langevin", res["ok"] and n >= 30, f"{dt:.2f}s epot points {n} {res.get('error','')}")
            timings["md200_32_s"] = dt
            for ens in ("nve", "bussi", "nvt"):
                res, dt, _ = run_task("md", f"{{ensemble:'{ens}', steps:20, every:5}}")
                check("md " + ens, res["ok"], res.get("error", ""))
            res, dt, _ = run_task("vibrations", "{}")
            check("vibrations", res["ok"], f"{dt:.1f}s {res.get('error','')} {ev(page, 'log.logs.slice(-3)')}")
            res, dt, _ = run_task("eos", "{points:7}")
            check("eos", res["ok"] and any("B =" in s for s in ev(page, "log.logs")), f"{res.get('error','')} {ev(page, 'log.logs.slice(-2)')}")

            # NEB: Cu vacancy hop, template with the final structure as second structure
            import itertools
            basis = [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]
            full = [[3.61 * (c[k] + b[k]) for k in range(3)] for c in itertools.product(range(2), repeat=3) for b in basis]
            ini, fin = full[1:], [full[0]] + full[2:]

            def atoms_spec(pos):
                return json.dumps({"kind": "atoms", "args": {"symbols": ["Cu"] * len(pos), "positions": pos, "cell": [7.22] * 3, "pbc": True}})

            r = call(page, "structure", f"{{source: 'build', spec: {atoms_spec(ini)}}}")
            r2 = call(page, "structure", f"{{source: 'build', spec: {atoms_spec(fin)}, role: 'final'}}")
            check("neb structures", r["ok"] and r2["ok"], str(r2.get("error", "")))
            ev(page, "reset()")
            res, dt, code = run_task("neb", "{n_images:3, steps:30, fmax:0.1}")
            band = ev(page, "log.series.neb ? log.series.neb.y.length : 0")
            check("neb template", res["ok"] and band == 5, f"{dt:.1f}s band points {band} {res.get('error','')} {ev(page, 'log.logs.slice(-2)')}")

            # stop in the middle of MD
            build({"kind": "bulk", "args": {"name": "Cu", "cubic": True, "repeat": [3, 3, 3]}})
            code = call(page, "template", "{task:'md', params:{ensemble:'langevin', steps:100000, every:50}}")["value"]
            ev(page, "reset()")
            t = time.time()
            page.evaluate(f"void (window.pr = call('run', {{code: {json.dumps(code)}}}))")
            time.sleep(2.5)
            n_before = len(ev(page, "log.series.epot ? log.series.epot.x : []"))
            t_stop = time.time()
            call(page, "stop", "{}")
            res = page.evaluate("window.pr")
            check("stop mid-MD", res["ok"] and res["value"].get("stopped"), f"stopped {time.time()-t_stop:.2f}s after request, {n_before} points before; {res}")
            call(page, "structure", "{source:'reset'}")

            # syntax error / runtime error
            res, _, _ = run_task(None, code="for i in range(3)\n    print(i)\n")
            check("syntax error reported", (not res["ok"]) and "SyntaxError" in res["error"] and "line 1" in res["error"], res.get("error", ""))
            res, _, _ = run_task(None, code="x = 1\nprint(undefined_name)\n")
            check("runtime error reported", (not res["ok"]) and "NameError" in res["error"] and "line 2" in res["error"], res.get("error", ""))
            res, _, _ = run_task(None, code="print('still alive')")
            check("worker alive after errors", res["ok"])

            # export
            build({"kind": "molecule", "args": {"name": "H2O", "vacuum": 4.0}})
            run_task("relax", "{optimizer:'LBFGS', steps:10}")
            for fmt in ("extxyz", "xyz", "traj", "poscar"):
                r = call(page, "export", f"{{format: '{fmt}'}}")
                n = len(r["value"]) if r["ok"] else r.get("error")
                check("export " + fmt, r["ok"] and n > 50, str(n))

            # upload
            extxyz = ('2\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3 pbc="T T T"\nH 0 0 0\nH 0 0 0.8\n')
            cif = """data_x
_cell_length_a 3.61
_cell_length_b 3.61
_cell_length_c 3.61
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 Cu 0 0 0
Cu2 Cu 0.5 0.5 0
Cu3 Cu 0.5 0 0.5
Cu4 Cu 0 0.5 0.5
"""
            poscar = "Cu\n1.0\n3.61 0 0\n0 3.61 0\n0 0 3.61\nCu\n4\nDirect\n0 0 0\n0.5 0.5 0\n0.5 0 0.5\n0 0.5 0.5\n"
            for name, text, n in (("a.extxyz", extxyz, 2), ("b.cif", cif, 4), ("POSCAR", poscar, 4), ("c.CONTCAR", poscar, 4)):
                r = call(page, "structure", f"{{source:'file', name:{json.dumps(name)}, text:{json.dumps(text)}}}")
                check("upload " + name, r["ok"] and r["value"]["n"] == n, str(r.get("value") or r.get("error")))
            r = call(page, "structure", "{source:'file', name:'bad.cif', text:'nonsense'}")
            check("upload garbage reports error", not r["ok"], r.get("error", ""))

            # per-step overhead
            for n_rep, label in (((2, 2, 2), "32"), ((4, 4, 2), "128")):
                build({"kind": "bulk", "args": {"name": "Cu", "cubic": True, "repeat": list(n_rep)}})
                code = ("import numpy as np, time\nfrom ase import units\nfrom ase.md.verlet import VelocityVerlet\n"
                        "from ase.md.velocitydistribution import MaxwellBoltzmannDistribution\n"
                        "rng = np.random.default_rng()\natoms.calc = calc\nMaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=rng)\n"
                        "atoms.get_forces()\nt = time.perf_counter()\ndyn = VelocityVerlet(atoms, 2 * units.fs)\n"
                        "for _ in dyn.irun(100):\n    pass\ndt = (time.perf_counter() - t) / 100\n"
                        "t = time.perf_counter()\nfor _ in range(100):\n    atoms.rattle(1e-4); atoms.get_forces()\n"
                        "dc = (time.perf_counter() - t) / 100\n"
                        "t = time.perf_counter()\nfor _ in range(100):\n    emit(atoms, store=True)\nde = (time.perf_counter() - t) / 100\n"
                        "print(f'RESULT step {dt*1e3:.3f} ms, calc only {dc*1e3:.3f} ms, emit {de*1e3:.3f} ms')\n")
                ev(page, "reset()")
                res = call(page, "run", f"{{code: {json.dumps(code)}}}")
                line = [s for s in ev(page, "log.logs") if s.startswith("RESULT")]
                check(f"overhead {label} atoms", res["ok"] and line, (line or [res.get("error")])[0])
                timings[f"overhead_{label}"] = line[0] if line else None

            timings["download_bytes_by_host"] = {}
            for u, v in sizes.items():
                h = u.split("/")[2]
                timings["download_bytes_by_host"][h] = timings["download_bytes_by_host"].get(h, 0) + v
            timings["big_files"] = sorted(((v, u.split("/")[-1]) for u, v in sizes.items() if v > 100000), reverse=True)[:12]
            print(json.dumps(timings, indent=1, default=str))
            b.close()
    finally:
        srv.terminate()
    print("FAILED:", check.failed)
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main())
