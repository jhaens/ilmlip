"""WebGPU path QA for the Try-it page in headless Chrome with a software adapter (SwiftShader).

python docs/assets/playground/test/gpu_qa.py [section ...]
sections: parity md fallback calib leak conc hash nojspi noadapter nl   (default: all but leak)
Every check prints PASS or FAIL with the measured numbers; the exit code is 1 if one failed. Software adapter
timings mean nothing. The worker runs in test mode (URL ?test=1): a debug message evaluates JavaScript in it.
"""
import functools
import http.server
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[4]
CHROME = "/usr/bin/google-chrome"
FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader"]
TOL = 1e-4
RESULTS = []

INIT = """
try { localStorage.setItem('pg-seen', '1'); } catch (e) {}
window.__msgs = []; window.__ws = []; window.__dbgN = 0;
const W = window.Worker;
window.Worker = function (u, o) {
  if (!/worker\\.js/.test(String(u))) return new W(u, o);
  const w = new W(String(u) + '?test=1', o);
  window.__ws.push(w);
  w.addEventListener('message', (e) => { const d = e.data; if (d && d.type && d.type !== 'frame' && d.type !== 'series' && d.type !== 'status') window.__msgs.push(d.type === 'log' ? {type: 'log', text: d.text} : d); });
  return w;
};
window.__dbg = (code, ms) => new Promise((res, rej) => {
  const w = window.__ws[window.__ws.length - 1], id = 1e6 + (++window.__dbgN);
  const h = (e) => { if (e.data && e.data.id === id) { w.removeEventListener('message', h); e.data.ok ? res(e.data.value) : rej(new Error(e.data.error)); } };
  w.addEventListener('message', h);
  w.postMessage({id, type: 'debug', code});
  setTimeout(() => rej(new Error('debug timeout')), ms || 60000);
});
"""

HEAP = "(self.pgModules.st || self.pgModules.mt).HEAPU8.length / 1048576"
INSTR = """(() => {
  if (self.pgInstr) return 'again';
  self.pgInstr = 1; self.pgRuns = 0; self.pgHook = {}; self.pgLive = new Set(); self.pgMade = 0;
  const P = self.IlmlipGpu.Readout.prototype, run = P.run;
  P.run = function (...a) { self.pgRuns++; return self.pgHook.run ? self.pgHook.run.call(this, run, a) : run.apply(this, a); };
  const cb = GPUDevice.prototype.createBuffer;
  GPUDevice.prototype.createBuffer = function (d) { const b = cb.call(this, d); self.pgLive.add(b); self.pgMade++; return b; };
  const bd = GPUBuffer.prototype.destroy;
  GPUBuffer.prototype.destroy = function () { self.pgLive.delete(this); return bd.call(this); };
  const dd = GPUDevice.prototype.destroy;
  GPUDevice.prototype.destroy = function () { self.pgLive.clear(); return dd.call(this); };
  self.pgNow = performance.now.bind(performance);
  return 'ok';
})()"""

HEAD = "import json, js, numpy as np\nfrom ase import Atoms, units\nfrom ase.build import bulk, molecule\n"
SAVE = "js.pgOut = json.dumps(r)\njs.pgDone = 1\n"


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    return ok


class Session:
    def __init__(self, pw, base, hash="", args=FLAGS, boot=300, prelude=""):
        self.b = pw.chromium.launch(executable_path=CHROME, args=args)
        self.ctx = self.b.new_context(viewport={"width": 1280, "height": 800})
        self.ctx.add_init_script(INIT)
        if prelude:      # runs first in the worker: lets a test take a feature away, as a browser without it would
            def patch(route):
                r = route.fetch()
                route.fulfill(response=r, body=prelude + r.text())
            self.ctx.route(re.compile(r"/worker\.js"), patch)
        self.page = self.ctx.new_page()
        self.page.set_default_timeout(boot * 1000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append("pageerror: " + str(e)))
        self.page.on("console", lambda m: self.errors.append("console: " + m.text[:200]) if m.type == "error" and "WebGL" not in m.text and "GPU stall" not in m.text else None)
        self.page.on("dialog", lambda d: (self.errors.append("dialog: " + d.message), d.dismiss()))
        self.base = base
        self.page.goto(f"{base}/playground.html#{hash}")
        self.page.wait_for_function("!document.getElementById('run').disabled")
        self.gpu_box = not self.page.is_hidden("#compute-box")
        if self.gpu_box:
            self.dbg(INSTR)

    def close(self):
        self.ctx.close()
        self.b.close()

    def dbg(self, code, ms=60000):
        v = self.page.evaluate("([c, ms]) => window.__dbg(c, ms)", [code, ms])
        return json.loads(v) if v is not None else None

    def out(self):
        return json.loads(self.dbg("self.pgOut"))

    def msgs(self, kind=None):
        m = self.page.evaluate("window.__msgs")
        return [x for x in m if kind is None or x["type"] == kind]

    def notes(self):
        return [m["note"] for m in self.msgs("compute")]

    def note(self):
        return self.page.inner_text("#gpu-note")

    def model(self, name):
        self.page.select_option("#model", name)
        self.page.wait_for_function(f"document.getElementById('model').value === '{name}' && !document.getElementById('model').disabled")

    def compute(self, mode):
        self.page.select_option("#compute", mode)
        self.page.wait_for_function(f"document.getElementById('compute').value === '{mode}'")
        for _ in range(150):
            if self.dbg("self.pgGpu.on") == (mode == "gpu"):
                return
            time.sleep(0.2)
        raise RuntimeError("compute mode did not switch to " + mode)

    def start(self, code):
        self.dbg("self.pgDone = 0; self.pgOut = null")
        self.page.evaluate("window.__msgs.length = 0")
        self.page.get_by_role("tab", name="Code").click()
        self.page.select_option("#task", "single")
        self.page.fill("#code", code)
        self.page.click("#run")

    def wait_done(self, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.page.is_hidden("#error"):
                raise RuntimeError("page error: " + self.page.inner_text("#error")[:400])
            if self.dbg("self.pgDone") == 1 and not self.page.evaluate("document.getElementById('run').disabled"):
                return
            time.sleep(0.3)
        raise TimeoutError("run did not finish")

    def run(self, code, timeout=600):
        self.start(code)
        self.wait_done(timeout)
        return self.out()


def serve():
    out = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(ROOT / "docs/build_site.py"), "--out", str(out)], check=True, capture_output=True)
    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}), directory=str(out))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def rel(a, b, floor=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), floor, 1e-12))


# ---------------------------------------------------------------------------------------------- parity

def single(build, stress=True, rattle=0.03):
    return HEAD + build + f"""
if {rattle}:
    atoms.rattle({rattle}, seed=3)
atoms.calc = make_calc()
r = dict(E=float(atoms.get_potential_energy()), F=atoms.get_forces().tolist(), n=len(atoms))
if {stress} and atoms.cell.rank == 3 and atoms.pbc.all():
    r['S'] = atoms.get_stress().tolist()
""" + SAVE


SPECIES_GRID = """
sp = make_calc().species
from ase.data import chemical_symbols
k = int(np.ceil(len(sp) ** (1 / 3)))
pos = [(2.6 * (i % k), 2.6 * ((i // k) % k), 2.6 * (i // (k * k))) for i in range(len(sp))]
atoms = Atoms([chemical_symbols[z] for z in sp], positions=pos, cell=[2.6 * k] * 3, pbc=True)
"""

CASES = [
    # label, models, build code, stress
    ("1 atom, no neighbours", ["XS"], "atoms = Atoms('Cu', positions=[[0, 0, 0]])", False, 0),
    ("2 atoms far apart (zero neighbours)", ["XS"], "atoms = Atoms('Cu2', positions=[[0, 0, 0], [0, 0, 30.0]])", False, 0),
    ("2 atoms bonded", ["XS", "S"], "atoms = Atoms('Cu2', positions=[[0, 0, 0], [0, 0, 2.5]])", False, 0.02),
    ("1 atom periodic", ["XS"], "atoms = bulk('Cu', 'fcc', a=3.61)", True, 0.02),
    ("9 atoms ethanol", ["XS", "S", "OMOL-S"], "atoms = molecule('CH3CH2OH')", False, 0.03),
    ("64 atoms Si pbc", ["XS", "S"], "atoms = bulk('Si', 'diamond', a=5.43, cubic=True).repeat((2, 2, 2))", True, 0.05),
    ("slab pbc TTF", ["S"], "from ase.build import fcc111\natoms = fcc111('Cu', (3, 3, 3), vacuum=7.0)\natoms.pbc = [1, 1, 0]", False, 0.03),
    ("cluster + far atom", ["S"], "from ase.cluster import Icosahedron\natoms = Icosahedron('Cu', 3)\natoms.append(__import__('ase').Atom('Cu', (0, 0, 25)))", False, 0.03),
    ("all species of the model", ["XS", "S", "M", "L", "XL"], SPECIES_GRID, True, 0),
    ("256 atoms Cu", ["XS", "S"], "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((4, 4, 4))", True, 0.05),
    ("513 atoms Cu", ["XS"], "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((4, 4, 8))\natoms.append(__import__('ase').Atom('Cu', (3.61 / 2, 3.61 / 2, 3.61 / 2)))", True, 0.05),
    ("1100 atoms Cu", ["XS"], "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((5, 5, 11))", True, 0.05),
    ("1100 atoms Cu", ["S"], "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((5, 5, 11))", True, 0.05),
    ("M/L ethanol", ["M", "L", "XL"], "atoms = molecule('CH3CH2OH')", False, 0.03),
    ("M/L 256 atoms Cu", ["M", "L"], "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((4, 4, 4))", True, 0.05),
]
MODEL = {"XS": "OAM-XS-omat", "S": "OAM-S-omat", "M": "OAM-M-omat", "L": "OAM-L-omat", "XL": "OAM-XL-omat", "OMOL-S": "OMOL-S"}


def section_parity(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP parity: no WebGPU adapter")
        return
    print("\ncase                                  model         n  E rel     F rel     S rel   GPU steps")
    for label, models, build, stress, rattle in CASES:
        for m in models:
            name = MODEL[m]
            try:
                s.model(name)
            except Exception as e:
                check(f"parity {label} {name}", False, "model not selectable: " + str(e)[:80])
                continue
            res = {}
            try:
                for mode in ("cpu", "gpu"):
                    s.compute(mode)
                    r0 = s.dbg("self.pgRuns")
                    res[mode] = s.run(single(build, stress, rattle))
                    res[mode + "_runs"] = s.dbg("self.pgRuns") - r0
                    res[mode + "_note"] = s.note()
            except Exception as e:
                msg = str(e)[:160].replace("\n", " ")
                # an expected refusal (the same on both paths) is not a GPU bug
                check(f"parity {label} {name}", "cpu" in res and False, "error: " + msg)
                s.page.evaluate("document.getElementById('error').hidden = true")
                if s.page.evaluate("document.getElementById('run').disabled"):
                    time.sleep(3)
                continue
            a, g = res["cpu"], res["gpu"]
            dE = abs(a["E"] - g["E"]) / max(abs(a["E"]), 1e-12)
            dF = rel(g["F"], a["F"], 0.05)
            dS = rel(g["S"], a["S"], 1e-2) if "S" in a else float("nan")
            used = res["gpu_runs"] > 0 and res["gpu_note"].startswith("GPU readout")
            ok = used and res["cpu_runs"] == 0 and dE < TOL and dF < TOL and (dS != dS or dS < TOL) and np.isfinite(a["E"])
            check(f"parity {label} [{name}]", ok,
                  f"n={a['n']} dE={dE:.1e} dF={dF:.1e} dS={dS:.1e} gpu_steps={res['gpu_runs']} Eabs={a['E']:.4f}"
                  + ("" if used else f" NOT ON GPU ({res['gpu_note'][:60]})"))
    check("parity: no page errors, no unhandled rejection in the worker", not s.errors and s.dbg("self.pgUnhandled") == [], str(s.errors[:2]))
    s.close()


# ---------------------------------------------------------------------------------------------- md

MD = HEAD + """
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
{build}
atoms.rattle(0.05, seed=2)
atoms.calc = make_calc()
MaxwellBoltzmannDistribution(atoms, temperature_K=400, rng=np.random.default_rng(7))
dyn = VelocityVerlet(atoms, {dt} * units.fs)
E, X = [atoms.get_total_energy()], [atoms.positions.copy().tolist()]
for i in range({n}):
    dyn.run(1)
    E.append(atoms.get_total_energy())
    if i < 30: X.append(atoms.positions.copy().tolist())
r = dict(E=E, X=X, T=atoms.get_temperature(), n=len(atoms))
""" + SAVE


def section_md(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP md: no WebGPU adapter")
        return
    cases = [("OAM-XS-omat", "Cu32 NVE 400 K", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))", 200, 2.0),
             ("OAM-S-omat", "Si64 NVE 400 K", "atoms = bulk('Si', 'diamond', a=5.43, cubic=True).repeat((2, 2, 2))", 200, 1.0),
             ("OMOL-S", "ethanol NVE 400 K", "atoms = molecule('CH3CH2OH')", 200, 0.5)]
    for name, label, build, n, dt in cases:
        s.model(name)
        res = {}
        for mode in ("cpu", "gpu"):
            s.compute(mode)
            t0 = time.time()
            res[mode] = s.run(MD.format(build=build, n=n, dt=dt), 1800)
            res[mode + "_s"] = time.time() - t0
        c, g = res["cpu"], res["gpu"]
        Ec, Eg = np.array(c["E"]), np.array(g["E"])
        dx10 = np.abs(np.array(c["X"][:11]) - np.array(g["X"][:11])).max()
        dx30 = np.abs(np.array(c["X"]) - np.array(g["X"])).max()
        drift = lambda E: float(E.std() / c["n"] * 1000)
        mean = float(np.abs(Ec.mean() - Eg.mean()) / c["n"] * 1000)
        print(f"  {label}: etot std cpu {drift(Ec):.3f} gpu {drift(Eg):.3f} meV/atom, mean |dEtot| {mean:.3f} meV/atom, "
              f"max |dx| first 10 steps {dx10:.1e} A, first 30 steps {dx30:.1e} A, T cpu {c['T']:.0f} K gpu {g['T']:.0f} K, wall {res['cpu_s']:.0f}/{res['gpu_s']:.0f} s")
        check(f"md {label}: GPU energy conserved like the CPU", drift(Eg) < max(2 * drift(Ec), 0.05) and mean < 0.05,
              f"std {drift(Eg):.3f} vs {drift(Ec):.3f} meV/atom")
        check(f"md {label}: trajectories agree over the first steps", dx10 < 1e-4, f"max dx {dx10:.1e} A over 10 steps (chaos grows later: {dx30:.1e} over 30)")
        check(f"md {label}: final temperature statistically alike", abs(c["T"] - g["T"]) < 0.5 * max(c["T"], 50), f"{c['T']:.0f} vs {g['T']:.0f} K")
    check("md: no page errors", not s.errors, str(s.errors[:2]))
    s.close()


# ---------------------------------------------------------------------------------------------- fallback

LOOP = HEAD + """
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat({rep})
atoms.rattle(0.05, seed=1)
atoms.calc = make_calc()
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(1))
dyn = VelocityVerlet(atoms, 1 * units.fs)
E = []
for i in range({n}):
    dyn.run(1)
    E.append(atoms.get_total_energy())
    {extra}
r = dict(E=E)
""" + SAVE


def loop(n=30, extra="pass", rep="(2, 2, 2)"):
    return LOOP.format(n=n, extra=extra, rep=rep)


LOOPI = HEAD + """
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))
atoms.rattle(0.05, seed=1)
atoms.calc = make_calc()
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(1))
dyn = VelocityVerlet(atoms, 1 * units.fs)
E = []
for _ in dyn.irun({n}):
    E.append(atoms.get_total_energy())
r = dict(E=E)
""" + SAVE


def loopi(n):
    return LOOPI.format(n=n)


def clean(s):
    s.dbg("self.pgHook = {}; delete self.pgSkew; 0")
    s.page.evaluate("document.getElementById('error').hidden = true")


def section_fallback(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP fallback: no WebGPU adapter")
        return
    s.model("OAM-XS-omat")
    s.compute("cpu")
    ref = np.array(s.run(loop(60))["E"])

    def scenario(name, hook, note_re, n=30, mid=None, gpu_off=True, at_runs=0, rep=None):
        """hook: JS run before the script; mid: JS run once pgRuns > at_runs (during the run)."""
        ref_ = ref
        if rep:
            s.compute("cpu")
            ref_ = np.array(s.run(loop(n, rep=rep))["E"])
        s.compute("gpu")
        clean(s)
        s.dbg("self.pgRuns = 0")
        if hook:
            s.dbg(hook)
        s.start(loop(n, rep=rep or '(2, 2, 2)'))
        if mid:
            t0 = time.time()
            while s.dbg("self.pgRuns") <= at_runs and time.time() - t0 < 300:
                time.sleep(0.05)
            s.dbg(mid)
        try:
            s.wait_done(600)
            done = True
        except Exception as e:
            done = False
            print("   ", e)
        E = np.array(s.out()["E"]) if done else None
        notes = s.notes()
        still_on = s.dbg("self.pgGpu.on")
        un = s.dbg("self.pgUnhandled")
        okE = E is not None and len(E) == n and np.abs(E - ref_[:n]).max() / abs(ref_[0]) < 1e-4
        ok = done and okE and any(re.search(note_re, x) for x in notes) and (still_on is False if gpu_off else True) and not un and not s.errors
        check(f"fallback: {name}", ok, f"done={done} energies_match_cpu={okE} gpu_on_after={still_on} note={[x for x in notes if re.search(note_re, x)][:1] or notes[-1:]} unhandled={un} errors={s.errors[:1]}")
        s.errors.clear()
        clean(s)
    
    scenario("lost device mid-run (device.destroy)", None, r"GPU lost", n=60, mid="self.pgGpu.dev.destroy(); 0", at_runs=4)
    scenario("error thrown in Readout.run at the first step", "self.pgHook.run = () => { throw new Error('boom first'); }; 0", r"GPU failed \(boom first\)")
    scenario("error thrown in Readout.run mid-run", None, r"GPU failed \(boom mid\)", n=40,
             mid="self.pgHook.run = () => Promise.reject(new Error('boom mid')); 0", at_runs=5)
    scenario("mapAsync rejects", "GPUBuffer.prototype.__map = GPUBuffer.prototype.__map || GPUBuffer.prototype.mapAsync; GPUBuffer.prototype.mapAsync = () => Promise.reject(new Error('map failed')); 0", r"GPU failed \(map failed\)")
    s.dbg("GPUBuffer.prototype.mapAsync = GPUBuffer.prototype.__map; 0")
    scenario("GPU result disagrees with the CPU at calibration",
             "self.pgHook.run = async function (run, a) { const r = await run.apply(this, a); r.gx[3] += 5 * (Math.abs(r.gx[3]) + 1); return r; }; 0",
             r"GPU failed \(GPU result differs from the CPU\)")
    scenario("GPU returns NaN at calibration",
             "self.pgHook.run = async function (run, a) { const r = await run.apply(this, a); r.hs[0] = NaN; return r; }; 0",
             r"GPU failed \(GPU returned non-finite")
    scenario("GPU returns NaN energy only in the gradient (forces NaN)",
             "self.pgHook.run = async function (run, a) { const r = await run.apply(this, a); r.gx.fill(NaN); return r; }; 0",
             r"GPU failed")
    scenario("GPU returns NaN mid-run", None, r"GPU failed \(GPU returned non-finite", n=40,
             mid="self.pgHook.run = async function (run, a) { const r = await run.apply(this, a); r.hs[1] = Infinity; return r; }; 0", at_runs=5)
    scenario("GPU step hangs (mapAsync never settles), watchdog", "self.pgGpu.timeoutMs = 1500; 0", r"GPU failed \(GPU step timed out", n=20,
             mid="self.pgHook.run = () => new Promise(() => {}); 0", at_runs=4)
    s.dbg("self.pgGpu.timeoutMs = 20000; 0")
    scenario("requestDevice rejects", "self.pgGpu.dev && self.pgGpu.dev.destroy(); self.pgGpu.dev = null; GPUAdapter.prototype.__rd = GPUAdapter.prototype.requestDevice; GPUAdapter.prototype.requestDevice = () => Promise.reject(new Error('no device')); 0", r"GPU failed \(no device\)")
    s.dbg("GPUAdapter.prototype.requestDevice = GPUAdapter.prototype.__rd; 0")
    scenario("no JSPI (can_run_sync stubbed false)",
             "self.pgPy.runPython('import pyodide.ffi as f\\nf._orig = getattr(f, \"_orig\", f.can_run_sync)\\nf.can_run_sync = lambda: False'); 0",
             r"no JSPI")
    s.dbg("self.pgPy.runPython('import pyodide.ffi as f\\nf.can_run_sync = f._orig'); 0")
    # readout too large: limits shrunk for the device the worker asks for
    limit = lambda v: ("self.pgGpu.dev && self.pgGpu.dev.destroy(); self.pgGpu.dev = null; GPUAdapter.prototype.__rd = GPUAdapter.prototype.__rd || GPUAdapter.prototype.requestDevice;"
                       "GPUAdapter.prototype.requestDevice = async function (o) { const d = await GPUAdapter.prototype.__rd.call(this, o); const l = {}; for (const k in d.limits) l[k] = d.limits[k]; l.maxStorageBufferBindingSize = %d;"
                       "Object.defineProperty(d, 'limits', {value: l}); return d; }; 0" % v)
    scenario("weights exceed the binding limit", limit(1000), r"GPU failed \(model readout too large")
    scenario("activations of 1100 atoms exceed the binding limit (weights fit)", limit(400000), r"GPU failed \(readout too large", n=3, rep="(5, 5, 11)")
    s.dbg("GPUAdapter.prototype.requestDevice = GPUAdapter.prototype.__rd; 0")

    # the page after all that: back to the CPU, GPU again, consistent
    s.compute("cpu")
    r1 = np.array(s.run(loop(10))["E"])
    s.compute("gpu")
    r0 = s.dbg("self.pgRuns")
    r2 = np.array(s.run(loop(10))["E"])
    runs = s.dbg("self.pgRuns") - r0
    check("fallback: GPU works again after all failures (new device)", runs > 0 and np.abs(r2 - r1).max() / abs(r1[0]) < 1e-4, f"gpu_steps={runs} dE={np.abs(r2 - r1).max():.1e}")
    check("fallback: no unhandled rejection / page error in total", not s.errors and s.dbg("self.pgUnhandled") == [], str(s.errors[:2]))
    s.close()


# ---------------------------------------------------------------------------------------------- calibration

def section_calib(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 1})))
    if not s.gpu_box:
        print("SKIP calib: no WebGPU adapter")
        return
    s.model("OAM-XS-omat")
    s.compute("gpu")

    def runs():
        return s.dbg("self.pgRuns")

    r0 = runs()
    ref = np.array(s.run(loopi(70))["E"])
    r1 = runs()
    note = s.note()
    check("calib: real steps timed, the slow software adapter loses: CPU", "Using the CPU" in note and s.dbg("self.pgGpu.use") is False, f"note={note!r}")
    check("calib: probe costs a few GPU steps", 10 <= r1 - r0 <= 40, f"{r1 - r0} GPU readout calls")
    r = np.array(s.run(loopi(70))["E"])
    check("calib: choice cached for the same model and atom count (no new GPU step)", runs() == r1 and np.abs(r - ref).max() < 1e-6 * abs(ref[0]), f"extra gpu steps={runs() - r1}")
    s.run(HEAD + "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True)\natoms.calc = make_calc()\nr = dict(E=atoms.get_potential_energy())\n" + SAVE)
    check("calib: a new atom count plans again; a short run uses the prior without GPU steps", runs() == r1 and "short run" in s.note(), f"gpu steps {r1} -> {runs()} note={s.note()!r}")
    key = s.dbg("self.pgGpu.key")
    s.model("OAM-S-omat")
    s.page.wait_for_timeout(500)
    check("calib: model change clears the cached choice and destroys the readout", s.dbg("self.pgGpu.key") == "" and s.dbg("self.pgGpu.ro") is None, f"key before: {key!r}")
    s.model("OAM-XS-omat")
    s.compute("cpu")
    s.compute("gpu")
    s.dbg("self.pgGpu.tick = undefined; performance.now = () => Math.floor(self.pgNow() / 100) * 100; 0")
    s.run(loopi(70))
    n = s.note()
    s.dbg("performance.now = self.pgNow; 0")
    check("calib: timer 100 ms too coarse: CPU with an explanation", s.dbg("self.pgGpu.use") is False and "too coarse" in n, f"note={n!r}")
    # synthetic timings: GPU steps are padded to G ms and CPU steps to cpu ms, so the load on this machine does not matter
    G = 400

    def fake(gpu_ms=0, cpu_ms=0, first=0, floor=0, late=0):
        s.dbg("self.pgN = 0; self.pgPad = %g; 0" % gpu_ms)
        s.dbg("self.pgHook.run = async function (run, a) { const t = self.pgNow(); const r = await run.apply(this, a); const w = (self.pgN >= %d && %d ? %d : self.pgPad) - (self.pgNow() - t) + (self.pgN++ === 0 ? %g : 0); if (w > 0) await new Promise((x) => setTimeout(x, w)); return r; }; 0" % (late, late, late and 2.2 * gpu_ms, first))
        if cpu_ms:
            s.dbg("self.pgSlow = self.engine.compute; { const c = self.engine.compute.bind(self.engine); self.engine.compute = (i) => { const t = self.pgNow(); const r = c(i); while (self.pgNow() - t < %g); return r; }; } 0" % cpu_ms)
        if floor:
            s.dbg("self.pgMap = GPUBuffer.prototype.mapAsync; GPUBuffer.prototype.mapAsync = function (...a) { return new Promise((x) => setTimeout(x, %g)).then(() => self.pgMap.apply(this, a)); }; 0" % floor)

    def undo():
        s.dbg("if (self.pgSlow) self.engine.compute = self.pgSlow; if (self.pgMap) GPUBuffer.prototype.mapAsync = self.pgMap; self.pgSlow = self.pgMap = null; self.pgHook = {}; 0")

    def pick(n=70):
        s.compute("cpu")
        s.compute("gpu")
        s.dbg("self.pgGpu.tick = undefined; 0")
        r0 = runs()
        s.run(loopi(n))
        return s.note(), s.dbg("self.pgGpu.use"), runs() - r0

    fake(G, 1.5 * G, first=300)
    note, use, _ = pick()
    undo()
    check("calib: GPU 1.5x faster but 300 ms slow on its first call: GPU", use is True and "GPU readout:" in note, f"note={note!r}")
    fake(1.5 * G, G)
    note, use, nruns = pick()
    undo()
    check("calib: GPU 1.5x slower: CPU, GPU only probed", use is False and "Using the CPU" in note and nruns <= 20, f"runs={nruns} note={note!r}")
    fake(0.95 * G, G)
    note, use, _ = pick()
    undo()
    check("calib: roughly equal (5 %): CPU (hysteresis)", use is False and "Using the CPU" in note, f"note={note!r}")
    fake(floor=100)
    note, use, nruns = pick()
    undo()
    check("calib: 100 ms read-back floor (Firefox): CPU at once, no GPU step", use is False and "reading back" in note and nruns == 0, f"runs={nruns} note={note!r}")
    fake(G, 1.5 * G)
    note, use, nruns = pick(30)
    undo()
    check("calib: run shorter than 60 steps: prior (small model: CPU), no GPU step", use is False and "short run" in note and nruns == 0, f"runs={nruns} note={note!r}")
    fake(G, 1.5 * G, late=20)
    note, use, _ = pick(100)
    undo()
    nsw = sum("while running" in x for x in s.notes())
    check("calib: GPU slows down after the probe: one switch to the CPU", use is False and nsw == 1, f"switches={nsw} note={note!r}")
    s.compute("cpu")
    s.compute("gpu")
    check("calib: no page errors", not s.errors and s.dbg("self.pgUnhandled") == [], str(s.errors[:2]))
    s.close()


# ---------------------------------------------------------------------------------------------- leaks

def section_leak(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP leak: no WebGPU adapter")
        return
    s.model("OAM-XS-omat")
    s.compute("gpu")
    n = 2000
    code = HEAD + f"""
atoms = bulk('Cu', 'fcc', a=3.61)
atoms.rattle(0.02, seed=1)
atoms.calc = make_calc()
for i in range({n}):
    atoms.positions[0, 0] += 1e-4 * (-1) ** i
    atoms.calc.calculate(atoms, ['energy', 'forces'], ['positions'])
r = dict(E=1.0)
""" + SAVE
    s.start(code)
    samples = []
    t0 = time.time()
    while time.time() - t0 < 3000:
        if s.dbg("self.pgDone") == 1:
            break
        samples.append((s.dbg("self.pgRuns"), s.dbg("self.pgLive.size"), s.dbg("self.pgMade"), s.dbg(HEAP)))
        time.sleep(15)
    s.wait_done(120)
    print("   (gpu steps, live buffers, buffers created, wasm heap MB):", samples[::max(1, len(samples) // 8)])
    live = [x[1] for x in samples]
    heap = [x[3] for x in samples]
    steps = s.dbg("self.pgRuns")
    check(f"leak: {n} forced GPU steps, live buffer count flat", steps >= n and len(set(live[2:])) <= 1, f"steps={steps} live={sorted(set(live))}")
    check("leak: buffers created flat after setup (no per-step creation)", len({x[2] for x in samples[2:]}) <= 1, f"created={sorted({x[2] for x in samples})}")
    check("leak: wasm heap flat", len(set(heap[2:])) <= 1, f"MB={sorted(set(heap))}")
    before = s.dbg("self.pgLive.size")
    s.model("OAM-S-omat")
    s.run(single("atoms = bulk('Cu', 'fcc', a=3.61)", False, 0.02))
    s.model("OAM-XS-omat")
    s.run(single("atoms = bulk('Cu', 'fcc', a=3.61)", False, 0.02))
    after = s.dbg("self.pgLive.size")
    check("leak: model switches destroy the old readout (live buffers back to the same count)", after == before, f"{before} -> {after}")
    s.compute("cpu")
    check("leak: Compute = CPU releases every GPU buffer", s.dbg("self.pgLive.size") == 0, f"live={s.dbg('self.pgLive.size')}")
    s.close()


# ---------------------------------------------------------------------------------------------- concurrency, stop, sessions

def section_conc(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP conc: no WebGPU adapter")
        return
    s.model("OAM-XS-omat")
    s.compute("gpu")
    # messages while a GPU step is suspended
    s.start(loop(60))
    t0 = time.time()
    while s.dbg("self.pgRuns") < 4 and time.time() - t0 < 300:
        time.sleep(0.05)
    out = s.page.evaluate("""async () => {
      const w = window.__ws[window.__ws.length - 1], res = [];
      const ask = (type, extra) => new Promise((ok) => { const id = 2e6 + res.length + Math.random();
        const h = (e) => { if (e.data && e.data.id === id) { w.removeEventListener('message', h); ok({type, ok: e.data.ok, error: e.data.error}); } };
        w.addEventListener('message', h); w.postMessage({id, type, ...extra}); });
      for (const [t, x] of [['set_compute', {mode: 'cpu'}], ['run', {code: 'print(1)'}], ['set_model', {name: 'OMOL-S'}], ['bogus', {}], ['models', {}]]) res.push(await ask(t, x));
      return res; }""")
    check("conc: messages during a suspended GPU step are rejected as busy", all((not r["ok"]) and "busy" in (r["error"] or "") for r in out[:3] + out[4:]) and not out[3]["ok"], str([(r["type"], r["error"]) for r in out]))
    s.wait_done(600)
    check("conc: the run itself finished, GPU still on", s.dbg("self.pgGpu.on") is True and len(s.out()["E"]) == 60, f"gpu.on={s.dbg('self.pgGpu.on')}")

    # Stop during a GPU run
    s.dbg("self.pgRuns = 0")
    s.start(HEAD + """
atoms = bulk('Cu', 'fcc', a=3.61, cubic=True)
atoms.rattle(0.02, seed=1)
atoms.calc = make_calc()
for i in range(100000):
    atoms.positions[0, 0] += 1e-4 * (-1) ** i
    e = atoms.get_potential_energy()
    if i % 5 == 0:
        emit(atoms)
""")
    t0 = time.time()
    while s.dbg("self.pgRuns") < 8 and time.time() - t0 < 300:
        time.sleep(0.1)
    w_before = s.page.evaluate("window.__ws.length")
    s.page.click("#stop")
    t0 = time.time()
    while s.page.evaluate("document.getElementById('run').disabled") and time.time() - t0 < 60:
        time.sleep(0.2)
    ended = not s.page.evaluate("document.getElementById('run').disabled")
    n1 = s.dbg("self.pgRuns")
    time.sleep(1.5)
    n2 = s.dbg("self.pgRuns")
    check("stop: a Stop during a GPU run ends it cleanly within 60 s, worker not replaced", ended and s.page.evaluate("window.__ws.length") == w_before and n1 == n2 and s.page.is_hidden("#error"),
          f"ended={ended} workers {w_before}->{s.page.evaluate('window.__ws.length')} steps {n1}->{n2} t={time.time() - t0:.1f}s")
    check("stop: GPU still selected and usable", s.dbg("self.pgGpu.on") is True, "")
    # two consecutive runs and CPU -> GPU -> CPU
    ref = None
    seq = []
    for mode in ("cpu", "gpu", "gpu", "cpu", "gpu"):
        s.compute(mode)
        r0 = s.dbg("self.pgRuns")
        E = np.array(s.run(loop(8))["E"])
        seq.append((mode, s.dbg("self.pgRuns") - r0, float(E[-1])))
        ref = E if ref is None else ref
        if np.abs(E - ref).max() / abs(ref[0]) > 1e-4:
            seq.append("MISMATCH")
    ok = all(x != "MISMATCH" for x in seq) and all((x[1] > 0) == (x[0] == "gpu") for x in seq if x != "MISMATCH")
    check("session: runs back to back, CPU -> GPU -> GPU -> CPU -> GPU, GPU steps only in GPU mode, energies agree", ok, str(seq))
    # model switch in GPU mode
    cs = []
    for name in ("OAM-S-omat", "OMOL-S", "OAM-XS-omat"):
        s.model(name)
        el = "Cu" if name != "OMOL-S" else "O"
        code = single(f"atoms = Atoms('{el}2', positions=[[0, 0, 0], [0, 0, 1.9]])", False, 0)
        s.compute("cpu")
        a = s.run(code)
        s.compute("gpu")
        r0 = s.dbg("self.pgRuns")
        g = s.run(code)
        cs.append((name, s.dbg("self.pgRuns") - r0, f"{abs(a['E'] - g['E']) / abs(a['E']):.1e}"))
    check("session: model switches in GPU mode rebuild the readout and agree with the CPU", all(c[1] > 0 and float(c[2]) < TOL for c in cs), str(cs))
    check("conc: no page errors, no unhandled rejection", not s.errors and s.dbg("self.pgUnhandled") == [], str(s.errors[:2]))
    s.close()


# ---------------------------------------------------------------------------------------------- hash

def section_hash(pw, base):
    cases = [(2, True, True), (1, True, False), (0, False, False), ("2", False, False), ("1; alert(1)", False, False), (2.5, False, False), (-1, False, False),
             (True, False, False), ([2], False, False), ({"a": 1}, False, False), (None, False, False), (1e9, False, False),
             ("<img src=x onerror=window.__pwned=1>", False, False)]
    s = None
    for g, gpu_on, forced in cases:
        s = Session(pw, base, quote(json.dumps({"g": g})))
        if not s.gpu_box:
            print("SKIP hash: no WebGPU adapter")
            s.close()
            return
        sel = s.page.evaluate("document.getElementById('compute').value")
        pw_ = s.page.evaluate("window.__pwned === undefined")
        forced_now = s.dbg("self.pgGpu.force")
        check(f"hash g={json.dumps(g)}", (sel == "gpu") == gpu_on and forced_now == forced and pw_ and not s.errors,
              f"select={sel} force={forced_now} errors={s.errors[:1]}")
        s.close()


# ---------------------------------------------------------------------------------------------- browsers without the pieces

def section_nojspi(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})), prelude="delete WebAssembly.Suspending; delete WebAssembly.promising;\n")
    if not s.gpu_box:
        print("SKIP nojspi: GPU box hidden")
        s.close()
        return
    s.model("OAM-XS-omat")
    s.compute("cpu")
    ref = np.array(s.run(loop(6))["E"])
    s.page.select_option("#compute", "gpu")
    s.page.wait_for_function("document.getElementById('gpu-note').textContent.includes('JSPI')")
    E = np.array(s.run(loop(6))["E"])
    check("nojspi: browser without JSPI (WebAssembly.Suspending removed), note shown at once, run completes on the CPU", "no JSPI" in s.note() and np.abs(E - ref).max() < 1e-6 * abs(ref[0]),
          f"note={s.note()!r} errors={s.errors[:1]}")
    s.close()


def section_noadapter(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})), ["--disable-gpu"])
    check("noadapter: no GPU flags: Compute selector hidden, run works", s.page.is_hidden("#compute-box"), "")
    s.model("OAM-XS-omat")
    r = s.run(single("atoms = bulk('Cu', 'fcc', a=3.61)", False, 0.02))
    check("noadapter: CPU run completes, no error", s.page.is_hidden("#error") and not s.errors and np.isfinite(r["E"]), f"E={r['E']:.4f} {s.errors[:1]}")
    s.close()



# ---------------------------------------------------------------------------------------------- neighbour list

NL_HELPER = """
import json, numpy as np
from ase import Atoms
from ase.build import bulk, molecule, fcc111
from ase.neighborlist import primitive_neighbor_list
def nlcase(atoms, rc=None, skin=0.5):
    z = np.unique(atoms.numbers); mu = np.searchsorted(z, atoms.numbers); S = len(z)
    rc = np.full((S, S), 5.0) if rc is None else np.asarray(rc, float)[:S, :S]
    cell = atoms.cell.array.copy(); pbc = atoms.pbc & cell.any(1)
    lim = np.minimum(rc, rc.T) + skin
    i, j, s, d = primitive_neighbor_list('ijSd', pbc, cell, atoms.positions, lim.max(), self_interaction=False)
    keep = d < lim[mu[i], mu[j]]
    return json.dumps(dict(pos=atoms.positions.ravel().tolist(), cell=cell.ravel().tolist(), pbc=[bool(x) for x in pbc], mu=mu.tolist(),
        nsp=S, rc=rc.ravel().tolist(), skin=skin, lim=lim.ravel().tolist(), ref=np.c_[i[keep], j[keep], s[keep]].tolist()))
"""

NL_JS = """self.pgNlCase = async (code, width) => {
  const c = JSON.parse(self.pgPy.runPython(code));
  const nl = await self.IlmlipGpu.NeighbourList.create(self.pgGpu.dev);
  if (width) nl.W = width;
  const a = {pos: Float64Array.from(c.pos), mu: Int32Array.from(c.mu), nsp: c.nsp, rc: Float64Array.from(c.rc), skin: c.skin, cell: Float64Array.from(c.cell), pbc: c.pbc};
  const t0 = performance.now();
  const L = await nl.rebuild(a);
  const ms = performance.now() - t0, gpu = [];
  let revok = true;
  for (let i = 0; i < c.mu.length; i++) for (let m = L.off[i]; m < L.off[i + 1]; m++) {
    const S = nl.L.S, r = L.rev[m];
    gpu.push([i, L.cj[m], S[3 * m], S[3 * m + 1], S[3 * m + 2]]);
    if (r < 0 || L.cj[r] !== i || S[3 * r] !== -S[3 * m] || S[3 * r + 1] !== -S[3 * m + 1] || S[3 * r + 2] !== -S[3 * m + 2]) revok = false;
  }
  const flags = [];
  const flagAfter = async (dx, strain) => {
    const p2 = Float64Array.from(a.pos); p2[0] += dx;
    const cell = Float64Array.from(a.cell).map((v) => v * (1 + strain));
    if (!nl.prepare({...a, pos: p2, cell})) return 'refused';
    const rd = nl.dev.createBuffer({size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
    const dst = nl.dev.createBuffer({size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC});
    const enc = nl.dev.createCommandEncoder();
    nl.encodeCheck(enc, dst, 0);
    enc.copyBufferToBuffer(dst, 0, rd, 0, 16);
    nl.dev.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const f = new Uint32Array(rd.getMappedRange().slice(0))[0];
    rd.destroy(); dst.destroy();
    return f;
  };
  if (c.pbc.every((x) => x)) {
    for (const [dx, st] of [[0, 0], [0.2, 0], [0.3, 0], [0, 0.2], [0, 0.003]]) flags.push(await flagAfter(dx, st));
  }
  const out = {gpu, revok, ms, W: nl.W, retries: nl.stats.retries, reads: nl.stats.reads, flags};
  nl.destroy();
  return out;
}; 0"""

NL_CASES = [
    ("ethanol, open, asymmetric species cutoffs", "atoms = molecule('CH3CH2OH')\nnlcase(atoms, rc=[[3.0, 4.0, 3.5], [3.2, 4.5, 3.9], [2.8, 3.1, 3.3]])", None),
    ("1 atom, periodic (many images)", "atoms = bulk('Cu')\nnlcase(atoms)", None),
    ("1 atom, open", "atoms = Atoms('Cu', positions=[[1, 2, 3]])\nnlcase(atoms)", None),
    ("2 atoms bonded, open", "atoms = Atoms('Cu2', positions=[[0, 0, 0], [0, 0, 2.5]])\nnlcase(atoms)", None),
    ("64 atoms Si cubic, periodic (one bin)", "atoms = bulk('Si', 'diamond', a=5.43, cubic=True).repeat((2, 2, 2)); atoms.rattle(0.05, seed=1)\nnlcase(atoms)", None),
    ("256 atoms Cu cubic, periodic (binned)", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((4, 4, 4)); atoms.rattle(0.05, seed=1)\nnlcase(atoms)", None),
    ("256 atoms Cu, rows forced to width 8 (overflow retry)", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((4, 4, 4)); atoms.rattle(0.05, seed=1)\nnlcase(atoms)", 8),
    ("200 atoms random in a triclinic cell, periodic", "rng = np.random.default_rng(3)\ncell = [[12, 0, 0], [5, 11, 0], [-3, 2.5, 10]]\natoms = Atoms('Cu200', cell=cell, pbc=True, scaled_positions=rng.random((200, 3)))\nnlcase(atoms)", None),
    ("27 atoms in a strongly sheared small cell (reach beyond 1 cell)", "atoms = Atoms('Si27', cell=[[6, 0, 0], [4.5, 3, 0], [2, -2, 3.5]], pbc=True, scaled_positions=np.random.default_rng(4).random((27, 3)))\nnlcase(atoms)", None),
    ("144 atoms Cu slab, pbc [1 1 0], vacuum in the cell", "atoms = fcc111('Cu', (6, 6, 4), vacuum=6.0); atoms.pbc = [1, 1, 0]; atoms.rattle(0.03, seed=2)\nnlcase(atoms)", None),
    ("slab with an empty third cell vector, pbc [1 1 0]", "atoms = fcc111('Cu', (4, 4, 3), vacuum=6.0); atoms.cell[2] = 0; atoms.pbc = [1, 1, 0]; atoms.rattle(0.03, seed=2)\nnlcase(atoms)", None),
    ("wire, pbc [0 0 1]", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((1, 1, 20)); atoms.cell[0, 0] = atoms.cell[1, 1] = 30; atoms.pbc = [0, 0, 1]; atoms.rattle(0.03, seed=2)\nnlcase(atoms)", None),
    ("1100 atoms Cu cubic, periodic", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((5, 5, 11)); atoms.rattle(0.05, seed=1)\nnlcase(atoms)", None),
    ("1100 atoms Cu cluster, open", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((5, 5, 11)); atoms.pbc = False; atoms.cell[:] = 0; atoms.rattle(0.05, seed=1)\nnlcase(atoms)", None),
]

NL_MD = MD.replace("atoms.calc = make_calc()", "atoms.calc = make_calc()\natoms.calc.skin = 0.15")


def section_nl(pw, base):
    s = Session(pw, base, quote(json.dumps({"g": 2})))
    if not s.gpu_box:
        print("SKIP nl: no WebGPU adapter")
        return
    s.model("OAM-XS-omat")
    s.compute("gpu")
    s.run(single("atoms = bulk('Cu', 'fcc', a=3.61)", False, 0.02))           # opens the device
    s.dbg(NL_JS)
    for label, code, width in NL_CASES:
        src = json.dumps(NL_HELPER + code)
        r = s.dbg(f"self.pgNlCase({src}, {width or 0})", 300000)
        c = json.loads(s.dbg(f"self.pgPy.runPython({src})"))
        pos, cell = np.array(c["pos"]).reshape(-1, 3), np.array(c["cell"]).reshape(3, 3)
        A = {tuple(x) for x in c["ref"]}
        G = [tuple(x) for x in r["gpu"]]
        B = set(G)
        bad = 0
        for i, j, a, b, d in A ^ B:
            v = pos[j] + np.array([a, b, d]) @ cell - pos[i]
            lim = c["lim"][c["mu"][i] * c["nsp"] + c["mu"][j]]
            bad += abs(np.linalg.norm(v) - lim) > 2e-4
        extra = f" retries={r['retries']} W={r['W']}" if width else ""
        check(f"nl {label}", bad == 0 and len(B) == len(G) and r["revok"] and (not width or r["retries"] > 0),
              f"n={len(c['mu'])} pairs cpu={len(A)} gpu={len(B)} differing={len(A ^ B)} (off the boundary: {bad}) reverse_ok={r['revok']} reads={r['reads']}{extra}")
        if r["flags"]:
            check(f"nl {label}: displacement check", r["flags"] == [0, 0, 1, 1, 0], f"flags for move 0/0.2/0.3 A, strain 0.2/0.003: {r['flags']}")
    check("nl: overlapping atoms refused", "apart" in (s.dbg("""(async () => { const nl = await self.IlmlipGpu.NeighbourList.create(self.pgGpu.dev);
      try { await nl.rebuild({pos: Float64Array.from([0, 0, 0, 0, 0, 0.05]), mu: Int32Array.from([0, 0]), nsp: 1, rc: Float64Array.from([5]), skin: 0.5, cell: new Float64Array(9), pbc: [false, false, false]}); return 'no error'; }
      catch (e) { return e.message + ' ' + !!e.close; } finally { nl.destroy(); } })()""") or ""), "")

    # MD: the same run with the Python list and with the device list; rebuilds, read-backs, overflow retry
    cases = [("OAM-XS-omat", "Cu32 NVE 400 K", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))", 200, 2.0, 0),
             ("OAM-S-omat", "Si64 NVE 400 K", "atoms = bulk('Si', 'diamond', a=5.43, cubic=True).repeat((2, 2, 2))", 200, 1.0, 0),
             ("OMOL-S", "ethanol NVE 400 K", "atoms = molecule('CH3CH2OH')", 200, 0.5, 0),
             ("OAM-XS-omat", "Cu32 NVE, rows forced to width 8", "atoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))", 200, 2.0, 8)]
    for name, label, build, n, dt, width in cases:
        s.model(name)
        res = {}
        for mode, on in (("cpu list", False), ("gpu list", True)):
            s.compute("gpu")
            s.dbg(f"self.pgGpu.nlOn = {str(on).lower()}; self.pgGpu.nlWidth = {width if on else 0}; self.pgGpu.nl.rebuilds = 0; 0")
            res[mode] = s.run(NL_MD.format(build=build, n=n, dt=dt), 3600)
            st = s.dbg("({reads: self.pgGpu.ro ? self.pgGpu.ro.reads : 0, nl: self.pgGpu.nl.use, rebuilds: self.pgGpu.nl.rebuilds, "
                       "nlreads: self.pgGpu.nl.obj ? self.pgGpu.nl.obj.stats.reads : 0, retries: self.pgGpu.nl.obj ? self.pgGpu.nl.obj.stats.retries : 0})")
            res[mode + "_st"] = st
            res[mode + "_note"] = s.note()
        a, g = np.array(res["cpu list"]["E"]), np.array(res["gpu list"]["E"])
        dE = float(np.abs(a - g).max() / np.abs(a).max())
        st = res["gpu list_st"]
        print(f"  {label}: |dE|/|E| {dE:.1e}; readout reads {res['cpu list_st']['reads']} (python list) / {st['reads']} (gpu list) over {len(a)} steps, "
              f"list reads {st['nlreads']}, rebuilds {st['rebuilds']}, retries {st['retries']}")
        check(f"nl md {label}: GPU list in use, energies equal the Python list's (1e-6), rebuilt, one extra readout pass per rebuild at most",
              st["nl"] and dE < 1e-6 and st["rebuilds"] >= 2 and st["reads"] - res["cpu list_st"]["reads"] <= st["rebuilds"] + 2 and (width == 0 or st["retries"] > 0)
              and not res["cpu list_st"]["nl"] and res["gpu list_note"].startswith("GPU readout"),
              f"dE={dE:.1e} {st} note={res['gpu list_note'][:150]!r}")
    check("nl: no page errors, no unhandled rejection", not s.errors and s.dbg("self.pgUnhandled") == [], str(s.errors[:2]))
    s.close()


SECTIONS = {"parity": section_parity, "md": section_md, "fallback": section_fallback, "calib": section_calib, "leak": section_leak,
            "conc": section_conc, "hash": section_hash, "nojspi": section_nojspi, "noadapter": section_noadapter, "nl": section_nl}


def main():
    want = sys.argv[1:] or [k for k in SECTIONS if k != "leak"]
    srv, base = serve()
    try:
        with sync_playwright() as pw:
            for k in want:
                print(f"\n=== {k}", flush=True)
                try:
                    SECTIONS[k](pw, base)
                except Exception as e:
                    check(f"{k}: section completed", False, f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        srv.shutdown()
    bad = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(bad)} passed, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
