"""GPU readout against the wasm readout through the Playground, in headless Chrome with a software WebGPU adapter.

python docs/assets/playground/test/gpu_engine_parity.py     (needs the engine build and playwright)
Energy, forces and stress of a few structures are computed once with Compute = CPU and once with the GPU path
forced (link g=2, no timing choice). Software adapter timings mean nothing and are not reported.
"""
import functools
import http.server
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[4]
FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader"]
CASES = [
    ("OAM-XS-omat", "from ase.build import bulk\natoms = bulk('Cu', 'fcc', a=3.61, cubic=True).repeat((2, 2, 2))"),
    ("OAM-S-omat", "from ase.build import bulk\natoms = bulk('Si', 'diamond', a=5.43, cubic=True).repeat((2, 2, 2))"),
    ("OAM-S-omat", "from ase.build import bulk\natoms = bulk('NaCl', 'rocksalt', a=5.64, cubic=True).repeat((2, 2, 2))"),
    ("OMOL-S", "from ase.build import molecule\natoms = molecule('CH3CH2OH')"),
]
BODY = """
atoms.rattle(0.05, seed=3)
atoms.calc = make_calc()
import json
r = dict(E=float(atoms.get_potential_energy()), F=atoms.get_forces().tolist())
if atoms.cell.rank == 3 and atoms.pbc.all():
    r['S'] = atoms.get_stress().tolist()
print('PARITY ' + json.dumps(r))
"""


def run(page, code):
    page.get_by_role("tab", name="Code").click()
    page.fill("#code", code)
    page.evaluate("document.getElementById('log').textContent = ''")
    page.click("#run")
    page.wait_for_function("document.getElementById('log').textContent.includes('PARITY') || !document.getElementById('error').hidden",
                           timeout=300000)
    page.wait_for_function("!document.getElementById('run').disabled", timeout=300000)
    if not page.is_hidden("#error"):
        raise RuntimeError(page.inner_text("#error"))
    line = next(l for l in page.text_content("#log").splitlines() if l.startswith("PARITY "))
    return json.loads(line[7:])


def main():
    out = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(ROOT / "docs/build_site.py"), "--out", str(out)], check=True, capture_output=True)
    handler = functools.partial(type("Q", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None}), directory=str(out))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    worst = 0.0
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=FLAGS)
            page = b.new_page()
            page.add_init_script("try { localStorage.setItem('pg-seen', '1'); } catch (e) {}")
            page.set_default_timeout(300000)
            errors = []
            page.on("console", lambda m: print("console:", m.text[:300]) if m.type in ("error", "warning") and "WebGL" not in m.text else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"{base}/playground.html#" + json.dumps({"g": 2}))
            page.wait_for_function("!document.getElementById('run').disabled", timeout=300000)
            if page.is_hidden("#compute-box"):
                print("SKIP: no WebGPU adapter in the worker")
                return 0
            print("adapter:", page.evaluate("document.getElementById('stats') ? document.getElementById('stats').textContent : ''"))
            print("case                n   energy rel   force rel   stress rel   note")
            for model, build in CASES:
                page.select_option("#model", model)
                page.wait_for_function(f"document.getElementById('model').value === '{model}' && !document.getElementById('model').disabled")
                page.select_option("#task", "single")
                res = {}
                for mode in ("cpu", "gpu"):
                    page.select_option("#compute", mode)
                    page.wait_for_timeout(500)
                    res[mode] = run(page, build + BODY)
                    note = page.inner_text("#gpu-note")
                a, g = res["cpu"], res["gpu"]
                rel = lambda x, y: float(np.abs(np.array(x) - np.array(y)).max() / max(np.abs(np.array(y)).max(), 1e-12))
                dE = abs(a["E"] - g["E"]) / abs(a["E"])
                dF = rel(g["F"], a["F"])
                dS = rel(g["S"], a["S"]) if "S" in a else float("nan")
                worst = max(worst, dE, dF, 0 if dS != dS else dS)
                n = len(a["F"])
                print(f"{model:12s} {n:4d}   {dE:.1e}   {dF:.1e}   {dS:.1e}   {note}")
                if not note.startswith("GPU readout:"):
                    print("FAIL: the GPU path was not used")
                    return 1
            if errors:
                print("page errors:", errors)
                return 1
    finally:
        srv.shutdown()
    print(f"worst relative deviation GPU path vs CPU: {worst:.2e}", "PASS" if worst < 1e-4 else "FAIL")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
