"""Readout kernel parity in headless Chrome against a float64 numpy reference of the same MLP.

python docs/assets/playground/test/gpu_parity.py [MODEL]    (software adapter: correctness only, no timing)
Skipped with a reason when Chrome has no WebGPU adapter.
"""
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[4]
PORT = 8818
FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader", "--use-webgpu-adapter=swiftshader"]


def readout(path):
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + n])
    ia, fa = head["arrays"]
    base = 4 + n
    ints = np.frombuffer(b, "<i8", ia["shape"][0], base + ia["offset"])
    fl = np.frombuffer(b, "<f4", fa["shape"][0], base + fa["offset"]).astype(np.float64)
    S, L, nh = int(ints[2]), int(ints[3]), int(ints[9])
    p = int(np.flatnonzero(ints == 2000)[-1])
    F = int(ints[p + 1])
    dims = [(int(ints[p + 2 + 2 * h]), int(ints[p + 3 + 2 * h])) for h in range(nh)]
    assert ints[p + 2 + 2 * nh] == 2500
    gate, squash, vc = int(ints[p + 3 + 2 * nh]), int(ints[p + 4 + 2 * nh]), int(ints[-2] == 3000)
    tail = S * dims[-1][1] + 3 * S + 4 + gate * L + squash * 2 * F + vc * 2 * S * S
    at = len(fl) - tail - sum(a * o + (S if h == 0 else 1) * o for h, (a, o) in enumerate(dims))
    layers = []
    for h, (a, o) in enumerate(dims):
        w = fl[at:at + a * o].reshape(o, a)
        at += a * o
        nb = S if h == 0 else 1
        bias = fl[at:at + nb * o].reshape(nb, o)
        at += nb * o
        layers.append((w, bias))
    return F, S, layers, fl[at:at + S * dims[-1][1]].reshape(S, -1), fl[2]


def reference(F, layers, head, scale, x, mu):
    sig = lambda z: 1 / (1 + np.exp(-z))
    a, zs = x, []
    for h, (w, b) in enumerate(layers):
        z = a @ w.T + (b[mu] if h == 0 else b[0])
        zs.append(z)
        a = z * sig(z)
    hv = head[mu]
    hs = (hv * a).sum(1)
    g = scale * hv * (sig(zs[-1]) * (1 + zs[-1] * (1 - sig(zs[-1]))))
    for h in range(len(layers) - 1, -1, -1):
        g = g @ layers[h][0]
        if h:
            s = sig(zs[h - 1])
            g = g * (s * (1 + zs[h - 1] * (1 - s)))
    return hs, g


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "OAM-XS-omat"
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "-d", str(ROOT / "docs/assets/playground")],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=FLAGS)
            page = b.new_page()
            page.set_default_timeout(600000)
            page.on("pageerror", lambda e: print("PAGEERROR", e))
            page.goto(f"http://localhost:{PORT}/gpu-test.html")
            page.wait_for_function("document.getElementById('model').options.length > 0")
            page.select_option("#model", name)
            page.click("#go")
            page.wait_for_function("window.testResult")
            r = page.evaluate("window.testResult")
            print(page.input_value("#out"))
            if r.get("skipped"):
                print("SKIP: no WebGPU adapter:", r["skipped"])
                return 0
            if r.get("error"):
                print("FAIL", r["error"])
                return 1
            d = page.evaluate("window.parity")
            F, S, layers, head, scale = readout(ROOT / f"docs/assets/playground/models/{name}.bin")
            m = d["m"]
            x = np.asarray(d["x"], np.float32).astype(np.float64).reshape(m, F)
            mu = np.asarray(d["mu"])
            hs, gx = reference(F, layers, head, scale, x, mu)
            eh = np.abs(np.asarray(d["hs"]) - hs).max() / np.abs(hs).max()
            eg = np.abs(np.asarray(d["gx"]).reshape(m, F) - gx).max() / np.abs(gx).max()
            ok = eh < 1e-4 and eg < 1e-4 and r["ok"]
            print(f"numpy: head sum {eh:.2e}, gradient {eg:.2e} {'PASS' if ok else 'FAIL'}")
            return 0 if ok else 1
    finally:
        srv.terminate()


if __name__ == "__main__":
    sys.exit(main())
