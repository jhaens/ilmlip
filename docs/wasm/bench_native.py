"""Native single-thread ms per call on the same arrays as bench.mjs.
    OMP_NUM_THREADS=1 python docs/wasm/bench_native.py REF_DIR [float32|float64]"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ilmlip import pretrained
from ilmlip.cpu import CpuModel

ref = Path(sys.argv[1])
dtype = sys.argv[2] if len(sys.argv) > 2 else "float32"
model = CpuModel(str(pretrained.path("OAM-S-omat")), dtype)
print(f"native {dtype}, 1 thread")
print("case     atoms  pairs   ms/call   atom-steps/s")
for c in json.loads((ref / "cases.json").read_text()):
    if c["model"] != "OAM-S-omat":
        continue
    a = {k: np.fromfile(ref / f"{c['name']}.{k}.bin", dt) for k, dt in
         dict(pos=np.float64, mu=np.int32, off=np.int64, cj=np.int32, csh=np.float64, rev=np.int32).items()}
    args = (a["pos"].reshape(-1, 3), a["mu"], a["off"], a["cj"], a["csh"].reshape(-1, 3), a["rev"])
    for _ in range(3):
        model.compute(*args, n_threads=1)
    t, calls = time.perf_counter(), []
    while time.perf_counter() - t < 3 or len(calls) < 5:
        s = time.perf_counter()
        model.compute(*args, n_threads=1)
        calls.append((time.perf_counter() - s) * 1e3)
    ms = float(np.median(calls))
    print(f"{c['name']:<8} {c['n']:>5} {c['nc']:>6} {ms:>9.2f} {c['n'] / ms * 1000:>13.0f}")
