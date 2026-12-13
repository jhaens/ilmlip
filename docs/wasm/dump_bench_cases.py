"""Neighbour arrays for the engine benchmark: Cu32, Cu4000, a ~220 atom tube.

    python dump_bench_cases.py OUT_DIR
"""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk, nanotube

play = Path(__file__).resolve().parents[1] / "assets" / "playground"
spec = importlib.util.spec_from_file_location("ilmlip_web", play / "py" / "ilmlip_web.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)


def header(model):
    b = (play / "models" / f"{model}.bin").read_bytes()
    return json.loads(b[4:4 + struct.unpack("<I", b[:4])[0]])


def cases():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    for name, rep in (("cu32", (2, 2, 2)), ("cu4000", (10, 10, 10))):
        a = cu.repeat(rep)
        a.rattle(0.05, seed=1)
        yield name, a
    t = nanotube(6, 6, length=9)
    t.center(vacuum=4.0)
    t.pbc = False
    t.rattle(0.03, seed=3)
    yield "tube", t


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
meta = []
for model in ("OAM-XS-omat", "OAM-S-omat"):
    h = header(model)
    calc = web.IlmlipWebCalculator(None, h)
    for name, atoms in cases():
        if name == "tube" and model.startswith("OAM"):
            atoms = atoms.copy()
            atoms.numbers[:] = 6
            if 6 not in h["species"]:
                atoms.numbers[:] = h["species"][0]
        mu = calc.z2mu[atoms.numbers]
        calc._build(atoms, mu)
        st = calc._nl
        tag = f"{model}.{name}"
        for k, v in dict(pos=np.ascontiguousarray(atoms.positions, np.float64), off=st["off"].astype(np.int64), cj=st["cj"],
                         csh=st["csh"], rev=st["rev"]).items():
            v.tofile(out / f"{tag}.{k}.bin")
        meta.append(dict(name=tag, model=model, n=len(atoms), nc=len(st["cj"]), numbers=atoms.numbers.tolist()))
        print(tag, len(atoms), "candidates", len(st["cj"]))
(out / "cases.json").write_text(json.dumps(meta))
