"""Neighbour arrays of a few structures, as the Playground calculator builds them, for test_split.mjs.

    python dump_cases.py OUT_DIR       (needs ase and numpy only)
"""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

play = Path(__file__).resolve().parents[1] / "assets" / "playground"
spec = importlib.util.spec_from_file_location("ilmlip_web", play / "py" / "ilmlip_web.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)


def header(model):
    b = (play / "models" / f"{model}.bin").read_bytes()
    return json.loads(b[4:4 + struct.unpack("<I", b[:4])[0]])


def cases():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    cu.rattle(0.05, seed=1)
    si = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
    si.rattle(0.05, seed=2)
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((3, 3, 2))
    nacl.rattle(0.05, seed=4)
    big = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 4, 4))
    big.rattle(0.05, seed=5)
    yield "cu32", "OAM-S-omat", cu
    yield "si64", "OAM-S-omat", si
    yield "nacl144", "OAM-XS-omat", nacl
    yield "cu256", "OAM-S-omat", big
    yield "ethanol", "OMOL-S", molecule("CH3CH2OH")


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
meta = []
for name, model, atoms in cases():
    h = header(model)
    calc = web.IlmlipWebCalculator(None, h)
    mu = calc.z2mu[atoms.numbers]
    calc._build(atoms, mu)
    st = calc._nl
    for k, v in dict(pos=np.ascontiguousarray(atoms.positions, np.float64), off=st["off"].astype(np.int64), cj=st["cj"],
                     csh=st["csh"], rev=st["rev"]).items():
        v.tofile(out / f"{name}.{k}.bin")
    meta.append(dict(name=name, model=model, n=len(atoms), nc=len(st["cj"]), numbers=atoms.numbers.tolist()))
    print(name, model, len(atoms), "candidates", len(st["cj"]))
(out / "cases.json").write_text(json.dumps(meta, indent=1))
