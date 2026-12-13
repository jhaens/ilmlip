"""The Playground's wasm neighbour list (docs/wasm/neighbours.cpp) gives the pairs of ase.neighborlist."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ase.neighborlist import primitive_neighbor_list

ROOT = Path(__file__).parent.parent
ENGINE = ROOT / "docs/assets/playground/engine"
SPEC = importlib.util.spec_from_file_location("ilmlip_web", ROOT / "docs/assets/playground/py/ilmlip_web.py")
web = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(web)

pytestmark = pytest.mark.skipif(not shutil.which("node") or not (ENGINE / "ilmlip_nl.wasm").exists(),
                                reason="needs node and docs/wasm/build_nl.sh output")


def cases(rng, count):
    for t in range(count):
        kind = t % 6
        n = 1 if kind == 5 else int(rng.integers(2, 50))
        L = rng.uniform(2.5, 9, 3)
        cell = np.diag(L) + (rng.uniform(-0.4, 0.4, (3, 3)) * L if kind in (1, 2, 3) else 0)
        pbc = np.ones(3, bool) if kind == 0 else rng.integers(0, 2, 3).astype(bool)
        if kind == 4:
            pbc = np.array([1, 1, 0], bool)
            cell[2] = 0
        pos = rng.uniform(0, 1, (n, 3)) @ np.diag(L) + rng.normal(0, 0.5, (n, 3))
        cell = np.where(pbc[:, None], cell, 0) if kind == 4 else cell
        rc = np.array([[3.0, 2.5], [2.5, 2.0]]) if t % 3 == 0 else None
        yield dict(pos=pos, cell=cell, pbc=pbc, mu=rng.integers(0, 2, n), rc=rc, reach=3.4 + rng.uniform(0, 1.5), skin=0.4)


def test_pairs_equal_ase(tmp_path):
    cs = list(cases(np.random.default_rng(1), 120))
    ins = [dict(pos=c["pos"].ravel().tolist(), cell=c["cell"].ravel().tolist(), pbc=c["pbc"].astype(int).tolist(),
                mu=c["mu"].tolist(), rc=None if c["rc"] is None else c["rc"].ravel().tolist(), nsp=2, reach=c["reach"],
                skin=c["skin"]) for c in cs]
    (tmp_path / "in.json").write_text(json.dumps(ins))
    subprocess.run(["node", str(Path(__file__).parent / "nl_wasm.js"), str(tmp_path / "in.json"), str(tmp_path / "out.json")],
                   check=True)
    for c, r in zip(cs, json.loads((tmp_path / "out.json").read_text())):
        cell, mu, rc = c["cell"], c["mu"], c["rc"]
        i, j, S, d = primitive_neighbor_list("ijSd", c["pbc"] & cell.any(1), cell, c["pos"], c["reach"], self_interaction=False)
        if rc is not None:
            k = d < rc[mu[i], mu[j]] + c["skin"]
            i, j, S = i[k], j[k], S[k]
        _, ok = web.reverse_pairs(i, j, S)
        want = sorted(zip(i[ok].tolist(), j[ok].tolist(), map(tuple, S[ok].tolist())))
        off, cj, rev = np.array(r["off"]), np.array(r["cj"]), np.array(r["rev"])
        ii = np.repeat(np.arange(len(c["pos"])), np.diff(off))
        csh = np.array(r["csh"]).reshape(-1, 3)
        if abs(np.linalg.det(cell)) > 1e-9:
            got = sorted(zip(ii.tolist(), cj.tolist(), map(tuple, np.rint(csh @ np.linalg.inv(cell)).astype(int).tolist())))
        else:
            got = sorted((a, b, (0, 0, 0)) for a, b in zip(ii.tolist(), cj.tolist()))
            want = sorted((a, b, (0, 0, 0)) for a, b, _ in want)
        assert got == want
        assert len(cj) == 0 or (np.all(cj[rev] == ii) and np.all(rev[rev] == np.arange(len(cj))))
