"""docs/assets/arch/arch.json: every intermediate array of OAM-S-omat for a water trimer, for architecture.html.

    python docs/make_arch_json.py

Replays ILMlip.descriptor and ILMlip.forward step by step (float64, torch kernels) and checks the
result against the model itself."""
import base64
import json
import re
from pathlib import Path

import numpy as np
import torch

from ilmlip.model import ILMlip, collate, core_switch, graph, load, radial_basis

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "umlip" / "OAM-S-omat.pt"
OUT = ROOT / "docs" / "assets" / "arch" / "arch.json"

# water dimer of S22 (donor 0-2, acceptor 3-5) with the donor moved 0.25 A towards the acceptor
# (O-O 2.66 A, H-bond 1.70 A), and a third water placed so that from atom 0 the second hop reaches
# its O (6) and near H (8) but not its far H (7)
SYMBOLS = ["O", "H", "H", "O", "H", "H", "O", "H", "H"]
_P = np.array([
    [-1.551007, -0.114520, 0.000000], [-1.934259, 0.762503, 0.000000], [-0.599677, 0.040712, 0.000000],
    [1.350625, 0.111469, 0.000000], [1.680398, -0.373741, -0.758561], [1.680398, -0.373741, 0.758561],
    [4.613, 1.495, 0.211], [5.410, 2.000, 0.041], [4.882, 0.580, 0.112],
])
_P[:3] += 0.25 * (_P[3] - _P[0]) / np.linalg.norm(_P[3] - _P[0])
POSITIONS = np.round(_P, 6).tolist()
START = 0


def r5(x):
    """Nested lists, 5 significant digits."""
    a = np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=float)
    return json.loads(json.dumps(np.vectorize(lambda v: float(f"{v:.5g}"))(a).tolist())) if a.ndim else float(f"{a:.5g}")


def q8(x, bits=8):
    """A matrix as signed integer codes (base64, little endian) and its scale: value = code * scale."""
    a = np.asarray(x.detach().cpu(), dtype=float)
    top = 2 ** (bits - 1) - 1
    s = float(np.abs(a).max()) / top
    codes = np.rint(a / s).astype(np.int8 if bits == 8 else "<i2")
    return {"shape": list(a.shape), "scale": s, "bits": bits, "b64": base64.b64encode(codes.tobytes()).decode()}


def lines():
    """Line numbers of the code steps in ilmlip/model.py."""
    src = (ROOT / "ilmlip" / "model.py").read_text().splitlines()
    anchors = {
        "radial_basis": r"^def radial_basis\(", "angular": r"^def angular\(", "type_onehot": r"^def type_onehot\(",
        "group_period": r"^def group_period\(", "embed": r"def _embed\(", "film_table": r"def _film_table\(",
        "object": r"def _object\(", "film_mlp": r"self\.film = nn\.Sequential", "descriptor": r"def descriptor\(",
        "vc_scale": r"r = r if self\.rcut_elem is None", "bond_sum": r"\.index_add_\(0, ind_i, self\._group",
        "gate": r"def _gate\(", "products": r"^class Products\(", "coupling": r"^class Coupling\(",
        "reduce": r"^class Reduce\(", "messages": r"I = self\._messages\(t, layers\[-1\]\)\[ind_j\]",
        "backflow": r"def _backflow\(", "ycouple": r"per_bond = self\.ycouple\[t\]",
        "gram": r"def _gram\(", "features": r"feats = \[layers\[0\]", "whiten": r"def _whiten\(",
        "readout": r"def _readout\(", "forward": r"def forward\(self, batch", "head": r"e_atom = \(self\._readout",
        "zbl": r"def zbl_atoms\(", "switch": r"^def core_switch\(", "e0": r"e_atom = e_atom\.double\(\) \+ self\.atomic_energies",
        "autograd": r"grads = torch\.autograd\.grad", "neighbours": r"^def neighbours\(",
        "chem0": r"n, chem0 = batch\[\"n_atoms\"\], self\.chem0\(z\)", "radial": r"def _radial\(weights, g\)",
        "film_apply": r"r = R\[l\] \* \(1\.0 \+ film",
    }
    out = {}
    for k, pat in anchors.items():
        hits = [n + 1 for n, s in enumerate(src) if re.search(pat, s)]
        if len(hits) != 1:
            raise SystemExit(f"anchor {k}: {len(hits)} matches")
        out[k] = hits[0]
    return out


def weights(model):
    """The small trained matrices, as they are applied (rows = outputs)."""
    w = {"We": r5(model.embed_proj.weight), "Wc": r5(model.chem0.weight),
         "cR": [r5(t.T) for t in model.edge_weights], "cB": [r5(t.T) for t in model.film_weights],
         "film0": r5(model.film[0].weight), "film0b": r5(model.film[0].bias),
         "film2": r5(model.film[2].weight), "film2b": r5(model.film[2].bias),
         "WG": [r5(t) for t in model.gram_proj], "WB": [r5(t) for t in model.bispec_proj], "mix": []}
    for g, red in enumerate(model.reduces[0]):
        for l in range(model.lmax_ind + 1):
            if hasattr(red, f"mix{l}"):
                m = getattr(red, f"mix{l}")
                w["mix"].append({"group": g, "l": l, "shape": list(m.shape), "values": r5(m.reshape(-1))})
    return w


def pca(a):
    a = np.asarray(a.detach().cpu(), dtype=float)
    c = a - a.mean(0)
    _, sv, vt = np.linalg.svd(c, full_matrices=False)
    return {"xy": r5(c @ vt[:2].T), "explained": r5(sv[:2] ** 2 / (sv ** 2).sum())}


def element_map(model):
    """2-D principal components, over all elements, of the per-element vectors z, eta, alpha and u."""
    z = model._species_z()
    return {"symbols": list(model.species), **pca(z),
            "maps": {"z": pca(z), "eta": pca(model.chem0(z)), "alpha": pca(model.elem_bias), "u": pca(model.head)}}


def couplings(model):
    """Clebsch-Gordan tables: (row of a, row of b, factor, output row) and the (l, m) of the rows."""
    def table(c, meta_a, meta_b):
        lab = lambda meta, r: [int(meta[r][0]), int(meta[r][1])]
        return [{"a": lab(meta_a, int(ra)), "b": lab(meta_b, int(rb)), "out": lab(c.meta, int(dd)), "c": r5(f)}
                for ra, rb, f, dd in zip(c.rows_a.tolist(), c.rows_b.tolist(), c.factors.tolist(), c.dest.tolist())]
    from ilmlip.coupling import uncoupled
    out = {"message": table(model.ycouple[0], uncoupled(model.lmax_feat), uncoupled(model.lmax_ind))}
    P = model.prod0[-1]
    out["pair"] = table(P.couplings["c2"], P.meta[1], P.meta[1])
    out["triple"] = table(P.couplings["c3"], P.meta[2], P.meta[1])
    return out


def path_label(path, l):
    """A_l for a base function, A_a A_b for a pair, (A_a A_b)_L A_c for a triple."""
    if not path:
        return f"A<sub>{l}</sub>"
    pa, la, pb, lb = path
    a = path_label(pa, la)
    return (f"({a})<sub>{la}</sub>" if pa else a) + path_label(pb, lb)


def main():
    torch.set_default_dtype(torch.float64)
    model, ck = load(CKPT)
    model = model.double().eval()
    from ase import Atoms
    atoms = Atoms(SYMBOLS, positions=POSITIONS)
    b = collate([graph(atoms, model.rcut, model.species)])
    pos, ii, jj, mu, S = b["positions"], b["ind_i"], b["ind_j"], b["mu"], model.n_species
    n = b["n_atoms"]

    # edge basis
    vec = pos[jj] - pos[ii] + b["shift"]
    r = vec.norm(dim=1)
    rhat = vec / r[:, None]
    rs = r * model.vc_scale[mu[ii], mu[jj]]
    g, Y = model.gbasis(rs), model.angular(rhat)
    z = model._embed(b)
    table = model._film_table()
    chem0 = model.chem0(z)
    rad, film_rad = model._radials(g)
    pair = mu[ii] * S + mu[jj]
    Rt = model._object(rad, film_rad, torch.ones_like(chem0[jj]), table, pair)       # (1 + gamma) R + beta B
    R = model._object(rad, film_rad, chem0[jj], table, pair)                        # times eta_j

    # layer 1
    A_raw = [torch.zeros(n, hi - lo, (l + 1) ** 2).index_add_(0, ii, model._group(R, Y, l, lo, hi))
             for l, lo, hi in model.groups]
    A1, f0 = model._gate(0, A_raw)
    prods = [P(a) for P, a in zip(model.prod0, A1)]
    feats1 = [prods[bk][o].index_select(2, getattr(model, f"inv0g{bk}_{o}")).reshape(n, -1) for bk, o in model.group_keys]
    x1 = torch.cat(feats1, 1)

    # message and layer 2
    Yf = Y[:, :(model.lmax_feat + 1) ** 2]
    RY = model._group(R, Yf, model.lmax_feat, 0, model.n_message)
    I_atom = model._messages(0, prods)
    back = model._backflow(g, Yf, rad, film_rad, chem0[ii], table, mu[jj] * S + mu[ii], None) * f0[jj][:, None, None]
    I_edge = I_atom[jj] - back
    psi = model.ycouple[0](RY, I_edge)
    A2_raw = torch.zeros(n, psi.shape[1], psi.shape[2]).index_add_(0, ii, psi)
    A2, f1 = model._gate(1, A2_raw)
    gram = model._gram(A2)
    PQ = []
    for l in range(model.lmax_feat + 1):
        xg = A2.index_select(2, getattr(model, f"gram_rows{l}")).reshape(n, A2.shape[1], -1, 2 * l + 1)
        xg = xg.permute(0, 3, 2, 1).reshape(n, 2 * l + 1, -1)
        PQ.append((xg @ model.gram_proj[l], xg @ model.bispec_proj[l]))
    for l, (Pl, _) in enumerate(PQ):
        assert torch.allclose((Pl[:, :, model.gram_pairs[0]] * Pl[:, :, model.gram_pairs[1]]).sum(1), gram[1 + l])

    # every pair of neighbours inside one product: A.A of group 1 (l <= 1), first channel, l = 1 dot part
    g1, (_, lo1, _) = 1, model.groups[1]
    def pair_table(k):
        es = [e for e in range(len(ii)) if int(ii[e]) == k and rs[e] < model.rcut]
        es.sort(key=lambda e: float(r[e].detach()))
        v = [R[1][e, lo1] * Y[e, 1:4] for e in es]
        T = torch.stack([torch.stack([f0[k] ** 2 * (a_ * b_).sum() / 3 for b_ in v]) for a_ in v])
        val = prods[g1][2][k, 0, 4]
        assert torch.allclose(T.sum(), val, atol=1e-12), (float(T.sum()), float(val))
        return {"nb": [int(jj[e]) for e in es], "T": r5(T), "value": r5(val), "channel": lo1}
    x2 = torch.cat(gram, 1)
    x = torch.cat([x1, x2], 1)
    rho2 = [sum((a_ * a_).sum((1, 2)) for a_ in parts) / sum(a_.shape[1] * a_.shape[2] for a_ in parts) / model.bond_rms[t] ** 2
            for t, parts in enumerate((A_raw, [A2_raw]))]
    ref = model.descriptor(b)
    assert torch.allclose(x, ref, rtol=0, atol=1e-10 * float(ref.detach().abs().max())), "descriptor replay differs"

    # readout
    xw = model._whiten(x)
    hs = [model.readout[0](xw) + model.elem_bias[mu]]
    a = torch.nn.functional.silu(hs[0])
    acts = [a]
    for k in range(2, len(model.readout), 2):
        hs.append(model.readout[k](a))
        a = model.readout[k + 1](hs[-1])
        acts.append(a)
    e_net = (acts[-1] * model.head[mu]).sum(-1) * model.energy_scale
    zbl = model.zbl_atoms(b)
    sw = core_switch(zbl, model.zbl_switch)
    e_atom = e_net * sw + model.atomic_energies[mu] + zbl
    out = model(b)
    assert torch.allclose(e_atom, out["atomic_energy"], atol=1e-9), "energy replay differs"

    # receptive field: |d E_i / d r_k| and |d x^(1)_i / d r_k|
    def jac_norm(f):
        J = torch.autograd.functional.jacobian(f, pos.detach().clone())
        return J.reshape(n, -1, n, 3).pow(2).sum((1, 3)).sqrt()
    def desc(p):
        bb = dict(b); bb["positions"] = p
        return model.descriptor(bb)
    def energies(p):
        bb = dict(b); bb["positions"] = p
        return model(bb, compute_forces=False)["atomic_energy"][:, None]
    reach_x1 = jac_norm(lambda p: desc(p)[:, :x1.shape[1]])
    reach_x2 = jac_norm(lambda p: desc(p)[:, x1.shape[1]:])
    reach_E = jac_norm(energies)

    keep = (rs < model.rcut).nonzero().flatten()                                    # edges inside r_c(Z_i, Z_j)
    E_parts = {}
    for name, idx in (("dimer", range(6)), ("third", range(6, 9)), ("A", range(3)), ("B", range(3, 6))):
        sub = Atoms([SYMBOLS[k] for k in idx], positions=[POSITIONS[k] for k in idx])
        E_parts[name] = float(model(collate([graph(sub, model.rcut, model.species)]))["energy"].detach())

    species_here = ["O", "H"]
    sp = {s: model.species.index(s) for s in species_here}
    hp = ck.get("hparams", {})
    data = {
        "model": "OAM-S-omat", "n_params": model.n_parameters(),
        "hparams": {k: hp[k] for k in ("rcut", "lmax", "lmax_feat", "n_basis", "taper", "n_message", "embed_dim",
                                       "hidden", "gram_rank", "bispec_rank", "bound", "bond_scale", "zbl_switch") if k in hp},
        "rcut_elem": {s: model.rcut_elem.get(s, model.rcut) for s in species_here},
        "lines": lines(),
        "atoms": {"symbols": SYMBOLS, "positions": POSITIONS, "start": START,
                  "molecule": [0, 0, 0, 1, 1, 1, 2, 2, 2]},
        "groups": [list(t) for t in model.groups],
        "species": {s: {"Z": int(model.zbl_z[k]), "onehot": r5(model.type_feat[k]), "z": r5(model._species_z()[k]),
                        "eta": r5(model.chem0(model._species_z())[k]), "E0": r5(model.atomic_energies[k]),
                        "alpha": r5(model.elem_bias[k]), "u": r5(model.head[k])} for s, k in sp.items()},
        "film": {si + sj: {"gamma": r5(table[sp[si] * S + sp[sj], :sum(model.chan)]),
                           "beta": r5(table[sp[si] * S + sp[sj], sum(model.chan):])}
                 for si in species_here for sj in species_here},
        "edges": [{"i": int(ii[e]), "j": int(jj[e]), "r": r5(r[e]), "rc": r5(model.rcut / model.vc_scale[mu[ii[e]], mu[jj[e]]]),
                   "t": r5(rs[e] / model.rcut), "g": r5(g[e]), "Y": r5(Y[e]), "rhat": r5(rhat[e]),
                   "R": [r5(o[e]) for o in rad], "B": [r5(o[e]) for o in film_rad],
                   "Rt": [r5(o[e]) for o in Rt], "phi": [r5(o[e]) for o in R],
                   "I": r5(I_edge[e]), "back": r5(back[e]), "psi": r5(psi[e])} for e in keep.tolist()],
        "per_atom": [{"A1": [r5(a_[k]) for a_ in A_raw], "f0": r5(f0[k]), "A1g": [r5(a_[k]) for a_ in A1],
                      "prod": [{str(o): r5(p[o][k]) for o in p} for p in prods],
                      "x1": r5(x1[k]), "I": r5(I_atom[k]), "A2": r5(A2_raw[k]), "f1": r5(f1[k]), "rho2": [r5(t_[k]) for t_ in rho2], "A2g": r5(A2[k]),
                      "x2": [r5(t_[k]) for t_ in gram], "xw": r5(xw[k]),
                      "P": [r5(Pl[k]) for Pl, _ in PQ], "Q": [r5(Ql[k]) for _, Ql in PQ], "pairs": pair_table(k),
                      "h": [r5(t_[k]) for t_ in acts], "pre": [r5(t_[k]) for t_ in hs], "e_net": r5(e_net[k]),
                      "zbl": r5(zbl[k]), "switch": r5(sw[k]), "E": r5(e_atom[k]),
                      "F": r5(out["forces"][k]) if "forces" in out else None} for k in range(n)],
        "x1_parts": [[bk, o, len(getattr(model, f"inv0g{bk}_{o}")) * (model.groups[bk][2] - model.groups[bk][1])]
                     for bk, o in model.group_keys],
        "inv_rows": [[bk, o, getattr(model, f"inv0g{bk}_{o}").tolist()] for bk, o in model.group_keys],
        "prod_meta": [{o: [[L, M, path_label(path, L)] for L, M, path in m] for o, m in P.meta.items()} for P in model.prod0],
        "x2_parts": [int(t_.shape[1]) for t_ in gram],
        "reach": {"x1": r5(reach_x1), "x2": r5(reach_x2), "E": r5(reach_E)},
        "train": {"feat_mean": r5(model.feat_mean), "feat_std": r5(model.feat_std), "bond_rms": r5(model.bond_rms),
                  "energy_scale": r5(model.energy_scale)},
        "W1": q8(model.readout[0].weight, 16), "b1": r5(model.readout[0].bias),
        "W2": q8(model.readout[2].weight), "b2": r5(model.readout[2].bias),
        "W3": q8(model.readout[4].weight), "b3": r5(model.readout[4].bias),
        "weights": weights(model),
        "film_hidden": {si + sj: r5(torch.nn.functional.silu(model.film[0](torch.cat([model._species_z()[sp[si]], model._species_z()[sp[sj]]]))))
                        for si in species_here for sj in species_here},
        "elements": element_map(model),
        "couplings": couplings(model),
        "energy": {"total": float(out["energy"].detach()), **E_parts},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"{OUT}: {OUT.stat().st_size / 1e3:.0f} kB, {len(keep)} edges, E = {data['energy']['total']:.6f} eV")


if __name__ == "__main__":
    main()
