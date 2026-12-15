"""Export released models to the flat .bin files the browser engine reads (laptop, torch needed).

    python docs/wasm/export_model.py            # the playground set into docs/assets/playground/models
    ILMLIP_MODELS=DIR python docs/wasm/export_model.py && python docs/wasm/export_advanced.py --ckpt DIR

The basic .bin files are not committed (gitignored); CI and the deploy export them from the ilmlip-models release
checkpoints (gh release download v1.0 -R jhaens/ilmlip-models), and manifest.json must come out unchanged. Tests that
read them skip when they are missing, and fail under ILMLIP_REQUIRE_MODELS=1. Docs previews build without models.
    python docs/wasm/export_model.py OAM-S-omat OMOL-S --out DIR [--float64]
    python docs/wasm/export_model.py --own my_model.pt [--out DIR]    # a fine-tuned checkpoint, for "Own model" on the page

File layout: see README.md. OMOL charge and multiplicity are folded in at export time (--charge, --spin).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ase.data import chemical_symbols
from ilmlip import pretrained, vcut
from ilmlip.model import load
from ilmlip.cpu import engine_arrays
from ilmlip.replay import trained_elements

PLAYGROUND = ["OAM-XS-omat", "OAM-S-omat", "OAM-S-mpa", "MATPES-PBE-XS", "MATPES-PBE-S",
              "MATPES-r2SCAN-S", "OMOL-XS", "OMOL-S", "SOLIDACID-S"]
# checkpoints list 100 elements but only those with a fitted reference energy were trained on, export keeps those
# the FiLM table grows as species^2 (100 elements: 4 to 6 MB per model), so only these elements ship;
# the page refuses the others
SOLIDS = ("H Li B C N O F Na Mg Al Si P S Cl K Ca Ti V Cr Mn Fe Co Ni Cu Zn As Se Br Rb "
          "Sn Sb Te I Cs Ba Pb").split()
MOLECULES = "H Li B C N O F Na Mg Al Si P S Cl K Ca Fe Co Ni Cu Zn Br I".split()
ELEMENTS = {"OMOL": MOLECULES, "OAM": SOLIDS, "MATPES": SOLIDS, "SOLIDACID": []}


SPECIES_TENSORS = {"elem_bias", "head", "atomic_energies", "type_feat", "zbl_z", "zbl_rcov", "vc_scale", "vc_cutoffs"}


def subset(model, symbols):
    """Copy of the model that knows only `symbols`; tensors with n_species rows are sliced, unknown ones raise."""
    import copy
    import torch
    m = copy.deepcopy(model)
    keep = [m.species.index(s) for s in symbols]
    S, k = m.n_species, torch.tensor(keep)
    with torch.no_grad():
        for name, v in list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False)):
            if v.dim() and v.shape[0] == S:
                if name not in SPECIES_TENSORS:
                    raise ValueError(f"cannot tell whether {name} {tuple(v.shape)} is indexed by species; "
                                     "add it to SPECIES_TENSORS in export_model.py after checking")
                new = v.index_select(0, k)
                if v.dim() == 2 and v.shape[1] == S:
                    new = new.index_select(1, k)
                if isinstance(v, torch.nn.Parameter):
                    setattr(m, name, torch.nn.Parameter(new, requires_grad=v.requires_grad))
                else:
                    persistent = name in m.state_dict()
                    delattr(m, name)
                    m.register_buffer(name, new, persistent=persistent)
    m.species, m.n_species = list(symbols), len(symbols)
    if getattr(m, "rcut_elem", None):
        m.rcut_elem = {s: m.rcut_elem[s] for s in symbols}
    return m


def describe(name):
    """(family, size): OAM-S-omat -> S, MATPES-PBE-XS -> XS, OMOL-S -> S."""
    parts = name.split("-")
    return parts[0], parts[1] if parts[0] == "OAM" else parts[-1]


def export(name, out, float64=False, charge=None, spin=None, elements=None, checkpoint=None):
    model, _ = load(str(pretrained.path(checkpoint or name)), "cpu")
    elements = ELEMENTS[describe(name)[0]] if elements is None else elements
    trained = trained_elements(model.species, model.atomic_energies.detach())
    model = subset(model, [s for s in elements if s in trained] if elements else trained)
    m, ints, floats = engine_arrays(model, charge, spin)
    floats = floats.astype(np.float64 if float64 else np.float32)
    table = vcut.table(m)
    state = getattr(m, "folded_charge_spin", None)
    arrays = [dict(name="ints", dtype="int64", shape=[len(ints)]),
              dict(name="floats", dtype=str(floats.dtype), shape=[len(floats)])]
    head = dict(species=[chemical_symbols.index(s) for s in m.species],
                rcut=float(m.rcut), pair_rcut=None if table is None else table.tolist(),
                precision="f32", stress=bool(m.stress), charge_spin=None if state is None else list(state),
                n_params=int(model.n_parameters()), arrays=arrays)
    off = 0
    for a, x in zip(arrays, (ints, floats)):
        a["offset"], off = off, off + x.nbytes
    raw = json.dumps(head, separators=(",", ":")).encode()
    raw += b" " * (-(4 + len(raw)) % 8)
    path = Path(out) / f"{name}.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(raw)) + raw + ints.astype("<i8").tobytes() + floats.astype(floats.dtype.newbyteorder("<")).tobytes())
    return dict(name=name, file=f"{name}.bin", bytes=path.stat().st_size, head=head)


def note(name, head):
    family = describe(name)[0]
    text = {"OAM": "inorganic materials (PBE, OAM data)", "MATPES": "inorganic materials",
            "OMOL": "molecules and solvents (OMol25, wB97M-V)", "SOLIDACID": "solid acids"}[family]
    if family == "MATPES":
        text += ", " + name.split("-")[1]
    if head["charge_spin"]:
        text += f", charge {head['charge_spin'][0]}, multiplicity {head['charge_spin'][1]}"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="*", default=PLAYGROUND)
    p.add_argument("--own", nargs="+", metavar="CKPT", help="export these checkpoint files as <name>.bin, all trained elements, no manifest entry")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "assets" / "playground" / "models"))
    p.add_argument("--float64", action="store_true")
    p.add_argument("--elements", nargs="*", help="symbols to keep (default: the family's set; --elements alone: all trained); only elements the model was trained on ship")
    p.add_argument("--charge", type=int)
    p.add_argument("--spin", type=int)
    a = p.parse_args()
    out = Path(a.out)
    if a.own:
        out = Path(a.out) if "--out" in sys.argv else Path.cwd()
        out.mkdir(parents=True, exist_ok=True)
        for ck in a.own:
            r = export(Path(ck).stem, out, a.float64, a.charge, a.spin, [], ck)
            print(f"{r['file']}: {r['bytes'] / 1e6:.2f} MB, {len(r['head']['species'])} elements, rcut {r['head']['rcut']:g}, stress {r['head']['stress']}")
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name in a.names:
        r = export(name, out, a.float64, a.charge, a.spin, a.elements)
        h = r["head"]
        family, size = describe(name)
        manifest.append(dict(name=name, file=r["file"], bytes=r["bytes"],
                             elements=[chemical_symbols[z] for z in h["species"]], size=size, family=family,
                             stress=h["stress"], rcut=h["rcut"], n_params=h["n_params"], notes=note(name, h)))
        print(f"{name}: {r['bytes'] / 1e6:.2f} MB, {len(h['species'])} elements, rcut {h['rcut']:g}", flush=True)
    path = out / "manifest.json"
    doc = json.loads(path.read_text()) if path.is_file() else {}
    kept = [m for m in doc.get("models", []) if m["name"] not in {e["name"] for e in manifest}]
    doc["models"] = sorted(kept + manifest, key=lambda m: (PLAYGROUND + [m["name"]]).index(m["name"]))
    path.write_text(json.dumps(doc, indent=1) + "\n")
    total = sum(m["bytes"] for m in doc["models"])
    print(f"total {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
