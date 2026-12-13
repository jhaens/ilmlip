"""Export the advanced playground models (every trained element, any size) into the manifest's `advanced` part.

    python docs/wasm/export_advanced.py [NAME ...] [--ckpt DIR] [--out DIR] [--variants]

Without names: every checkpoint in --ckpt (default ~/.cache/ilmlip/models) except seeds and XXL.
Files go to docs/assets/playground/advanced (untracked); entries merge into models/manifest.json.

--variants exports the OMOL models once per charge and multiplicity (NAME_q+1_m2.bin, molecule
elements only) and adds `variants` and `variant_elements`. Grid: |charge| <= 3, multiplicity <= 6
for XS and S; |charge| <= 1, multiplicity <= 3 for M and L; multiplicity <= 2 for XL.
"""
import argparse
import json
import time
from pathlib import Path

import export_model as em
from ase.data import chemical_symbols

PG = Path(__file__).resolve().parents[1] / "assets" / "playground"
GRID = {"XS": (3, 6), "S": (3, 6), "XL": (1, 2)}
GRID_DEFAULT = (1, 3)


def merge_manifest(path, updates):
    """Merge {name: fields} into the `advanced` object of the manifest."""
    path = Path(path)
    doc = json.loads(path.read_text())
    for name, fields in updates.items():
        doc.setdefault("advanced", {}).setdefault(name, {}).update(fields)
    path.write_text(json.dumps(doc, indent=1) + "\n")


def export_variants(name, out):
    import shutil
    import tempfile
    qmax, smax = GRID.get(em.describe(name)[1], GRID_DEFAULT)
    variants, species = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for q in range(-qmax, qmax + 1):
            for s in range(1, smax + 1):
                if (q, s) == (0, 1):
                    continue
                r = em.export(name, tmp, charge=q, spin=s)
                f = f"{name}_q{q:+d}_m{s}.bin" if q else f"{name}_q0_m{s}.bin"
                shutil.move(Path(tmp) / r["file"], Path(out) / f)
                species = [chemical_symbols[z] for z in r["head"]["species"]]
                variants.append(dict(charge=q, spin=s, file=f, bytes=r["bytes"]))
    return dict(variants=variants, variant_elements=species)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="*")
    p.add_argument("--ckpt", default=str(Path.home() / ".cache" / "ilmlip" / "models"))
    p.add_argument("--out", default=str(PG / "advanced"))
    p.add_argument("--variants", action="store_true")
    p.add_argument("--manifest", default=str(PG / "models" / "manifest.json"))
    a = p.parse_args()
    names = a.names or sorted(f.stem for f in Path(a.ckpt).glob("*.pt") if "seed" not in f.stem and "XXL" not in f.stem)
    out, mpath = Path(a.out), Path(a.manifest)
    out.mkdir(parents=True, exist_ok=True)
    if a.variants:
        for name in [n for n in names if n.startswith("OMOL")]:
            t = time.time()
            e = export_variants(name, out)
            merge_manifest(mpath, {name: e})
            v = e["variants"]
            print(f"{name}: {len(v)} variants, {sum(x['bytes'] for x in v) / 1e6:.1f} MB, {time.time() - t:.0f} s", flush=True)
        return
    adv = {}
    for name in names:
        t = time.time()
        file = Path(a.ckpt) / f"{name}.pt"
        r = em.export(name, out, elements=[], checkpoint=file if file.is_file() else None)
        h, (family, size) = r["head"], em.describe(name)
        adv[name] = dict(file=r["file"], bytes=r["bytes"], elements=[chemical_symbols[z] for z in h["species"]], size=size,
                         family=family, stress=h["stress"], rcut=h["rcut"], n_params=h["n_params"], notes=em.note(name, h))
        print(f"{name}: {r['bytes'] / 1e6:.1f} MB, {len(h['species'])} elements, {time.time() - t:.0f} s", flush=True)
    merge_manifest(mpath, adv)
    print(f"total {sum(v['bytes'] for v in adv.values()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
