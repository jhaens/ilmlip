"""Write docs/assets/models.json, the data of the model picker and of the models page.

    python docs/make_models_json.py [--release PATH/models.json]

Names come from ilmlip.pretrained, file sizes from the release models.json (without --release the
sizes already in docs/assets/models.json are kept), parameter counts from the sizes table of
docs/models.md. The picker's choices are computed here, so the page only looks them up and
tests/test_docs_models.py can check every name.
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent))
from ilmlip import pretrained  # noqa: E402

OUT = DOCS / "assets" / "models.json"
SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
CPU_MAX = "L"

FAMILIES = {
    "oam-omat": dict(label="OMat24, sAlex and MPtrj, last stage OMat24", pattern="OAM-{size}-omat", sizes=SIZES, stress=True),
    "oam-mpa": dict(label="OMat24, sAlex and MPtrj, last stage MPtrj and sAlex", pattern="OAM-{size}-mpa", sizes=SIZES, stress=True),
    "matpes-pbe": dict(label="MatPES, PBE", pattern="MATPES-PBE-{size}", sizes=SIZES, stress=True),
    "matpes-r2scan": dict(label="MatPES, r2SCAN", pattern="MATPES-r2SCAN-{size}", sizes=SIZES, stress=True),
    "omol": dict(label="OMol25", pattern="OMOL-{size}", sizes=SIZES[:5], stress=False),
    "solidacid": dict(label="SOLID-ACID-0", pattern="SOLIDACID-{size}", sizes=["S", "M", "L"], stress=False),
}
WISE = {"oam-omat": ["L"], "oam-mpa": ["L", "XXL"]}
COMMITTEE = {"oam-omat": "OAM-L-omat-committee", "oam-mpa": "OAM-L-mpa-committee"}

# material -> theory choices; each choice is (key, label, family)
MATERIALS = {
    "crystals": ("Inorganic crystals", [
        ("omat", "MD and general use", "oam-omat"),
        ("mpa", "Energies compatible with the Materials Project (phase diagrams, Matbench Discovery)", "oam-mpa"),
        ("pbe", "PBE without +U", "matpes-pbe"),
        ("r2scan", "r2SCAN", "matpes-r2scan"),
    ]),
    "molecules": ("Molecules, with total charge and spin", [("omol", "", "omol")]),
    "solidacids": ("Solid acids", [("solidacid", "", "solidacid")]),
    "other": ("Something else (alloys, surfaces, liquids ...)", [("omat", "", "oam-omat")]),
}
PRIORITIES = ["veryfast", "speed", "balanced", "accuracy"]
TARGET = {"veryfast": "XS", "speed": "S", "balanced": "M"}     # accuracy: the largest size the hardware allows
# what the picker's buttons say: the size each priority takes (accuracy: the largest one the hardware allows)
PRIORITY_LABELS = {"veryfast": "Very fast · XS", "speed": "Speed · S", "balanced": "Balanced · M", "accuracy": "Accuracy · largest"}
SHORT = {"crystals": "Crystals", "molecules": "Molecules", "solidacids": "Solid acids", "other": "Other"}


def name(family, size):
    return FAMILIES[family]["pattern"].format(size=size)


def cap(family, hardware):
    sizes = FAMILIES[family]["sizes"]
    return [s for s in sizes if hardware == "gpu" or SIZES.index(s) <= SIZES.index(CPU_MAX)]


def choose(family, priority, hardware):
    """(model, [(alternative, reason), ...]) for one combination of inputs."""
    sizes = cap(family, hardware)
    # a family without the target size (solid acids have S, M, L) takes the nearest one, the smaller on a tie
    size = sizes[-1] if priority == "accuracy" else min(sizes, key=lambda s: (abs(SIZES.index(s) - SIZES.index(TARGET[priority])), SIZES.index(s)))
    model = name(family, size)
    if priority == "accuracy" and size in WISE.get(family, []):
        model += "-WiSE10"
    i = sizes.index(size)
    alts = []
    smaller = name(family, sizes[i - 1]) if i else None
    larger = name(family, sizes[i + 1]) if i + 1 < len(sizes) else None
    committee = COMMITTEE.get(family)
    if priority != "accuracy":
        wanted = [(smaller, "faster, less accurate"), (larger, "more accurate, slower")]
        if family == "oam-mpa" and size == "S":
            wanted.insert(0, ("OAM-S30-mpa", "trained longer: a little more accurate, same cost"))
    else:
        wanted = [(smaller, "faster, a little less accurate"), (committee, "five models, with an uncertainty for every step")]
    alts = [(n, why) for n, why in wanted if n and n != model]
    if model.endswith("WiSE10"):
        alts = [(name(family, size), "the single run, no weight average")] + alts
    return model, alts[:2]


def picks(stress):
    out = {}
    for material, (_, theories) in MATERIALS.items():
        for theory, _, family in theories:
            for priority, hardware in itertools.product(PRIORITIES, ["cpu", "gpu"]):
                model, alts = choose(family, priority, hardware)
                entry = {"model": model, "alts": [{"model": n, "why": w} for n, w in alts]}
                if stress and not FAMILIES[family]["stress"]:
                    # lead with the crystal model, which has a stress; the specialised model is the alternative
                    twin, twin_alts = choose("oam-omat", priority, hardware)
                    own = f"trained on {FAMILIES[family]['label']}, better for this system, but no stress"
                    entry = {"model": twin, "alts": [{"model": model, "why": own}] + [{"model": n, "why": w} for n, w in twin_alts[:1]]}
                    entry["warn"] = "this model has a stress but was not trained on this kind of system; the models that were have none, so no NPT or cell relaxation with them"
                out[f"{material}/{theory}/{priority}/{hardware}"] = entry
    return out


def params():
    text = (DOCS / "models.md").read_text()
    table = text.split("## Sizes", 1)[1]
    rows = re.findall(r"^\| (XS|S|M|L|XL|XXL) \| ([\d,]+) \|", table, re.M)
    return {s: int(p.replace(",", "")) for s, p in rows}


def build(release):
    kept = json.loads(OUT.read_text()) if OUT.exists() else {}
    if release:
        rel = json.loads(Path(release).read_text())
        size_of = {k: v["bytes"] for k, v in rel.items()}
    else:
        size_of = {m["name"]: m["bytes"] for m in kept.get("models", []) if m.get("bytes")}
    par = params()
    models = []
    for n in pretrained.names():
        low = n.lower()
        fam = next((f for f, d in FAMILIES.items() if any(low == name(f, s).lower() for s in SIZES)), None)
        if n.endswith("-committee"):
            base = n[: -len("-committee")]
            fam = next(f for f in FAMILIES if base.lower() == name(f, "L").lower())
            kind, size = "committee", "L"
        elif n.endswith("WiSE10"):
            base = n[: -len("-WiSE10")]
            fam = next(f for f in FAMILIES if base.lower() == name(f, base.split("-")[1]).lower())
            kind, size = "wise", base.split("-")[1]
        elif n == "OAM-S30-mpa":
            fam, kind, size = "oam-mpa", "variant", "S"
        else:
            kind = "single"
            size = next(s for s in SIZES if name(fam, s).lower() == low)
        models.append({"name": n, "family": fam, "size": size, "kind": kind, "stress": FAMILIES[fam]["stress"],
                       "bytes": size_of.get(n)})
    return {
        "note": "generated by docs/make_models_json.py; do not edit",
        "sources": ["ilmlip/pretrained.py", "release models.json (bytes)", "docs/models.md (parameters)", "docs/assets/speed.json (timed sizes)"],
        "cpu_max": CPU_MAX,
        "sizes": [{"size": s, "params": par[s]} for s in SIZES],
        "timed": {"gpu": "S", "cpu": "S"},
        "families": {f: {k: v for k, v in d.items() if k != "pattern"} | {"example": name(f, "S" if "S" in d["sizes"] else d["sizes"][0])}
                     for f, d in FAMILIES.items()},
        "priorities": [{"key": k, "label": PRIORITY_LABELS[k]} for k in PRIORITIES],
        "materials": {m: {"label": lab, "short": SHORT[m], "theories": [{"key": k, "label": l, "family": f} for k, l, f in th]}
                      for m, (lab, th) in MATERIALS.items()},
        "models": models,
        "picks": {"stress": picks(True), "free": picks(False)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--release", help="release models.json with the file sizes")
    args = ap.parse_args()
    OUT.write_text(json.dumps(build(args.release), indent=1, ensure_ascii=False) + "\n")
    print(OUT)
