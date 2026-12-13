"""Helpers of the docs deploy for the playground's models.

    python docs/check_models.py names [--basic]       # checkpoint names the manifest needs, one per line
    python docs/check_models.py ckpt DIR [--basic]    # DIR/*.pt against the sha256 of DIR/models.json
    python docs/check_models.py files DIR [MANIFEST]  # every advanced file the manifest lists is in DIR with its size
    python docs/check_models.py basic DIR [MANIFEST]  # same for the basic models (docs/assets/playground/models)

Exit code 1 lists everything that is missing, has another size or another checksum.
"""
import hashlib
import json
import sys
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "assets" / "playground" / "models" / "manifest.json"


def advanced(manifest=MANIFEST):
    return json.loads(Path(manifest).read_text()).get("advanced", {})


def basic(manifest=MANIFEST):
    return {m["name"]: m for m in json.loads(Path(manifest).read_text())["models"]}


def names(manifest=MANIFEST, entries=advanced):
    return sorted(entries(manifest))


def check_files(folder, manifest=MANIFEST, entries=advanced):
    """Problems of the files the manifest lists (models and variants) in folder."""
    errors = []
    for name, e in entries(manifest).items():
        for f in [e] + e.get("variants", []):
            p = Path(folder) / f["file"]
            if not p.is_file():
                errors.append(f"{name}: {f['file']} is missing")
            elif p.stat().st_size != f["bytes"]:
                errors.append(f"{name}: {f['file']} has {p.stat().st_size} bytes, manifest says {f['bytes']}")
    return errors


def check_ckpt(folder, manifest=MANIFEST, entries=advanced):
    """Problems of the checkpoints the manifest needs in folder, against folder/models.json."""
    folder = Path(folder)
    index = json.loads((folder / "models.json").read_text())
    errors = []
    for name in names(manifest, entries):
        p, want = folder / f"{name}.pt", index.get(name)
        if want is None:
            errors.append(f"{name}: not in models.json")
        elif not p.is_file():
            errors.append(f"{name}.pt is missing")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != want["sha256"]:
            errors.append(f"{name}.pt does not match its sha256")
    return errors


def main(argv):
    entries = basic if "--basic" in argv else advanced     # --basic: only the models of docs/assets/playground/models
    argv = [a for a in argv if a != "--basic"]
    if argv == ["names"]:
        print("\n".join(names(MANIFEST, entries)))
        return 0
    if len(argv) in (2, 3) and argv[0] in ("ckpt", "files", "basic"):
        folder, manifest = argv[1], (argv[2] if len(argv) == 3 else MANIFEST)
        if argv[0] == "ckpt":
            errors = check_ckpt(folder, manifest, entries)
        else:
            errors = check_files(folder, manifest, basic if argv[0] == "basic" else entries)
        print("\n".join(errors), file=sys.stderr)
        return 1 if errors else 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
