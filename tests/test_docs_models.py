"""docs/assets/models.json (the data of the model picker) agrees with ilmlip.pretrained and docs/models.md."""
import importlib.util
import json
from pathlib import Path

import pytest

from ilmlip import pretrained

DOCS = Path(__file__).resolve().parents[1] / "docs"
DATA = DOCS / "assets" / "models.json"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="no docs/assets/models.json")


def data():
    return json.loads(DATA.read_text())


def test_model_names_exist():
    d = data()
    assert [m["name"] for m in d["models"]] == pretrained.names()
    assert all(m["family"] in d["families"] for m in d["models"])


def test_every_pick_is_a_model():
    d = data()
    known = set(pretrained.names())
    for mode in d["picks"].values():
        for key, entry in mode.items():
            names = [entry["model"]] + [a["model"] for a in entry["alts"]]
            assert all(n in known for n in names), (key, names)
            assert len(set(names)) == len(names), key
            assert len(entry["alts"]) <= 2


def test_picks_cover_every_input_and_respect_the_cpu_cap():
    d = data()
    order = [s["size"] for s in d["sizes"]]
    for mode, picks in d["picks"].items():
        for material, info in d["materials"].items():
            for th in info["theories"]:
                for prio in ("veryfast", "speed", "balanced", "accuracy"):
                    for hw in ("cpu", "gpu"):
                        entry = picks[f"{material}/{th['key']}/{prio}/{hw}"]
                        if hw == "cpu":
                            size = next(m["size"] for m in d["models"] if m["name"] == entry["model"])
                            assert order.index(size) <= order.index(d["cpu_max"])
                        if mode == "stress":
                            assert ("warn" in entry) == (not d["families"][th["family"]]["stress"])


def test_stress_picks_lead_with_a_model_that_has_a_stress():
    d = data()
    by = {m["name"]: m for m in d["models"]}
    for key, entry in d["picks"]["stress"].items():
        family = d["materials"][key.split("/")[0]]["theories"][[t["key"] for t in d["materials"][key.split("/")[0]]["theories"]].index(key.split("/")[1])]["family"]
        free = d["picks"]["free"][key]
        assert by[entry["model"]]["stress"], key
        if d["families"][family]["stress"]:
            assert entry == free, key
        else:
            assert "warn" in entry and entry["alts"][0]["model"] == free["model"], key
            assert not by[free["model"]]["stress"], key


def test_priority_labels_name_the_size_they_pick():
    d = data()
    assert [p["key"] for p in d["priorities"]] == ["veryfast", "speed", "balanced", "accuracy"]
    by = {m["name"]: m for m in d["models"]}
    label = {p["key"]: p["label"] for p in d["priorities"]}
    assert label["veryfast"].endswith("XS") and label["speed"].endswith("S") and label["balanced"].endswith("M")
    assert all(v["short"] for v in d["materials"].values())
    for key, entry in d["picks"]["free"].items():
        material, _, prio, _ = key.split("/")
        if prio != "accuracy" and material == "crystals":
            assert by[entry["model"]]["size"] == label[prio].split(" · ")[1], key
        if material == "solidacids" and prio != "accuracy":
            # solid acids have no XS: the nearest size (S) stands in
            assert by[entry["model"]]["size"] == {"veryfast": "S", "speed": "S", "balanced": "M"}[prio], key


def test_sizes_match_models_md():
    d = data()
    text = (DOCS / "models.md").read_text().split("## Sizes", 1)[1]
    for s in d["sizes"]:
        assert f"| {s['size']} | {s['params']:,} |" in text


def test_json_is_current():
    spec = importlib.util.spec_from_file_location("make_models_json", DOCS / "make_models_json.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build(None) == data()
