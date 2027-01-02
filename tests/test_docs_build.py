"""docs/build_site.py builds the site: every page has a title, nav.json exists, nav has no missing page."""
import importlib.util
import json
import re
from pathlib import Path

import pytest
from conftest import need_files

SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "build_site.py"


def load_build():
    spec = importlib.util.spec_from_file_location("build_site", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_site_builds(tmp_path):
    mod = load_build()
    mod.build(tmp_path)
    for page in tmp_path.glob("*.html"):
        assert re.search(r"<title>[^<]+</title>", page.read_text()), page.name
    for p in json.loads((tmp_path / "nav.json").read_text())["pages"]:
        assert p["href"] == "@repo" or (tmp_path / p["href"]).is_file(), p


def test_llms_txt(tmp_path):
    mod = load_build()
    mod.build(tmp_path)
    text = (tmp_path / "llms.txt").read_text()
    assert text.startswith("# ILMlip\n")
    assert "- Install: `pip install ilmlip`" in text and "PolyForm-Noncommercial" in text and ">=3.12" in text
    for p in json.loads((tmp_path / "nav.json").read_text())["pages"]:
        if p["href"] != "@repo":
            assert f"]({p.get('md') or p['href']})" in text, p
    assert "make_models_json" not in "".join(f.name for f in tmp_path.iterdir())


def test_repeated_option_ids_get_a_suffix():
    mod = load_build()
    md = "## Train\n\n| option | description |\n|---|---|\n| `--lr` | a |\n| `--zbl` | b |\n| `--lr` | c |\n| `--lr` | d |\n"
    anchors = [e["anchor"] for e in mod.sections(md, "P", "p.html") if e["heading"].startswith("--")]
    assert anchors == ["train--lr", "train--zbl", "train--lr-2", "train--lr-3"]


def test_stale_files_are_removed_and_unsafe_out_dirs_refused(tmp_path):
    mod = load_build()
    out = tmp_path / "site"
    mod.build(out)
    (out / "stale.html").write_text("old")
    mod.build(out)
    assert not (out / "stale.html").exists() and (out / "nav.json").is_file()
    assert not (out / "check_links.py").exists()
    for bad in (SCRIPT.parent, SCRIPT.parent / "assets", SCRIPT.parents[1]):
        with pytest.raises(SystemExit):
            mod.build(bad)
    other = tmp_path / "mine"
    other.mkdir()
    (other / "thesis.tex").write_text("x")
    with pytest.raises(SystemExit):
        mod.build(other)
    assert (other / "thesis.tex").exists()


def test_noscript_has_the_page_list(tmp_path):
    mod = load_build()
    mod.build(tmp_path)
    for name in ("models.html", "builder.html", "playground.html"):
        assert '<noscript><nav aria-label="Main">' in (tmp_path / name).read_text()


def test_indented_fences_are_code():
    mod = load_build()
    md = "## A\n\n1. step\n\n   ```sh\n   # not a heading\n   run --x\n   ```\n\n## B\n\ntext\n"
    entries = mod.sections(md, "P", "p.html")
    assert [e["heading"] for e in entries] == ["A", "B"]
    assert "run --x" in entries[0]["text"]


def test_guide_pages_have_the_static_guide_strip(tmp_path):
    mod = load_build()
    mod.build(tmp_path)
    guides = json.loads((mod.DOCS / "guides.json").read_text())["guides"]
    assert guides
    for g in guides:
        text = (tmp_path / g["href"]).read_text()
        assert text.count('aria-current="page"') == 1 and f'href="{g["href"]}" aria-current="page"' in text, g["href"]
    assert 'aria-current="page"' not in (tmp_path / "models.html").read_text()
    assert 'class="guide-strip"' in (tmp_path / "guides.html").read_text()


def test_playground_page(tmp_path):
    mod = load_build()
    mod.build(tmp_path)
    nav = [p["href"] for p in json.loads((tmp_path / "nav.json").read_text())["pages"]]
    assert nav.index("playground.html") == nav.index("performance.html") + 1
    page = (tmp_path / "playground.html").read_text()
    assert "<noscript><nav" in page and 'name="description"' in page
    assert re.search(r'src="assets/playground/app\.js\?v=\w+"', (tmp_path / "playground.html").read_text())     # no stale mix
    assert (tmp_path / "assets/playground/app.js").is_file() and not (tmp_path / "assets/playground/dev").exists()
    assert re.search(r'src="assets/coi\.js\?v=\w+"', page) and (tmp_path / "coi-sw.js").is_file()
    assert "coi.js" not in (tmp_path / "index.html").read_text()


def test_playground_script_ids_exist():
    pg = SCRIPT.parent
    page = (pg / "playground.html").read_text()
    ids = set(re.findall(r'\bid="([^"]+)"', page))
    used = set(re.findall(r'\$\("([\w-]+)"\)', (pg / "assets/playground/app.js").read_text()))
    dynamic = {"b-kind", "b-fields", "final-row", "final-set", "final-use", "final-cancel", "final-note"}      # created by app.js itself
    assert used - ids - dynamic == set()


def test_playground_manifest_advanced():
    doc = json.loads((SCRIPT.parent / "assets/playground/models/manifest.json").read_text())
    assert doc["models"]
    need_files(*(SCRIPT.parent / "assets/playground/models" / m["file"] for m in doc["models"]))
    for name, e in doc["advanced"].items():
        assert {"file", "bytes", "elements"} <= set(e) and e["file"] == f"{name}.bin" and e["bytes"] > 0
    for name, e in doc["advanced"].items():
        for v in e.get("variants", []):
            assert {"charge", "spin", "file", "bytes"} <= set(v) and v["spin"] >= 1 and v["bytes"] > 0
            assert v["file"] == f"{name}_q{v['charge']:+d}_m{v['spin']}.bin" or v["file"] == f"{name}_q0_m{v['spin']}.bin"
        assert not e.get("variants") or e["variant_elements"]


def test_only_the_playground_dev_files_are_left_out(tmp_path):
    mod = load_build()
    pg = SCRIPT.parent / "assets/playground"
    stray = [pg / "engine/test", pg / "engine/dev"]
    for d in stray:
        d.mkdir(exist_ok=True)
        (d / "keep.txt").write_text("x")
    try:
        mod.build(tmp_path)
    finally:
        for d in stray:
            (d / "keep.txt").unlink()
            d.rmdir()
    assert (tmp_path / "assets/playground/engine/test/keep.txt").is_file() and (tmp_path / "assets/playground/engine/dev/keep.txt").is_file()
    assert not (tmp_path / "wasm").exists() and not (tmp_path / "assets/playground/test").exists()
    assert not (tmp_path / "assets/playground/VIEWER.md").exists()


def load_check_models():
    spec = importlib.util.spec_from_file_location("check_models", SCRIPT.parent / "check_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_models(tmp_path):
    cm = load_check_models()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"advanced": {
        "A": {"file": "A.bin", "bytes": 3},
        "B": {"file": "B.bin", "bytes": 2, "variants": [{"charge": 1, "spin": 2, "file": "B_q+1_m2.bin", "bytes": 4}]}}}))
    adv = tmp_path / "adv"
    adv.mkdir()
    assert cm.names(manifest) == ["A", "B"]
    assert len(cm.check_files(adv, manifest)) == 3
    (adv / "A.bin").write_bytes(b"abc")
    (adv / "B.bin").write_bytes(b"abc")
    (adv / "B_q+1_m2.bin").write_bytes(b"abcd")
    assert cm.check_files(adv, manifest) == ["B: B.bin has 3 bytes, manifest says 2"]
    (adv / "B.bin").write_bytes(b"ab")
    assert cm.check_files(adv, manifest) == []
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"models": [{"name": "A", "file": "A.bin", "bytes": 3}], "advanced": {}}))
    assert cm.check_files(tmp_path / "none", plain, cm.basic) == ["A: A.bin is missing"]
    assert cm.check_files(adv, plain, cm.basic) == []
    ck = tmp_path / "ck"
    ck.mkdir()
    import hashlib
    (ck / "A.pt").write_bytes(b"x")
    (ck / "models.json").write_text(json.dumps({"A": {"sha256": hashlib.sha256(b"x").hexdigest()}, "B": {"sha256": "0"}}))
    assert cm.check_ckpt(ck, manifest) == ["B.pt is missing"]
    (ck / "B.pt").write_bytes(b"y")
    assert cm.check_ckpt(ck, manifest) == ["B.pt does not match its sha256"]


def test_real_manifest_is_listed_by_check_models():
    cm = load_check_models()
    assert cm.names() == sorted(json.loads((SCRIPT.parent / "assets/playground/models/manifest.json").read_text())["advanced"])
    assert set(cm.basic()) <= set(cm.names())      # the checkpoints of the advanced models cover the basic ones
