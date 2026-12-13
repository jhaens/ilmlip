"""docs/check_links.py: finds missing files and anchors on a synthetic site; the built docs have no broken link."""
import importlib.util
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "check_links.py").exists() or not (DOCS / "build_site.py").exists(), reason="no docs scripts")


def load(name):
    spec = importlib.util.spec_from_file_location(name, DOCS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_site(tmp_path):
    (tmp_path / "a.html").write_text(
        '<a href="b.html">ok</a><a href="b.html#sec">ok</a><a href="b.html#nope">bad anchor</a>'
        '<a href="gone.html">bad</a><a href="https://example.org/x">ext</a><a href="#top">self</a>'
        '<img src="img/x.svg"><h1 id="top">t</h1>')
    (tmp_path / "b.html").write_text('<main data-md="b.md"></main>')
    (tmp_path / "b.md").write_text("# B\n\n## Sec\n\n[x](a.html#top) [y](missing.png) `[z](nowhere.md)`\n")
    errors, warnings = load("check_links").check(tmp_path)
    assert sorted((f, link) for f, link, _ in errors) == [
        ("a.html", "b.html#nope"), ("a.html", "gone.html"), ("a.html", "img/x.svg"), ("b.md", "missing.png")]
    assert not warnings


def test_built_docs_have_no_broken_links(tmp_path):
    load("build_site").build(tmp_path)
    errors, _ = load("check_links").check(tmp_path)
    assert not errors, "\n".join(map(str, errors))


def test_targets_outside_the_site_and_root_absolute_links(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (tmp_path / "top.txt").write_text("x")
    (site / "a.html").write_text('<a href="../top.txt">up</a><a href="/b.html">root</a><a href="b.html">ok</a>')
    (site / "b.html").write_text("<p>b</p>")
    errors, _ = load("check_links").check(site)
    assert sorted((f, link) for f, link, _ in errors) == [("a.html", "../top.txt"), ("a.html", "/b.html")]


def test_h4_anchors_use_the_site_slug(tmp_path):
    (tmp_path / "a.html").write_text('<a href="b.html#the-run-method">ok</a><a href="b.html#cfg_key-x">ok2</a><a href="b.html#nope">bad</a>')
    (tmp_path / "b.html").write_text('<main data-md="b.md"></main>')
    (tmp_path / "x.md").write_text("x")
    (tmp_path / "b.md").write_text("# B\n\n#### The `run()` [method](x.md)\n\n#### cfg_key *x*\n")
    errors, _ = load("check_links").check(tmp_path)
    assert [link for _, link, _ in errors] == ["b.html#nope"]


def test_duplicate_ids_are_reported(tmp_path):
    (tmp_path / "a.html").write_text('<h1 id="x">t</h1><p id="x">u</p><main data-md="a.md"></main>')
    (tmp_path / "a.md").write_text("# A\n\n## S\n\ntext\n\n## S\n")
    errors, _ = load("check_links").check(tmp_path)
    assert sorted((link, why) for _, link, why in errors) == [("s", "duplicate id"), ("x", "duplicate id")]
