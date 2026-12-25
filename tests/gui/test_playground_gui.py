"""Browser tests of the Try-it page (docs/playground.html) in headless Chrome.

Without the WASM engine the page runs ASE with EMT (demo mode); the tests marked engine need a build from docs/wasm/build.sh.
"""
import io
import os
import json
import math
import re
import time
from urllib.parse import quote

import pytest

pytest.importorskip("playwright")
from PIL import Image  # noqa: E402

from conftest import App, BOOT_MS, ROOT  # noqa: E402

WATER = "3\nwater\nO 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0\n"


def copper(n):
    """n x n x n fcc cells as extxyz; EMT knows Cu, the peapod's B and N it does not."""
    a = 3.61
    pos = [((i + b[0]) * a, (j + b[1]) * a, (k + b[2]) * a) for i in range(n) for j in range(n) for k in range(n)
           for b in ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))]
    head = f'Lattice="{n * a} 0 0 0 {n * a} 0 0 0 {n * a}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    return f"{len(pos)}\n{head}\n" + "".join("Cu %f %f %f\n" % p for p in pos)


def info(page):
    return page.inner_text("#s-info")


def load_text(page, text):
    page.locator("#build-box").evaluate("e => e.open = false")
    page.locator("details:has(#paste)").evaluate("e => e.open = true")      # a click would close it when an earlier test left it open
    page.fill("#paste", text)
    page.click("#paste-go")


def setf(page, key, value):
    page.fill(f'#t-form [data-key="{key}"] input', str(value))
    page.wait_for_timeout(600)          # the script template follows the form after a short delay


def pick_task(page, name):
    page.select_option("#task", name)
    page.wait_for_timeout(600)


def canvas_pixels(page):
    png = page.locator("#viewer canvas").first.screenshot()
    return Image.open(io.BytesIO(png)).convert("RGB")


def test_loads_without_errors(main, boot):
    page = main.wait()
    assert page.title().startswith("Try it")
    assert not page.is_visible("#gate")
    assert "C60" in info(page)
    boot["main"].page.wait_for_timeout(500)
    assert main.errors == []


def test_model_picker(main):
    page = main.wait()
    opts = page.eval_on_selector_all("#model option:not([disabled])", "o => o.map(x => x.value)")
    assert opts and not page.is_disabled("#model")
    assert page.input_value("#model") == opts[0]


def test_task_tabs(main):
    page = main.wait()
    tasks = page.eval_on_selector_all("#task option", "o => o.map(x => x.value)")
    assert tasks == ["single", "relax", "md", "neb", "saddle", "vibrations", "phonons", "elastic", "eos", "script"]
    seen = set()
    for t in tasks:
        page.select_option("#task", t)
        seen.add(page.inner_text("#t-text"))
        assert page.input_value("#task") == t
    assert len(seen) == len(tasks)
    page.select_option("#task", "relax")
    page.locator("#t-tabs").get_by_text("Code", exact=True).click()
    assert page.is_visible("#code")
    assert "optimize" in page.input_value("#code") or "BFGS" in page.input_value("#code")
    page.locator("#t-tabs").get_by_text("Settings", exact=True).click()
    assert page.is_visible("#t-form") and not page.is_visible("#code")
    page.select_option("#task", "md")


def test_builder_makes_atoms(main):
    page = main.wait()
    page.locator("#build-box").evaluate("e => e.open = true")
    assert page.locator("#build-go").count() == 0
    assert page.input_value("#b-kind") == "bulk"
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    page.select_option("#b-kind", "surface")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu64')", timeout=30000)
    assert "No structure" not in info(page)
    page.locator('#b-fields [data-key="layers"] input').fill("2")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    assert page.inner_text("#b-status") == "Building done."


ETHANOL = """
  OEChem

  9  8  0  0  0  0  0  0  0  0999 V2000
   -0.7516    0.0865    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.4600   -0.7821    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.8500    0.5000    0.5000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000    0.7000    0.9000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000    0.7000   -0.9000 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.4000   -1.4000    0.9000 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.4000   -1.4000   -0.9000 H   0  0  0  0  0  0  0  0  0  0  0  0
    1.4000   -0.2000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -2.6000    0.0000    0.5000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
  2  6  1  0  0  0  0
  2  7  1  0  0  0  0
  2  8  1  0  0  0  0
  3  9  1  0  0  0  0
M  END
"""


def field(page, key):
    return page.locator(f'#b-fields [data-key="{key}"] :is(input, select)')


def lattice(page):
    return field(page, "crystalstructure").input_value(), field(page, "a").input_value()


def typed(page, key, value):
    field(page, key).fill(str(value))
    page.wait_for_timeout(100)


@pytest.mark.parametrize("kind", ["bulk", "surface"])
def test_lattice_prefill(browser, site, kind):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", kind)
    assert lattice(page) == ("fcc", "3.61")
    assert field(page, "a").get_attribute("placeholder") == "estimated"
    for el, want in [("Si", ("diamond", "5.43")), ("Fe", ("bcc", "2.87")), ("Ti", ("hcp", "2.95"))]:
        typed(page, "name", el)
        assert lattice(page) == want, el
    typed(page, "name", "Cu")
    page.select_option('#b-fields [data-key="crystalstructure"] select', "bcc")
    assert lattice(page) == ("bcc", "")
    page.select_option('#b-fields [data-key="crystalstructure"] select', "fcc")
    assert lattice(page) == ("fcc", "3.61")
    typed(page, "a", "3.7")
    typed(page, "name", "Ni")
    assert lattice(page) == ("fcc", "3.7")
    typed(page, "name", "Sn")
    assert lattice(page)[1] == "3.7"
    app.close()


def test_lattice_compound_and_link(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", "bulk")
    typed(page, "name", "NaCl")
    assert lattice(page) == ("rocksalt", "5.64")
    typed(page, "name", "Si")
    assert lattice(page) == ("diamond", "5.43")
    typed(page, "name", "Pt")
    assert lattice(page) == ("fcc", "3.92")
    typed(page, "name", "Sn")
    assert lattice(page) == ("fcc", "")
    app.close()
    for a, want in [(4.0, "4"), ("", "")]:
        spec = quote(json.dumps({"s": {"kind": "bulk", "args": {"name": "Cu", "crystalstructure": "fcc", "a": a}}}))
        app = App(browser, site, f"#{spec}", viewport={"width": 1280, "height": 800})
        page = app.wait()
        assert lattice(page) == ("fcc", want)
        app.close()


def test_smiles_single_action(main):
    page = main.wait()
    page.route("**/pubchem.ncbi.nlm.nih.gov/**", lambda r: r.fulfill(status=200, body=ETHANOL, headers={"access-control-allow-origin": "*"}))
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", "smiles")
    btns = page.locator("#build-box button:visible")
    assert btns.count() == 1 and btns.first.inner_text() == "Generate 3D"
    page.click("#b-lookup")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('C2H6O')", timeout=60000)
    assert page.inner_text("#b-status") == "Building done."
    page.route("**/pubchem.ncbi.nlm.nih.gov/**", lambda r: r.fulfill(status=404, body="no"))
    page.route("**/cactus.nci.nih.gov/**", lambda r: r.fulfill(status=404, body="no"))
    page.fill('#b-fields input[type=text]', "C(C")
    page.press('#b-fields input[type=text]', "Enter")
    page.wait_for_function("document.getElementById('b-status').textContent.startsWith('Failed')", timeout=60000)
    assert page.is_visible("#error")


def test_example_loads(boot):
    page = boot["example"].wait()
    assert "C" in info(page) and "C60" not in info(page)
    assert page.is_visible("#viewer canvas")
    assert boot["example"].errors == []


def test_run_stop_reset(main):
    page = main.wait()
    load_text(page, copper(4))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu256')", timeout=30000)
    page.select_option("#task", "md")
    assert page.is_enabled("#run") and page.is_disabled("#stop")
    setf(page, "steps", "20000")
    page.click("#run")
    page.wait_for_function("!document.getElementById('stop').disabled", timeout=30000)
    assert page.is_disabled("#run")
    page.wait_for_function("document.getElementById('frame').max > 3", timeout=60000)
    page.click("#stop")
    page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=60000)
    assert page.is_disabled("#stop")
    assert 0 < int(page.get_attribute("#frame", "max")) < 1000
    # a short run finishes by itself
    setf(page, "steps", "10")
    page.click("#run")
    page.wait_for_function("document.getElementById('run-text').textContent.includes('Done')", timeout=60000)
    assert page.is_enabled("#run") and page.is_disabled("#stop")
    page.click("#reset")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('C60')", timeout=60000)
    assert page.input_value("#task") == "md"
    assert page.is_enabled("#run")


FCC_CU = 'Lattice="0 1.805 1.805 1.805 0 1.805 1.805 1.805 0" Properties=species:S:1:pos:R:3 pbc="T T T"'


def test_phonons_and_elastic_demo(main):
    page = main.wait()
    load_text(page, f"1\n{FCC_CU}\nCu 0 0 0\n")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu')", timeout=30000)
    pick_task(page, "phonons")
    setf(page, "supercell", 3)
    page.click("#run")
    page.wait_for_function("!document.getElementById('ph').hidden", timeout=BOOT_MS)
    assert page.locator("#ph-plot polyline.pl-branch").count() == 3
    assert page.locator("#ph-plot .pl-grid text", has_text="Γ").count() >= 1
    assert page.locator("#ph-plot .pl-grid text", has_text="K|U").count() == 1
    pick_task(page, "elastic")
    page.click("#run")
    page.wait_for_function("!document.getElementById('el').hidden", timeout=BOOT_MS)
    assert page.locator("#el-matrix tbody tr").count() == 6
    assert "C11" in page.inner_text("#el-table")
    assert main.errors == []


def test_preparing_indicator_demo(main):
    page = main.wait()
    load_text(page, f"1\n{FCC_CU}\nCu 0 0 0\n")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu')", timeout=30000)
    pick_task(page, "phonons")
    setf(page, "supercell", 2)
    page.get_by_role("tab", name="Code").click()
    code = page.input_value("#code")
    slow = "import time\n_an = ph.analyse\nph.analyse = lambda *a, **k: (time.sleep(1.5), _an(*a, **k))[1]\n"
    page.fill("#code", code.replace("report_phonons(", slow + "report_phonons(", 1))
    page.click("#run")
    page.wait_for_function(
        "document.getElementById('run-text').textContent.includes('Preparing') && document.getElementById('run-bar').classList.contains('indet') && !document.getElementById('run-bar').hidden",
        timeout=BOOT_MS)
    assert page.evaluate("document.getElementById('ph').hidden")
    page.wait_for_function("!document.getElementById('ph').hidden", timeout=BOOT_MS)
    assert page.evaluate("document.getElementById('run-bar').hidden")
    assert "Preparing" not in page.inner_text("#run-text")
    assert main.errors == []


def test_saddle_preset_demo(boot):
    app = boot["saddle"]
    page = app.wait()
    assert page.input_value("#task") == "saddle"
    assert "MinModeTranslate" in page.input_value("#code")
    page.click("#run")
    page.wait_for_function("!document.getElementById('sa').hidden", timeout=BOOT_MS)
    text = page.inner_text("#sa-table")
    assert "converged after" in text and "not converged" not in text
    assert page.locator("#sa-table tr", has_text="Negative modes").locator("td").inner_text().startswith("1 ")
    assert float(page.locator("#sa-table tr", has_text="Lowest eigenvalue").locator("td").inner_text().split()[0]) < 0
    assert page.locator("#plots svg, #plots canvas").count() >= 1
    with page.expect_download() as d:
        page.click("#sa-csv")
    assert d.value.suggested_filename == "saddle.csv"
    assert app.errors == []


def test_viewer_renders(main):
    page = main.wait()
    page.wait_for_timeout(500)
    img = canvas_pixels(page)
    assert img.width > 100 and img.height > 100
    assert len(img.getcolors(maxcolors=1 << 20)) > 20, "canvas looks blank"


def test_large_cell_fits_the_view(main):
    """The initial fit must hold the whole cell box in perspective and orthographic view, at any rotation."""
    import numpy as np
    page = main.wait()
    a, b = 5.43, [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0), (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)]
    pos = [((i + x) * a, (j + y) * a, (k + z) * a) for i in range(6) for j in range(6) for k in range(6) for x, y, z in b]
    head = f'Lattice="{6 * a} 0 0 0 {6 * a} 0 0 0 {6 * a}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    load_text(page, f"{len(pos)}\n{head}\n" + "".join("Si %f %f %f\n" % p for p in pos))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Si1728')", timeout=30000)
    if page.get_attribute("#v-cell", "aria-pressed") != "true":
        page.click("#v-cell")
    box = page.locator("#viewer canvas").first.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    for ortho in (False, True):
        if ortho:
            page.locator("#viewer canvas").first.focus()
            page.keyboard.press("o")
        for _ in range(3):
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 90, cy + 40, steps=6)
            page.mouse.up()
            page.wait_for_timeout(1500)
            px = np.asarray(canvas_pixels(page)).astype(int)
            ink = np.abs(px - px[-3, -3]).sum(2) > 12
            ink[:50, :200] = False          # the Reset view and Ortho buttons
            edge = [ink[6:9].sum(), ink[-9:-6].sum(), ink[5:-5, 6:9].sum(), ink[5:-5, -9:-6].sum()]   # a band just inside the border
            assert ink.sum() > 5000 and max(edge) == 0, (ortho, edge)
    page.keyboard.press("o")


def test_export_notebook_and_py(main):
    import ast
    import base64
    page = main.wait()
    load_text(page, copper(2))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    pick_task(page, "relax")
    with page.expect_download() as d:
        page.click("#export-ipynb")
    assert d.value.suggested_filename == "ilmlip_Cu32_relax.ipynb"
    nb = json.loads(open(d.value.path()).read())
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 3
    ast.parse("".join(nb["cells"][1]["source"]) + "\n" + "".join(nb["cells"][2]["source"]))
    assert "EMT()" in "".join(nb["cells"][1]["source"]) and "FrechetCellFilter" not in "".join(nb["cells"][2]["source"])
    head = nb["cells"][0]
    assert "attachment:viewer.png" in "".join(head["source"]) and "Open this exact setup in the browser: [link](http" in "".join(head["source"])
    png = Image.open(io.BytesIO(base64.b64decode(head["attachments"]["viewer.png"]["image/png"])))
    assert 100 < png.width <= 900 and len(png.convert("RGB").getcolors(maxcolors=1 << 20)) > 20
    with page.expect_download() as d:
        page.click("#export-py")
    assert d.value.suggested_filename == "ilmlip_Cu32_relax.py"
    ast.parse(open(d.value.path()).read())


@pytest.mark.parametrize("size", [(390, 844), (700, 800)])
def test_narrow_page_scrolls_with_the_wheel(main, size):
    page = main.wait()
    page.set_viewport_size({"width": size[0], "height": size[1]})
    for x, y in ((size[0] // 2, 120), (size[0] // 2, size[1] - 60)):
        page.evaluate("scrollTo(0, 0)")
        page.mouse.move(x, y)
        page.mouse.wheel(0, 400)
        page.wait_for_function("scrollY > 100", timeout=5000)
    page.set_viewport_size({"width": 1280, "height": 800})


def test_light_and_dark(main):
    page = main.wait()

    def look():
        page.wait_for_timeout(600)
        bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
        px = list(canvas_pixels(page).convert("L").getdata())
        return bg, sum(px) / len(px)

    page.emulate_media(color_scheme="light")
    light = look()
    page.emulate_media(color_scheme="dark")
    dark = look()
    page.emulate_media(color_scheme="light")
    assert light[0] != dark[0]
    assert dark[1] < light[1] - 20, (light, dark)


def test_glide_stops(main):
    page = main.wait()
    box = page.locator("#viewer canvas").first.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx - 80, cy)
    page.mouse.down()
    page.mouse.move(cx - 20, cy + 10, steps=3)
    page.mouse.move(cx + 120, cy + 30, steps=3)
    page.mouse.up()
    page.wait_for_timeout(2000)
    a = page.evaluate("window.__raf")
    page.wait_for_timeout(500)
    b = page.evaluate("window.__raf")
    assert b - a <= 2, f"{b - a} animation frames after 2 s: the view keeps moving"


def test_hash_round_trip(boot):
    page = boot["link"].wait()
    assert page.input_value("#task") == "relax"
    assert page.input_value('#t-form [data-key="fmax"] input') == "0.123"
    assert page.input_value('#t-form [data-key="optimizer"] select') == "FIRE"
    page.select_option('#t-form [data-key="optimizer"] select', "LBFGS")
    page.select_option("#task", "eos")
    page.wait_for_function("location.hash.length > 1 && decodeURIComponent(location.hash).includes('\"t\":\"eos\"')", timeout=5000)
    assert boot["link"].errors == []
    page.reload()
    page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
    assert page.input_value("#task") == "eos"


def test_exported_link_restores_setup(browser, site, main):
    page = main.wait()
    load_text(page, copper(1))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu4')", timeout=30000)
    pick_task(page, "md")
    page.select_option('#t-form [data-key="ensemble"] select', "bussi")
    setf(page, "temperature", 777)
    with page.expect_download() as d:
        page.click("#export-ipynb")
    src = "".join(json.loads(open(d.value.path()).read())["cells"][0]["source"])
    m = re.search(r"Open this exact setup in the browser: \[link\]\((\S+?)\)(?:\s|$)", src)
    assert m and "#" in m.group(1) and "(" not in m.group(1)
    app = App(browser, site, "#" + m.group(1).split("#", 1)[1], viewport={"width": 1280, "height": 800})
    try:
        p2 = app.wait()
        assert "Cu4" in info(p2) and p2.input_value("#task") == "md"
        assert p2.input_value('#t-form [data-key="ensemble"] select') == "bussi"
        assert p2.input_value('#t-form [data-key="temperature"] input') == "777"
        assert app.errors == []
    finally:
        app.close()


def test_hostile_hash_is_inert(boot):
    page = boot["hostile"].wait()
    page.wait_for_timeout(1000)
    assert page.evaluate("window.__pwned") is None
    assert not [e for e in boot["hostile"].errors if e.startswith("dialog")]
    assert page.locator("img[src='x']").count() == 0
    assert page.locator("#viewer").count() == 1 and page.is_enabled("#run")
    assert page.inner_text("#c-warn").strip()           # code from a link is flagged


def test_mobile_layout(boot):
    page = boot["mobile"].wait()
    w = page.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
    assert w[0] <= w[1], f"horizontal overflow: {w}"
    assert page.is_visible("#viewer") and page.is_visible("#run")
    for sel in ("#run", "#model", "#task"):
        box = page.locator(sel).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= w[1] + 1, sel


def test_mobile_bars_scroll_with_page(boot):
    page = boot["mobile"].wait()
    pos = page.evaluate("['.runbar', '#scrub', '#ctl'].map(s => getComputedStyle(document.querySelector(s)).position)")
    assert "sticky" not in pos and "fixed" not in pos, pos
    assert page.evaluate("getComputedStyle(document.querySelector('#ctl')).overflowY") == "visible"


def test_own_checkpoint_converts_in_the_worker(browser, site):
    ck = os.environ.get("ILMLIP_OWN_PT")
    if not ck:
        pytest.skip("set ILMLIP_OWN_PT to a fine-tuned .pt checkpoint")
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    with page.expect_file_chooser() as fc:
        page.select_option("#model", "__own__")
    fc.value.set_files(ck)
    name = "Own: " + os.path.basename(ck)[:-3]
    page.wait_for_function(f"document.getElementById('model').value === {json.dumps(name)}", timeout=BOOT_MS)
    assert "4.8 MB" in page.inner_text("#model")
    assert app.errors == []
    app.close()


@pytest.mark.engine
class TestEngine:
    @pytest.fixture(scope="class")
    def eng(self, browser, site):
        app = App(browser, site, viewport={"width": 1280, "height": 800})
        page = app.wait()
        yield app, page
        app.close()

    def pick(self, page, name):
        page.select_option("#model", name)
        page.wait_for_function(f"document.getElementById('model').value === '{name}' && !document.getElementById('model').disabled", timeout=BOOT_MS)

    def test_models_listed(self, eng):
        app, page = eng
        opts = page.eval_on_selector_all("#model option:not([disabled])", "o => o.map(x => x.value)")
        assert "OAM-XS-omat" in opts and "OMOL-XS" in opts
        assert len(opts) > 9, "advanced models are missing"
        assert "demo mode" not in page.inner_html("#model")

    def test_full_element_range_shown(self, eng):
        app, page = eng
        for name, n in (("OAM-XS-omat", 89), ("MATPES-PBE-S", 89), ("OMOL-XS", 83), ("SOLIDACID-S", 19)):
            self.pick(page, name)
            page.wait_for_function(f"document.getElementById('m-el-sum').textContent.startsWith('{n} elements')", timeout=BOOT_MS)
            assert page.locator("#m-el-list i:not(.off)").count() == n
        assert page.locator("#m-el-list i.off[title='Fm: not covered']").count() == 1
        assert "OAM-XXL-omat" in page.eval_on_selector_all("#model option:not([disabled])", "o => o.map(x => x.value)")

    def test_own_model_file(self, eng, tmp_path):
        app, page = eng
        own = tmp_path / "mine.bin"
        own.write_bytes((ROOT / "docs/assets/playground/models/OAM-XS-omat.bin").read_bytes())
        with page.expect_file_chooser() as fc:
            page.select_option("#model", "__own__")
        fc.value.set_files(str(own))
        page.wait_for_function("document.getElementById('model').value === 'Own: mine'", timeout=BOOT_MS)
        page.wait_for_function("document.getElementById('m-el-sum').textContent.startsWith('89 elements')", timeout=BOOT_MS)
        assert "with stress" in page.inner_text("#m-info")
        page.locator("#build-box").evaluate("e => e.open = true")
        page.select_option("#b-kind", "bulk")
        page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=60000)
        pick_task(page, "md")
        setf(page, "steps", "10")
        page.click("#run")
        page.wait_for_function("document.getElementById('stop').disabled === false", timeout=60000)
        page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
        assert page.locator("#props tr").count() > 0
        assert app.errors == []

    def test_own_checkpoint_is_converted_in_the_page(self, eng):
        ck = os.environ.get("ILMLIP_OWN_PT")
        if not ck:
            pytest.skip("set ILMLIP_OWN_PT to a fine-tuned .pt checkpoint")
        app, page = eng
        with page.expect_file_chooser() as fc:
            page.select_option("#model", "__own__")
        fc.value.set_files(ck)
        name = "Own: " + os.path.basename(ck)[:-3]
        page.wait_for_function(f"document.getElementById('model').value === {json.dumps(name)}", timeout=BOOT_MS)
        page.wait_for_function("/elements/.test(document.getElementById('m-el-sum').textContent)", timeout=BOOT_MS)
        assert "with stress" in page.inner_text("#m-info")
        assert app.errors == []

    def test_md_xs(self, eng):
        app, page = eng
        self.pick(page, "OAM-XS-omat")
        page.locator("#build-box").evaluate("e => e.open = true")
        page.select_option("#b-kind", "bulk")
        page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=60000)
        pick_task(page, "md")
        setf(page, "steps", "20")
        setf(page, "every", "2")
        page.click("#run")
        page.wait_for_function("document.getElementById('stop').disabled === false", timeout=60000)
        page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
        assert int(page.get_attribute("#frame", "max")) >= 5
        assert page.locator("#props tr").count() > 0
        assert "eV" in page.inner_text("#props") or "energy" in page.inner_text("#props").lower()
        assert app.errors == []

    def test_eos(self, eng):
        app, page = eng
        self.pick(page, "OAM-XS-omat")
        pick_task(page, "eos")
        page.click("#run")
        page.wait_for_function("!document.getElementById('eos').hidden", timeout=BOOT_MS)
        page.wait_for_function("document.querySelectorAll('#eos-table tr').length > 2", timeout=BOOT_MS)
        assert page.locator("#eos-plot svg, #eos-plot canvas").count() > 0

    def test_vibrations_water(self, eng):
        app, page = eng
        self.pick(page, "OMOL-XS")
        load_text(page, WATER)
        page.wait_for_function("document.getElementById('s-info').textContent.includes('H2O')", timeout=60000)
        pick_task(page, "vibrations")
        page.click("#run")
        page.wait_for_function("!document.getElementById('vib').hidden", timeout=BOOT_MS)
        rows = page.locator("#vib-table tbody tr")
        assert rows.count() == 9
        top = float(rows.nth(8).locator("td").nth(1).inner_text())
        assert 3000 < top < 4200, top        # O-H stretch

    def code_run(self, page, code):
        pick_task(page, "single")
        page.get_by_role("tab", name="Code").click()
        page.fill("#code", code)
        page.click("#run")

    def test_code_pt_loads_advanced(self, eng):
        app, page = eng
        self.pick(page, "OAM-XS-omat")
        load_text(page, copper(1))
        page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu4')", timeout=60000)
        seen = page.evaluate("window._advShown = false; new MutationObserver(() => { if (!document.getElementById('adv').hidden) window._advShown = true; })"
                             ".observe(document.getElementById('adv'), {attributes: true}); 0")
        self.code_run(page, "from ase.build import fcc111\nfrom ase.md.verlet import VelocityVerlet\n"
                            "atoms = fcc111('Pt', (2, 2, 2), vacuum=6)\natoms.calc = calc\n"
                            "dyn = VelocityVerlet(atoms, 1.0)\ndyn.attach(lambda: emit(atoms), interval=1)\ndyn.run(3)\n")
        page.wait_for_function("window._advShown", timeout=BOOT_MS)
        page.wait_for_function("document.getElementById('adv').hidden && document.getElementById('run')?.disabled === false "
                               "&& document.getElementById('run-text').textContent === 'Done.'", timeout=BOOT_MS)
        assert page.is_hidden("#error")
        assert page.locator("#props tr", has_text="Atoms").inner_text().split()[-1] == "8"      # the Pt slab, not the Cu cell
        assert app.errors == []

    def test_untrained_element_refused(self, eng):
        app, page = eng
        self.pick(page, "OAM-XS-omat")
        load_text(page, "2\n\nFm 0 0 0\nFm 0 0 2.5\n")
        page.wait_for_function("document.getElementById('s-info').textContent.includes('Fm2')", timeout=60000)
        assert "does not cover Fm" in page.inner_text("#s-warn")
        pick_task(page, "single")
        page.click("#run")
        page.wait_for_function("!document.getElementById('error').hidden", timeout=BOOT_MS)
        assert "does not cover Fm" in page.inner_text("#error") and page.is_hidden("#adv")
        self.code_run(page, "from ase import Atoms\natoms = Atoms('Fm2', positions=[(0, 0, 0), (0, 0, 2.5)])\n"
                            "atoms.calc = calc\natoms.get_potential_energy()\n")
        page.wait_for_function("document.getElementById('error').textContent.includes('does not cover Fm')", timeout=BOOT_MS)
        assert page.is_hidden("#adv")
        load_text(page, copper(1))
        page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu4')", timeout=60000)
        self.code_run(page, "from ase.build import bulk\natoms = bulk('Cu', cubic=True)\natoms.calc = calc\n"
                            "print(atoms.get_potential_energy())\n")
        page.wait_for_function("document.getElementById('run-text').textContent === 'Done.'", timeout=BOOT_MS)
        assert page.is_hidden("#error")

    def test_code_uncovered_element_no_loop(self, eng):
        app, page = eng
        self.pick(page, "OAM-XS-omat")
        self.code_run(page, "from ase import Atoms\natoms = Atoms('Og2', positions=[(0, 0, 0), (0, 0, 2.5)])\n"
                            "atoms.calc = calc\natoms.get_potential_energy()\n")
        page.wait_for_function("!document.getElementById('error').hidden", timeout=BOOT_MS)
        assert "Og" in page.inner_text("#error") and page.is_hidden("#adv")
        assert not page.is_disabled("#run")


def test_phonons_reduce_supercell_to_primitive(main):
    page = main.wait()
    a = 3.61
    pos = [((i + b[0]) * a, b[1] * a, b[2] * a) for i in range(2) for b in ((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0))]
    head = f'Lattice="{2 * a} 0 0 0 {a} 0 0 0 {a}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    load_text(page, f"8\n{head}\n" + "".join("Cu %f %f %f\n" % p for p in pos))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu8')", timeout=30000)
    pick_task(page, "phonons")
    setf(page, "supercell", 3)
    page.click("#run")
    page.wait_for_function("!document.getElementById('ph').hidden", timeout=BOOT_MS)
    assert page.locator("#ph-plot polyline.pl-branch").count() == 3
    assert "8 -> 1" in page.inner_text("#ph-note")
    assert "1 atom, " in info(page) and "primitive cell" in info(page)
    assert page.locator("#props tr", has_text="Atoms").inner_text().split()[-1] == "1"
    assert main.errors == []


def prim_box(page):
    return page.locator('#t-form [data-key="primitive"] input')


def prim_agrees(page, want):
    page.wait_for_timeout(700)
    assert prim_box(page).is_checked() is want
    assert ("primitive_cell(atoms)" in page.input_value("#code")) is want


def test_build_default_is_bulk(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    assert page.input_value("#b-kind") == "bulk"
    page.locator("#build-box").evaluate("e => e.open = true")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    assert page.input_value("#b-kind") == "bulk"
    assert app.errors == []
    app.close()
    spec = quote(json.dumps({"s": {"kind": "surface", "args": {"name": "Cu", "crystalstructure": "fcc", "miller": [1, 1, 1], "layers": 2, "size": [2, 2], "vacuum": 8}}}))
    app = App(browser, site, f"#{spec}", viewport={"width": 1280, "height": 800})
    page = app.wait()
    assert page.input_value("#b-kind") == "surface"
    app.close()


def test_primitive_checkbox_is_deterministic(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    pick_task(page, "phonons")
    prim_agrees(page, True)
    prim_box(page).click()
    prim_agrees(page, False)
    pick_task(page, "md")
    pick_task(page, "phonons")
    prim_agrees(page, False)
    load_text(page, copper(1))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu4')", timeout=30000)
    prim_agrees(page, True)
    prim_box(page).click()
    page.wait_for_timeout(600)          # the link follows the form after a short delay
    page.reload()
    page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
    prim_agrees(page, False)
    page.click("#reset")
    page.wait_for_function("document.getElementById('reset')?.disabled === false", timeout=60000)
    pick_task(page, "phonons")
    prim_agrees(page, True)
    page.goto(app.url.split("#")[0] + "?example=cu-phonons")
    page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
    prim_agrees(page, True)
    assert app.errors == []
    app.close()


CHAIN = "6\nchain\nC 0 0 0\nC 1.5 0 0.1\nO 2.1 1.2 0.5\nH 2.0 -0.9 -0.8\nH -0.6 0.9 0.4\nN 1.0 0.5 -1.5\n"


def small_atoms(page):
    page.select_option("#v-style", "wireframe")      # small balls: a click on an atom's centre cannot hit its neighbour
    page.evaluate("window.__pg.viewer.resetView()")
    page.wait_for_timeout(300)


def atom_xy(page, i):
    x, y = page.evaluate(f"window.__pg.viewer.project({i})")
    page.locator("#viewer canvas").first.scroll_into_view_if_needed()
    x, y = page.evaluate(f"window.__pg.viewer.project({i})")
    box = page.locator("#viewer canvas").first.bounding_box()
    return box["x"] + x, box["y"] + y


def click_atom(page, i, shift=False):
    x, y = atom_xy(page, i)
    page.mouse.move(x, y)
    if shift:
        page.keyboard.down("Shift")
    page.mouse.down()
    page.mouse.up()
    if shift:
        page.keyboard.up("Shift")


def dihedral(q):
    """Dihedral angle in degrees of four points."""
    sub = lambda u, v: [a - b for a, b in zip(u, v)]
    dot = lambda u, v: sum(a * b for a, b in zip(u, v))
    b0, b1, b2 = sub(q[0], q[1]), sub(q[2], q[1]), sub(q[3], q[2])
    n = dot(b1, b1) ** .5
    b1 = [a / n for a in b1]
    v = [a - dot(b0, b1) * c for a, c in zip(b0, b1)]
    w = [a - dot(b2, b1) * c for a, c in zip(b2, b1)]
    cross = [b1[1] * v[2] - b1[2] * v[1], b1[2] * v[0] - b1[0] * v[2], b1[0] * v[1] - b1[1] * v[0]]
    return math.degrees(math.atan2(dot(cross, w), dot(v, w)))


def test_dihedral_label(main):
    page = main.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    small_atoms(page)
    click_atom(page, 3)
    for i in (0, 1, 2):
        click_atom(page, i, shift=True)
    page.wait_for_timeout(300)
    lab = page.locator("#viewer .mv-m").inner_text()
    p = page.evaluate("window.__pg.viewer.positions()")
    want = dihedral([p[3 * i:3 * i + 3] for i in (3, 0, 1, 2)])
    got = float(lab.rstrip("°"))
    assert abs((got - want + 180) % 360 - 180) < 1, (lab, want)
    click_atom(page, 4, shift=True)      # five atoms: no measurement
    page.wait_for_timeout(300)
    assert not page.locator("#viewer .mv-m").is_visible()


def test_move_selection_and_undo(main):
    page = main.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    small_atoms(page)
    before = page.evaluate("window.__pg.initial.positions ? Array.from(window.__pg.initial.positions) : null")
    click_atom(page, 0)
    click_atom(page, 1, shift=True)
    x0, y0 = atom_xy(page, 0)
    p0 = page.evaluate("window.__pg.viewer.project(0)")
    page.keyboard.down("Control")
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x0 + 20, y0 + 5, steps=4)
    page.mouse.move(x0 + 40, y0 + 10, steps=4)
    page.mouse.up()
    page.keyboard.up("Control")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('edited')", timeout=30000)
    p1 = page.evaluate("window.__pg.viewer.project(0)")
    assert abs(p1[0] - p0[0] - 40) < 3 and abs(p1[1] - p0[1] - 10) < 3, (p0, p1)
    after = page.evaluate("Array.from(window.__pg.initial.positions)")
    assert abs(after[0] - before[0]) + abs(after[1] - before[1]) + abs(after[2] - before[2]) > 0.1
    d = [after[k] - before[k] for k in range(6)]
    assert max(abs(d[k] - d[k + 3]) for k in range(3)) < 1e-3          # rigid
    assert max(abs(after[k] - before[k]) for k in range(6, 18)) < 1e-4  # others stay
    assert page.evaluate("window.__pg.initial.positions.length") == len(before)
    page.locator("#viewer canvas").first.focus()
    page.keyboard.press("Control+z")
    page.wait_for_function("!document.getElementById('s-info').textContent.includes('edited')", timeout=30000)
    back = page.evaluate("Array.from(window.__pg.initial.positions)")
    assert max(abs(a - b) for a, b in zip(back, before)) < 1e-4
    assert not main.errors, main.errors


@pytest.mark.parametrize("mod", ["Control", "Meta", "Alt"])
def test_move_modifiers_and_right_pan(main, mod):
    page = main.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    small_atoms(page)
    click_atom(page, 0)
    click_atom(page, 1, shift=True)
    page.evaluate("window.__cm = []; document.querySelector('#viewer canvas').addEventListener('contextmenu', (e) => window.__cm.push(e.defaultPrevented))")
    x0, y0 = atom_xy(page, 0)
    p0 = page.evaluate("window.__pg.viewer.project(0)")
    page.keyboard.down(mod)
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x0 + 30, y0 + 8, steps=5)
    page.mouse.up()
    page.keyboard.up(mod)
    page.wait_for_function("document.getElementById('s-info').textContent.includes('edited')", timeout=30000)
    p1 = page.evaluate("window.__pg.viewer.project(0)")
    assert abs(p1[0] - p0[0] - 30) < 3 and abs(p1[1] - p0[1] - 8) < 3, (mod, p0, p1)
    # right button + Ctrl also moves
    page.keyboard.down("Control")
    page.mouse.move(x0 + 30, y0 + 8)
    page.mouse.down(button="right")
    page.mouse.move(x0 + 50, y0 + 8, steps=4)
    page.mouse.up(button="right")
    page.keyboard.up("Control")
    page.wait_for_function("window.__pg.undo?.length === 2", timeout=30000)  # the reload rounds the positions
    p2 = page.evaluate("window.__pg.viewer.project(0)")
    assert abs(p2[0] - p1[0] - 20) < 3, (p1, p2)
    # a plain right drag pans: the selection does not move in space, the view does
    s0 = page.evaluate("window.__pg.viewer.positions()")
    page.mouse.move(x0 + 100, y0 + 100)
    page.mouse.down(button="right")
    page.mouse.move(x0 + 140, y0 + 100, steps=4)
    page.mouse.up(button="right")
    p3 = page.evaluate("window.__pg.viewer.project(0)")
    assert abs(p3[0] - p2[0] - 40) < 3
    assert page.evaluate("window.__pg.viewer.positions()") == s0
    assert page.evaluate("window.__cm").count(False) == 0 and len(page.evaluate("window.__cm")) >= 2
    assert not main.errors, main.errors


def si_block(n, a=5.431, vac=2.0):
    base = [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5), (.25, .25, .25), (.75, .75, .25), (.75, .25, .75), (.25, .75, .75)]
    pos = [((i + q[0]) * a, (j + q[1]) * a, (k + q[2]) * a) for i in range(n) for j in range(n) for k in range(n) for q in base]
    L = n * a * vac
    head = f'Lattice="{L} 0 0 0 {L} 0 0 0 {L}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    return f"{len(pos)}\n{head}\n" + "".join("Si %f %f %f\n" % p for p in pos)


def test_cell_is_not_clipped_after_late_toggle(main):
    """The near/far planes follow the atoms and cell as drawn now: a cell shown after the fit, or a bigger structure after a small one, is not cut."""
    page = main.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    load_text(page, si_block(2, vac=8))
    page.wait_for_function("window.__pg.initial?.numbers.length === 64", timeout=30000)
    v = "window.__pg.viewer"
    page.evaluate(f"{v}.showCell(false); {v}.resetView()")
    page.wait_for_timeout(400)
    page.evaluate(f"{v}.showCell(true)")      # eight times as wide as the atoms, and not part of the fit
    L = 8 * 2 * 5.431
    g = [(i + 0.5) / 4 * L for i in range(4)]
    centres = [[(s_ * L if a == k else g[i if a == (k + 1) % 3 else j]) for a in range(3)] for k in range(3) for s_ in (0, 1) for i in range(4) for j in range(4)]
    canvas = page.locator("#viewer canvas").first
    box = canvas.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    checked = 0
    for ortho in (False, True):
        page.evaluate(f"{v}.setOrthographic({str(ortho).lower()})")
        for dx, dy in [(0, 0), (120, 50), (160, -90), (-220, 130)]:
            if dx or dy:
                page.mouse.move(cx, cy)
                page.mouse.down()
                page.mouse.move(cx + dx, cy + dy, steps=5)
                page.wait_for_timeout(250)      # no glide
                page.mouse.up()
            page.wait_for_timeout(500)
            img = Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")
            bg = tuple(int(u) for u in re.findall(r"\d+", page.evaluate("getComputedStyle(document.getElementById('viewer')).getPropertyValue('--mv-bg')"))[:3])
            for c in centres:
                x, y = page.evaluate(f"{v}.project({c})")
                if 5 < x < img.width - 5 and 5 < y < img.height - 5:
                    checked += 1
                    assert img.getpixel((int(x), int(y))) != bg, (ortho, dx, dy, c, "face centre is background: clipped")
    assert checked >= 40
    assert not main.errors, main.errors


def test_move_selection_after_a_run(main):
    """Ctrl+drag edits the frame on show after a run too, wherever the drag starts."""
    page = main.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    pick_task(page, "md")
    setf(page, "steps", "30")
    page.click("#run")
    page.wait_for_function("window.__pg.nframes > 1", timeout=BOOT_MS)
    page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
    small_atoms(page)
    page.wait_for_timeout(1000)
    page.evaluate("window.__pg.viewer.pause(); window.__pg.viewer.setFrame(0)")      # the atoms of a long run can leave the view
    click_atom(page, 0)
    click_atom(page, 1, shift=True)
    page.wait_for_timeout(300)
    assert page.locator("#viewer .mv-m").is_visible()      # two atoms selected
    before = page.evaluate("window.__pg.viewer.positions()")
    box = page.locator("#viewer canvas").first.bounding_box()
    sx, sy = box["x"] + box["width"] - 40, box["y"] + box["height"] - 40      # empty space
    page.keyboard.down("Control")
    page.mouse.move(sx, sy)
    page.mouse.down()
    for k in range(1, 41):
        page.mouse.move(sx - k, sy - k / 4)
    page.mouse.up()
    page.keyboard.up("Control")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('edited')", timeout=30000)
    after = page.evaluate("window.__pg.viewer.positions()")      # the view may refit, so compare in space
    d = [after[k] - before[k] for k in range(6)]
    assert max(abs(u) for u in d[:3]) > 0.1, (before[:6], after[:6], page.inner_text("#s-info"))
    assert max(abs(d[k] - d[k + 3]) for k in range(3)) < 1e-3
    assert max(abs(after[k] - before[k]) for k in range(6, 18)) < 1e-4
    assert page.evaluate("window.__pg.nframes") <= 1
    assert not main.errors, main.errors


def test_cell_option_follows_periodicity(main):
    page = main.wait()
    pick_task(page, "relax")
    load_text(page, WATER)
    page.wait_for_function("window.__pg.initial?.numbers.length === 3", timeout=30000)
    box = page.locator('#t-form [data-key="cell"] input')
    note = page.locator('#t-form [data-key="cell"] small')
    assert box.is_disabled() and not box.is_checked()
    assert "add vacuum" in note.inner_text()
    boxed = WATER.replace("water", 'Lattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3 pbc="F F F"', 1)
    load_text(page, boxed)
    page.wait_for_function("!document.querySelector('#t-form [data-key=\"cell\"] input')?.disabled", timeout=30000)
    assert "non-periodic" in info(page)
    box.check()
    page.wait_for_timeout(600)
    assert "treated as periodic" in note.inner_text()
    page.locator("#t-tabs").get_by_text("Code", exact=True).click()
    assert "atoms.pbc = True" in page.input_value("#code")
    page.locator("#t-tabs").get_by_text("Settings", exact=True).click()
    load_text(page, copper(1))
    page.wait_for_function("window.__pg.initial?.numbers.length === 4", timeout=30000)
    assert box.is_enabled() and "treated as periodic" not in note.inner_text()
