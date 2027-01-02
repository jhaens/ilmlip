"""Browser tests of the Try-it page (docs/playground.html) in headless Chrome.

Without the WASM engine the page runs ASE with EMT (demo mode); the tests marked engine need a build from docs/wasm/build.sh.
"""
import base64
import io
import json
import math
import os
import re
import time
import zlib
from urllib.parse import quote, unquote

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


def link(page, url=None):
    """The settings behind the # of the page or of url: "z." + deflated JSON in base64url, or the older percent-encoded JSON."""
    h = url.split("#", 1)[1] if url else page.evaluate("location.hash.slice(1)")
    if h.startswith("z."):
        return json.loads(zlib.decompress(base64.urlsafe_b64decode(h[2:] + "=" * (-len(h[2:]) % 4)), -15))
    return json.loads(unquote(h) or "{}")


def wait_link(page, ok, timeout=30):
    end = time.time() + timeout
    while not ok(link(page)):
        assert time.time() < end, link(page)
        page.wait_for_timeout(100)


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


def test_intro_runs_at_300_k(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    temp = '#t-form [data-key="temperature"] input'
    page = app.wait()
    assert page.input_value(temp) == "300" and "300 K" in page.inner_text("#run-text")
    load_text(page, WATER)
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    assert page.input_value(temp) == "300"
    setf(page, "temperature", 777)
    page.click("#reset")
    page.wait_for_function("document.querySelector('#t-form [data-key=temperature] input').value === '300'", timeout=30000)
    app.close()


def test_task_tabs(main):
    page = main.wait()
    tasks = page.eval_on_selector_all("#task option", "o => o.filter(x => !x.hidden).map(x => x.value)")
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


def al_adatom():
    """Al(100) slab with the two bottom layers fixed and an adatom between two hollow sites, as extxyz."""
    a, n = 4.05, 3
    d = a / math.sqrt(2)
    rows = [("F" if k < 2 else "T", (i + (k % 2) / 2) * d, (j + (k % 2) / 2) * d, k * a / 2)
            for k in range(3) for i in range(n) for j in range(n)] + [("T", 0.8 * d, 0.5 * d, a + 1.8)]
    head = f'Lattice="{n * d} 0 0 0 {n * d} 0 0 0 20" Properties=species:S:1:pos:R:3:move_mask:L:1 pbc="T T F"'
    return f"{len(rows)}\n{head}\n" + "".join(f"Al {x:.4f} {y:.4f} {z:.4f} {m}\n" for m, x, y, z in rows)


def test_saddle_and_primitive_checkbox(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    # off the mirror line of the bridge: on it, there is no force across it to lead off a higher-order point
    d = 4.05 / 2**.5
    load_text(page, al_adatom().replace(f"{0.5 * d:.4f} {4.05 + 1.8:.4f}", f"{0.75 * d:.4f} {4.05 + 1.8:.4f}"))
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Al28')", timeout=30000)
    pick_task(page, "saddle")
    assert page.input_value("#task") == "saddle"
    assert "prfo(atoms" in page.input_value("#code")
    page.click("#run")
    page.wait_for_function("!document.getElementById('sa').hidden", timeout=BOOT_MS)
    text = page.inner_text("#sa-table")
    assert "converged after" in text and "not converged" not in text
    assert page.locator("#sa-table tr", has_text="Negative modes").locator("td").inner_text().startswith("1 ")
    assert float(page.locator("#sa-table tr", has_text="Lowest eigenvalue").locator("td").inner_text().split()[0]) < 0
    assert page.locator("#sa-table tr", has_text="Imaginary frequency").locator("td").inner_text().endswith("i cm⁻¹")
    saddle = page.evaluate("Array.from(window.__pg.last.positions)")
    page.click("#sa-mode")
    # the mode animates: the shown atoms change, the fixed ones do not
    page.wait_for_function("s => window.__pg.viewer.positions().some((x, i) => Math.abs(x - s[i]) > 0.1)", arg=saddle)
    if os.environ.get("ILMLIP_SHOT"):
        page.screenshot(path=os.environ["ILMLIP_SHOT"])
    assert page.inner_text("#sa-mode") == "Back to the saddle structure"
    page.click("#sa-mode")
    assert page.evaluate("window.__pg.viewer.positions()") == pytest.approx(saddle, abs=1e-5)
    assert page.inner_text("#sa-mode") == "Show the imaginary mode"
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
    wait_link(page, lambda h: h.get("t") == "eos", timeout=5)
    assert page.evaluate("location.hash").startswith("#z.")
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


def packed(text):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return "#z." + base64.urlsafe_b64encode(c.compress(text.encode()) + c.flush()).decode().rstrip("=")


def test_compressed_link_round_trip_and_garbage(browser, site):
    def check(hash, task, want):
        app = App(browser, site, hash, viewport={"width": 1280, "height": 800})
        try:
            page = app.wait()
            assert page.input_value("#task") == task
            want(page)
            assert app.errors == []
        finally:
            app.close()

    # a compressed link is validated like an old one: the out-of-range value is dropped
    shared = packed(json.dumps({"m": "EMT", "t": "relax", "p": {"fmax": 0.123, "steps": -5, "optimizer": "<b>"}}))

    def restored(page):
        assert page.input_value('#t-form [data-key="fmax"] input') == "0.123"
        assert page.input_value('#t-form [data-key="steps"] input') == "200"
        assert page.input_value('#t-form [data-key="optimizer"] select') == "BFGS"
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        page.click("#share")
        page.wait_for_function("document.getElementById('share-note').textContent.startsWith('Link copied')")
        url = page.evaluate("navigator.clipboard.readText()")
        assert "#z." in url and len(url.split("#")[1]) < 400
        page.select_option("#task", "md")
        wait_link(page, lambda h: h.get("t") == "md")
        h = link(page)
        assert h["p"]["temperature"] == 300 and "every" not in h["p"]
    check(shared, "relax", restored)
    bomb = packed(json.dumps({"t": "relax", "c": " " * 5_000_000}))
    for garbage in ("#z.not*base64", shared[:len(shared) // 2], "#z.AAAA", "#%7B%22t%22", bomb):
        check(garbage, "md", lambda page: None)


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


ALEX_SI = {"lattice_vectors": [[3.866, 0, 0], [1.933, 3.348, 0], [1.933, 1.116, 3.1566]], "cartesian_site_positions": [[0, 0, 0], [1.933, 1.116, 0.789]],
           "species": [{"name": "Si", "chemical_symbols": ["Si"]}], "species_at_sites": ["Si", "Si"], "dimension_types": [1, 1, 1]}


def test_database_search_slab_and_substitution(main):
    page = main.wait()
    # the page's service worker sends requests past page.route, so the fetch itself is replaced
    page.evaluate("""entry => { window.__asked = []; const real = window.fetch; window.fetch = (u, o) => {
        if (!String(u).includes('alexandria')) return real(u, o);
        const url = decodeURIComponent(String(u).replace(/\\+/g, ' ')); window.__asked.push(url);
        const attributes = url.includes('id="agm1"') ? entry : { chemical_formula_reduced: 'Si', nsites: 2, _alexandria_space_group: 227, _alexandria_hull_distance: 0 };
        return Promise.resolve(new Response(JSON.stringify({ data: [{ id: 'agm1', attributes }] })));
    }; }""", ALEX_SI)
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", "database")
    typed(page, "query", "Si2")
    page.click("#b-lookup")
    page.click("#b-results button")
    page.wait_for_function("document.getElementById('b-status').textContent === 'Loaded.'", timeout=60000)
    assert 'chemical_formula_reduced="Si"' in page.evaluate("window.__asked[0]")
    assert "Si2" in info(page) and "agm1" in page.inner_text("#s-note")

    def apply(kind, want):
        page.select_option("#b-kind", kind)
        page.click("#b-lookup")
        page.wait_for_function("w => document.getElementById('s-info').textContent.includes(w)", arg=want, timeout=60000)

    page.select_option("#b-kind", "slab")
    for k, v in enumerate((1, 0, 0)):
        page.locator('#b-fields [data-key="miller"] input').nth(k).fill(str(v))
    apply("slab", "Si16")
    page.select_option("#b-kind", "substitute")
    typed(page, "element", "Si")
    typed(page, "symbol", "Ge")
    apply("substitute", "Ge4Si12")
    assert main.errors == []


def options(page):
    return page.eval_on_selector_all("#b-kind option", "o => o.filter(x => !x.hidden).map(x => x.value)")


def test_presets_need_a_cell_and_repeat_is_linked(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", "database")
    assert options(page) == ["database", "smiles", "bulk", "surface", "slab", "substitute"]
    page.select_option("#b-kind", "substitute")
    load_text(page, WATER)
    page.wait_for_function("window.__pg.initial?.numbers.length === 3", timeout=30000)
    assert options(page) == ["database", "smiles", "bulk", "surface"]
    page.locator("#build-box").evaluate("e => e.open = true")
    page.wait_for_timeout(1000)
    assert page.input_value("#b-kind") == "database" and "H2O" in info(page)

    page.evaluate("""entry => { const real = window.fetch; window.fetch = (u, o) => !String(u).includes('alexandria') ? real(u, o)
        : Promise.resolve(new Response(JSON.stringify({ data: [{ id: 'agm1', attributes: { ...entry, chemical_formula_reduced: 'Si', nsites: 2 } }] }))); }""", ALEX_SI)
    page.click("#b-lookup")
    page.click("#b-results button")
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('Si2,')", timeout=60000)
    assert "Relax it before use" not in page.inner_text("#s-note")
    for value, want in (("2", "Si4,"), ("3", "Si6,")):      # from the entry each time, not compounding
        page.locator('#b-repeat input').first.fill(value)
        page.wait_for_function("w => document.getElementById('s-info').textContent.startsWith(w)", arg=want, timeout=60000)
    assert page.locator("#b-results button").count() == 1
    wait_link(page, lambda h: h.get("s", {}).get("args", {}).get("repeat") == [3, 1, 1])
    assert app.errors == []
    app.close()


def test_old_molecule_link_still_loads(browser, site):
    spec = quote(json.dumps({"s": {"kind": "molecule", "args": {"name": "CH4", "vacuum": 4, "lookup": True}}}))
    app = App(browser, site, f"#{spec}", viewport={"width": 1280, "height": 800})
    page = app.wait()
    assert info(page).startswith("CH4,")
    assert page.input_value("#b-kind") == "bulk"
    assert app.errors == []
    app.close()


def test_surface_molecule_is_looked_up_on_press_only(browser, site):
    asked = []
    spec = quote(json.dumps({"s": {"kind": "surface", "args": {"name": "Cu", "crystalstructure": "fcc", "miller": [1, 1, 1],
                                                              "layers": 2, "size": [3, 3], "vacuum": 8, "adsorbate": "CCO", "lookup": True}}}))
    # no service worker: requests it forwards would pass page.route by and reach the real PubChem
    app = App(browser, site, f"#{spec}", viewport={"width": 1280, "height": 800}, service_workers="block",
              permissions=["clipboard-read", "clipboard-write"])

    def serve(route):
        asked.append(route.request.url)
        route.fulfill(status=200, body=ETHANOL, headers={"access-control-allow-origin": "*"})

    app.page.route("**/pubchem.ncbi.nlm.nih.gov/**", serve)
    page = app.page
    page.wait_for_function("document.getElementById('b-status').textContent.startsWith('Press')", timeout=120000)
    assert page.inner_text("#b-lookup") == "Generate 3D" and "SMILES is sent" in page.inner_text("#b-lookup-note")
    typed(page, "layers", 2)
    page.wait_for_timeout(1000)
    assert asked == []
    page.click("#b-lookup")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('C2H6Cu18O')", timeout=60000)
    assert len(asked) == 1 and "/smiles/CCO/" in asked[0]

    # the adsorption energy task exists for this structure only, through edits, undo and links
    option = "!document.querySelector('#task [value=adsorption]').hidden"
    assert page.evaluate(option)
    pick_task(page, "adsorption")
    setf(page, "steps", 3)
    page.click("#run")
    page.wait_for_function("!document.getElementById('ad').hidden", timeout=BOOT_MS)
    e_ads, total, slab, mol = [float(t.split()[0]) for t in page.locator("#ad-table td").all_inner_texts()]
    assert abs(e_ads - (total - slab - mol)) < 2e-3
    assert page.evaluate("window.__pg.last.numbers.length") == 27 and "report_adsorption" in page.input_value("#code")
    with page.expect_download() as d:
        page.click("#export-py")
    script = open(d.value.path()).read()
    assert "def report_adsorption" in script and "molecule:L:1" in script
    page.evaluate("window.__pg.viewer.select([...Array(9).keys()].map((i) => 18 + i))")
    page.click("#sel-delete")
    page.wait_for_function("window.__pg.initial.numbers.length === 18", timeout=30000)
    assert not page.evaluate(option) and page.input_value("#task") == "md" and not page.is_visible("#ad")
    page.locator("#viewer canvas").first.focus()
    page.keyboard.press("Control+z")
    page.wait_for_function(option, timeout=30000)
    pick_task(page, "adsorption")
    page.click("#share")
    page.wait_for_function("document.getElementById('share-note').textContent !== ''")
    assert app.errors == []
    url = page.evaluate("navigator.clipboard.readText()")
    app.close()
    assert "molecule:L:1" in link(page, url)["x"]
    again = App(browser, site, url[url.index("#"):], viewport={"width": 1280, "height": 800})
    page = again.wait()
    assert page.input_value("#task") == "adsorption" and "C2H6Cu18O" in info(page)
    again.close()


def test_database_entries_and_mc3d_hint(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    page.evaluate("""() => { const real = window.fetch; window.fetch = (u, o) => {
        if (!/materialscloud|alexandria/.test(String(u))) return real(u, o);
        const attributes = String(u).includes('materialscloud')
            ? { chemical_formula_reduced: 'O2Ti', nsites: 12, _mcloud_source_db: 'mpds', _mcloud_source_db_id: 'S1', _mcloud_cell_volume: 132 }
            : { chemical_formula_reduced: 'O2Ti', nsites: 6, _alexandria_space_group: 141, _alexandria_hull_distance: 0.006 };
        return Promise.resolve(new Response(JSON.stringify({ data: [{ id: 'x', attributes }] })));
    }; }""")
    page.locator("#build-box").evaluate("e => e.open = true")
    page.select_option("#b-kind", "database")
    assert field(page, "query").input_value() == "Fe-O"
    hint = "Structures taken from experimental databases, then relaxed with DFT."
    for db, lines in (("alex-pbe", ["O2Ti", "Space group 141", "6 atoms", "Hull: 0.006 eV/atom"]),
                      ("mc3d", ["O2Ti", "12 atoms", "11.00 Å³/atom", "MPDS S1"])):
        page.select_option('#b-fields [data-key="db"] select', db)
        assert (hint in page.inner_text("#b-fields")) is (db == "mc3d")
        page.click("#b-lookup")
        page.wait_for_selector("#b-results button")
        assert page.inner_text("#b-results button").split("\n") == lines
    app.close()


def test_selected_atoms_menu(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 800})
    page = app.wait()
    load_text(page, CHAIN)
    page.wait_for_function("window.__pg.initial?.numbers.length === 6", timeout=30000)
    menu = page.locator("#selmenu")
    assert not menu.is_visible()
    small_atoms(page)
    click_atom(page, 5)
    assert menu.is_visible() and "1 atom" in menu.inner_text()
    page.evaluate("window.__pg.viewer.select([5])")
    bar, box = page.locator("#viewer .mv-b").bounding_box(), menu.bounding_box()
    assert box["y"] >= bar["y"] + bar["height"]
    page.fill("#sel-symbol", "Qq")
    page.press("#sel-symbol", "Enter")
    assert "Not an element symbol" in page.inner_text("#error")
    page.fill("#sel-symbol", "S")
    page.press("#sel-symbol", "Enter")
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('C2H2OS')", timeout=30000)
    page.click("#sel-delete")
    page.wait_for_function("window.__pg.initial.numbers.length === 5", timeout=30000)
    assert not menu.is_visible()
    page.locator("#viewer canvas").first.focus()
    page.keyboard.press("Control+z")
    page.wait_for_function("window.__pg.initial.numbers.length === 6", timeout=30000)
    page.evaluate("window.__pg.viewer.select([0, 1, 2, 3, 4, 5])")
    page.click("#sel-delete")
    page.wait_for_function("document.getElementById('error').textContent.includes('at least one atom')", timeout=30000)
    assert page.evaluate("window.__pg.initial.numbers.length") == 6
    app.close()


WET = 'Lattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"'


def test_md_analysis_and_time_step(browser, site):
    app = App(browser, site, viewport={"width": 1280, "height": 900})
    page = app.wait()
    step = page.locator('#t-form [data-key="timestep"] input')
    assert step.input_value() == "1"
    load_text(page, f"3\n{WET}\nO 1 1 1\nH 1.76 1.59 1\nH 0.24 1.59 1\n")
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    assert step.input_value() == "0.5" and "contains H" in page.inner_text('#t-form [data-key="timestep"]')
    page.wait_for_function("document.getElementById('code').value.includes('0.5 * units.fs')")
    setf(page, "steps", 400)
    assert not page.is_visible("#an")
    page.click("#run")
    page.wait_for_function("!document.getElementById('an').hidden", timeout=BOOT_MS)
    page.locator("#an").evaluate("e => e.open = true")
    assert "201 samples, 1 fs apart" in page.inner_text("#an-info") and page.locator("#an-plots svg").count() == 0
    page.click("#an-go")
    page.wait_for_selector("#an-plots .pl-handle", timeout=BOOT_MS)
    assert page.locator("#an-plots svg").count() == 2 and page.is_visible("#an-tidy")
    assert page.locator("#an-plots output").all_inner_texts() == ["", ""]      # no last value above the analyses

    def fit():
        return page.locator("#an-d td").first.inner_text()

    before = fit()
    assert before == "0.02 to 0.1 ps" and "Å²/ps" in page.inner_text("#an-d")
    svg = page.locator("#an-plots svg").first
    svg.scroll_into_view_if_needed()
    box, end = svg.bounding_box(), svg.locator(".pl-handle line").nth(1).bounding_box()
    assert end["height"] < box["height"] / 8
    page.mouse.move(end["x"] + 1, end["y"] + end["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.9, box["y"] + box["height"] * 0.4, steps=5)
    page.mouse.up()
    dragged = fit()
    assert dragged != before and dragged.startswith("0.02 to 0.1")
    svg.locator(".pl-handle").first.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert fit().startswith("0.024 to")
    page.keyboard.press("End")                  # never past the other tick
    low, high = (float(v) for v in re.findall(r"[\d.]+", fit()))
    assert abs(high - low - 0.003) < 1e-9
    with page.expect_download() as d:
        page.click("#an-csv")
    text = open(d.value.path()).read()
    assert "A^2/ps" in text and text.splitlines()[1] == "lag_ps,H,O"
    for kind, plots in (("vacf", 2), ("rotation", 2), ("rdf", 4)):
        page.select_option("#an-kind", kind)
        assert page.is_visible("#an-tidy") is (kind != "rdf") and page.locator("#an-plots svg").count() == 0
        page.click("#an-go")
        page.wait_for_function("n => document.querySelectorAll('#an-plots svg').length === n", arg=plots, timeout=BOOT_MS)
    assert page.is_hidden("#error")
    # a typed time step stays
    setf(page, "timestep", 0.8)
    load_text(page, copper(1))
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('Cu4')", timeout=30000)
    assert step.input_value() == "0.8" and not page.is_visible("#an")

    assert page.is_hidden("#error") and app.errors == []

    # no analysis for NPT, edited code or the Script task; the reset script counts as unedited
    def md_run():
        page.click("#run")
        page.wait_for_function("document.getElementById('run').disabled === false && !document.getElementById('an').hidden",
                               timeout=BOOT_MS)
        page.locator("#an").evaluate("e => e.open = true")
        return page.inner_text("#an-info"), page.is_visible("#an-go")

    def choose(ensemble):
        page.select_option('#t-form [data-key="ensemble"] select', ensemble)
        page.wait_for_timeout(600)

    pick_task(page, "md")
    setf(page, "steps", 20)
    for ensemble in ("npt", "mtk"):
        choose(ensemble)
        info_, button = md_run()
        assert "NPT" in info_ and not button and page.is_hidden("#an-tidy")
    choose("bussi")
    assert "NPT" in page.inner_text("#an-info")        # a later change does not relabel the finished run
    info_, button = md_run()
    assert "samples" in info_ and button
    page.get_by_role("tab", name="Code").click()
    code = page.input_value("#code")
    page.fill("#code", code + "\n# edited\n")
    assert button and page.is_visible("#an-go")         # the finished run stays analysable
    info_, button = md_run()
    assert "without manual changes" in info_ and not button
    page.click("#code-reset")
    page.wait_for_function("!document.getElementById('code').value.includes('# edited')")
    assert "without manual changes" in page.inner_text("#an-info")
    info_, button = md_run()
    assert "samples" in info_ and button
    page.locator("#t-tabs").get_by_text("Settings", exact=True).click()
    pick_task(page, "script")
    page.get_by_role("tab", name="Code").click()
    page.fill("#code", "from ase.md.verlet import VelocityVerlet\nfrom ase import units\natoms.calc = calc\n"
                       "VelocityVerlet(atoms, units.fs).run(8)\n")
    info_, button = md_run()
    assert "without manual changes" in info_ and not button and app.errors == []
    app.close()


def test_reload_and_links_keep_the_automatic_time_step(browser, site):
    water = f"3\n{WET}\nO 1 1 1\nH 1.76 1.59 1\nH 0.24 1.59 1\n"
    old = "#" + quote(json.dumps({"m": "EMT", "t": "md", "p": {"timestep": 1}, "x": water}))
    app = App(browser, site, old, viewport={"width": 1280, "height": 900})
    page = app.wait()
    step = page.locator('#t-form [data-key="timestep"] input')
    assert step.input_value() == "0.5"
    load_text(page, water)
    wait_link(page, lambda h: "x" not in h and "timestep" not in h["p"])
    page.reload()
    app.wait()
    load_text(page, water)
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    assert step.input_value() == "0.5"
    setf(page, "timestep", 1)                   # typed: stays, also after a reload
    wait_link(page, lambda h: h.get("u") == 1 and h["p"].get("timestep") == 1)
    page.reload()
    app.wait()
    assert step.input_value() == "1"
    app.close()


def test_photo_has_a_transparent_background(browser, site, tmp_path):
    for scheme in ("light", "dark"):
        app = App(browser, site, viewport={"width": 1280, "height": 800}, color_scheme=scheme)
        page = app.wait()
        page.wait_for_timeout(500)
        view = page.locator("#viewer canvas").first
        size = view.bounding_box()
        shot = "async () => { const b = await createImageBitmap(await window.__pg.viewer.snapshot()); return [b.width, b.height]; }"
        before = page.evaluate(shot)
        page.click("#v-cell")
        with page.expect_download() as d:
            page.click("#photo")
        assert d.value.suggested_filename.startswith("ilmlip_") and d.value.suggested_filename.endswith("_md.png")
        path = tmp_path / f"{scheme}.png"
        d.value.save_as(path)
        img = Image.open(path)
        assert img.mode == "RGBA" and img.width >= 2 * size["width"] - 2 and img.height >= 2 * size["height"] - 2
        alpha = img.getchannel("A")
        assert {alpha.getpixel((x, y)) for x in (0, img.width - 1) for y in (0, img.height - 1)} == {0}
        hist = alpha.histogram()
        assert hist[0] > 0.3 * img.width * img.height and hist[255] > 0.02 * img.width * img.height
        page.click("#v-cell")
        assert page.evaluate(shot) == before                            # the canvas is back to the size of the screen
        assert app.errors == []
        app.close()


def test_finished_run_has_even_frames_and_one_button_row(browser, site):
    app = App(browser, site, viewport={"width": 390, "height": 844})
    page = app.wait()
    load_text(page, copper(2))
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('Cu32')", timeout=30000)
    setf(page, "steps", 1000)
    seen = []
    for _ in range(2):
        page.click("#run")
        page.wait_for_function("document.getElementById('run').disabled === false && !document.getElementById('an').hidden",
                               timeout=BOOT_MS)
        seen.append(page.inner_text("#frame-info"))
    assert seen == ["335 / 335 · 1.000 ps"] * 2                 # every third of the 1001 saved frames
    page.locator("#frame").press("Home")
    page.locator("#frame").press("ArrowRight")
    assert page.inner_text("#frame-info") == "2 / 335 · 0.003 ps"
    tops, overflow = page.evaluate("""() => { const d = document.querySelector('div.dl').getBoundingClientRect(),
        b = [...document.querySelectorAll('div.dl button')].map(e => e.getBoundingClientRect());
        return [new Set(b.map(r => r.top)).size, b.some(r => r.right > d.right + .5)] }""")
    assert tops == 1 and not overflow and app.errors == []
    app.close()


def test_neb_end_point_by_dragging(browser, site):
    app = App(browser, site)
    page = app.wait()
    load_text(page, '3\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"\n'
                    'O 4 4 4\nH 4.76 4.59 4\nH 3.24 4.59 4\n')
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    pick_task(page, "neb")
    initial = page.evaluate("window.__pg.viewer.positions()")

    def drag():
        page.click("#final-set")
        page.wait_for_selector("#final-use:visible")
        assert page.is_disabled("#run")
        page.locator("#viewer").scroll_into_view_if_needed()
        page.wait_for_timeout(700)
        box = page.locator("#viewer canvas").bounding_box()
        x, y = page.evaluate("window.__pg.viewer.project(1)")
        page.mouse.move(box["x"] + x, box["y"] + y)
        page.mouse.down()
        page.mouse.move(box["x"] + x + 60, box["y"] + y + 20, steps=6)
        page.mouse.up()

    drag()
    page.click("#final-cancel")                 # cancel keeps the structure as it was
    assert page.evaluate("window.__pg.viewer.positions()") == initial and page.is_enabled("#run")
    drag()
    page.click("#final-use")
    page.wait_for_function("document.getElementById('final-note').textContent.includes('1 atom moved')")
    assert page.evaluate("window.__pg.viewer.positions()") == initial
    assert page.is_enabled("#run")
    # the same drag sets the direction of the saddle search; it is part of the script
    pick_task(page, "saddle")
    assert "direction = None" in page.input_value("#code")
    drag()
    page.click("#final-use")
    page.wait_for_function("document.getElementById('code').value.includes('direction[[')")
    assert "1 atom" in page.inner_text("#final-note") and page.evaluate("window.__pg.viewer.positions()") == initial
    page.click("#final-cancel")                 # "Remove"
    page.wait_for_function("document.getElementById('code').value.includes('direction = None')")
    assert app.errors == []
    app.close()


def test_neb_band_click_and_saddle_from_image(browser, site, tmp_path):
    d = 4.05 / 2**.5
    start = al_adatom()
    final = start.replace(f"{0.5 * d:.4f} {4.05 + 1.8:.4f}", f"{1.5 * d:.4f} {4.05 + 1.8:.4f}")
    (tmp_path / "final.extxyz").write_text(final)
    app = App(browser, site, viewport={"width": 1280, "height": 900})
    page = app.wait()
    load_text(page, start)
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Al28')", timeout=30000)
    pick_task(page, "neb")
    assert page.get_attribute('#t-form [data-key="n_images"] input', "max") == "48"
    page.set_input_files('#t-form [data-key="final"] input', str(tmp_path / "final.extxyz"))
    setf(page, "n_images", 5)
    page.click("#run")
    page.wait_for_function("document.getElementById('neb-saddle').textContent === 'Saddle search from image 3'", timeout=BOOT_MS)
    band = page.evaluate("window.__pg.band.map(f => f.energy)")
    assert len(band) == 7 and page.input_value("#frame") == "3"
    plot = page.locator("#plots svg[aria-label^='Band energy']")
    plot.scroll_into_view_if_needed()
    w, h = plot.bounding_box()["width"], plot.bounding_box()["height"]
    # the ends of the curve are the end points of the path
    for x, frame in ((w - 3, "6"), (3, "0"), (w / 2, None)):
        plot.click(position={"x": x, "y": h / 2})
        if frame:
            page.wait_for_function("f => document.getElementById('frame').value === f", arg=frame, timeout=10000)
            assert page.is_disabled("#neb-saddle")
    assert page.is_enabled("#neb-saddle")
    page.click("#neb-saddle")
    page.wait_for_function("document.getElementById('code').value.includes('direction[[')", timeout=30000)
    assert page.input_value("#task") == "saddle" and "NEB image" in info(page)
    with page.expect_download() as dl:
        page.click("#export-py")
    src = open(dl.value.path()).read()
    url = re.search(r"browser: (\S+)", src).group(1)
    assert "direction[[" in src and "(" not in url
    other = App(browser, site, "#" + url.split("#")[1], viewport={"width": 1280, "height": 900})
    p2 = other.wait()       # the link alone gives the same structure, direction and script
    p2.wait_for_function("document.getElementById('code').value.includes('direction[[')", timeout=30000)
    assert p2.input_value("#code") == page.input_value("#code") and "Al28" in info(p2)
    assert p2.evaluate("Array.from(window.__pg.initial.positions)") == pytest.approx(page.evaluate("Array.from(window.__pg.initial.positions)"), abs=2e-5)
    other.close()
    page.click("#run")
    page.wait_for_function("!document.getElementById('sa').hidden", timeout=BOOT_MS)
    assert "not converged" not in page.inner_text("#sa-table")
    # the saddle found from the top image has the energy of the NEB barrier
    e = page.evaluate("window.__pg.last.energy")
    assert abs((e - band[0]) - (max(band) - band[0])) < 0.03, (band, e)
    page.locator("#viewer canvas").first.click(position={"x": 5, "y": 300})
    page.keyboard.press("Control+z")
    page.wait_for_function("!document.getElementById('s-info').textContent.includes('NEB image')", timeout=30000)
    assert app.errors == []
    app.close()


def test_shift_click_photo_overlays_all_frames(browser, site, tmp_path):
    app = App(browser, site, viewport={"width": 900, "height": 700})
    page = app.wait()
    load_text(page, WATER)
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    # one H swings through a quarter circle around O over three frames
    page.evaluate("""() => { const v = window.__pg.viewer, cell = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      v.setFrames([0, 0.8, 1.6].map((a) => ({ numbers: [8, 1, 1], cell, pbc: [false, false, false],
        positions: [0, 0, 0, Math.cos(a), Math.sin(a), 0, -0.3, -0.9, 0] }))); v.setFrame(2); }""")
    page.wait_for_timeout(500)
    opaque = []
    for name, keys in (("ilmlip_H2O_md.png", []), ("ilmlip_H2O_md_trails.png", ["Shift"]),
                       ("ilmlip_H2O_md_trails_nosticks.png", ["Control"]), ("ilmlip_H2O_md.png", [])):
        with page.expect_download() as d:
            page.click("#photo", modifiers=keys)
        assert d.value.suggested_filename == name
        d.value.save_as(tmp_path / name)
        a = Image.open(tmp_path / name).convert("RGBA").getchannel("A")
        opaque.append(sum(x > 0 for x in a.getdata()))
        if os.environ.get("ILMLIP_SHOT"):
            Image.open(tmp_path / name).save(f"{os.environ['ILMLIP_SHOT']}.{len(opaque)}.png")
    assert opaque[1] > 1.1 * opaque[0] and opaque[3] == opaque[0]       # the next photo is the single frame again
    # the moving H loses its stick
    assert (tmp_path / "ilmlip_H2O_md_trails_nosticks.png").read_bytes() != (tmp_path / "ilmlip_H2O_md_trails.png").read_bytes()
    assert app.errors == []
    app.close()


def test_right_click_photo_saves_a_gif(browser, site, tmp_path):
    app = App(browser, site, viewport={"width": 900, "height": 700})
    page = app.wait()
    load_text(page, WATER)
    page.wait_for_function("document.getElementById('s-info').textContent.startsWith('H2O')", timeout=30000)
    page.wait_for_timeout(500)
    before = page.evaluate("window.__pg.viewer.project(0)")
    with page.expect_download(timeout=180000) as d:
        page.click("#photo", button="right")
        page.click("#photo", button="right")        # ignored while the first one builds
    assert d.value.suggested_filename == "ilmlip_H2O_md.gif"
    d.value.save_as(tmp_path / "turn.gif")
    im = Image.open(tmp_path / "turn.gif")
    assert im.n_frames == 72 and max(im.size) <= 1600 and im.info["loop"] == 0
    shots = []
    for k in (0, 18):
        im.seek(k)
        assert im.disposal_method == 2
        a = im.convert("RGBA")
        assert a.getpixel((2, 2))[3] == 0 and set(a.getchannel("A").getdata()) == {0, 255}
        shots.append(a)
        if os.environ.get("ILMLIP_SHOT"):
            a.save(f"{os.environ['ILMLIP_SHOT']}.gif{k}.png")
    assert shots[0].tobytes() != shots[1].tobytes()
    assert page.evaluate("window.__pg.viewer.project(0)") == before
    assert app.errors == []
    app.close()
