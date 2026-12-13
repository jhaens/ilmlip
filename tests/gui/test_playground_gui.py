"""Browser tests of the Try-it page (docs/playground.html) in headless Chrome.

Without the WASM engine the page runs ASE with EMT (demo mode); the tests marked engine need a build from docs/wasm/build.sh.
"""
import io
import json
import time
from urllib.parse import quote

import pytest

pytest.importorskip("playwright")
from PIL import Image  # noqa: E402

from conftest import App, BOOT_MS  # noqa: E402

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
    assert tasks == ["single", "relax", "md", "neb", "vibrations", "eos", "script"]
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
    page.select_option("#b-kind", "bulk")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    page.select_option("#b-kind", "surface")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu64')", timeout=30000)
    assert "No structure" not in info(page)
    page.locator('#b-fields [data-key="layers"] input').fill("2")
    page.wait_for_function("document.getElementById('s-info').textContent.includes('Cu32')", timeout=30000)
    assert page.inner_text("#b-status").startswith("Done")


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
    assert page.inner_text("#b-status").startswith("Done")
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


def test_viewer_renders(main):
    page = main.wait()
    page.wait_for_timeout(500)
    img = canvas_pixels(page)
    assert img.width > 100 and img.height > 100
    assert len(img.getcolors(maxcolors=1 << 20)) > 20, "canvas looks blank"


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
