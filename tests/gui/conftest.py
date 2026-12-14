"""Builds the docs site into a temp dir, serves it, and boots the Try-it page in headless Chrome."""
import functools
import http.server
import json
import subprocess
import sys
import threading
from urllib.parse import quote
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "docs" / "assets" / "playground" / "engine" / "ilmlip_engine.wasm"
BOOT_MS = 240_000          # Pyodide and ASE come from the CDN; a cold start takes 20 to 30 s


def pytest_configure(config):
    config.addinivalue_line("markers", "engine: needs docs/assets/playground/engine/ilmlip_engine.wasm (docs/wasm/build.sh)")


def pytest_collection_modifyitems(config, items):
    if not ENGINE.is_file():
        skip = pytest.mark.skip(reason=f"no engine build at {ENGINE.relative_to(ROOT)}")
        for item in items:
            if "engine" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    subprocess.run([sys.executable, str(ROOT / "docs" / "build_site.py"), "--out", str(out)], check=True, capture_output=True)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(out))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        for kw in ({}, {"executable_path": "/usr/bin/google-chrome"}):
            try:
                b = p.chromium.launch(**kw)
                break
            except Exception:       # no downloaded chromium: try the system Chrome
                continue
        else:
            pytest.skip("no Chromium or Chrome for playwright")
        yield b
        b.close()


RAF = """window.__raf = 0; const raf = window.requestAnimationFrame.bind(window);
window.requestAnimationFrame = (f) => (window.__raf++, raf(f));
try { localStorage.setItem('pg-seen', '1'); } catch (e) {}"""


class App:
    """One Try-it page. open() returns at once so several can boot in parallel; wait() blocks until Run is usable."""

    def __init__(self, browser, base, hash="", **ctx):
        self.ctx = browser.new_context(**ctx)
        self.ctx.add_init_script(RAF)
        self.page = self.ctx.new_page()
        self.page.set_default_timeout(60_000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.page.on("console", lambda m: m.type == "error" and self.errors.append(f"console: {m.text}"))
        self.page.on("dialog", lambda d: (self.errors.append(f"dialog: {d.message}"), d.dismiss()))
        self.url = f"{base}/playground.html{hash}"
        self.page.goto(self.url, wait_until="commit")

    def wait(self):
        # Run enables once the structure is loaded and the model is set
        self.page.wait_for_function("document.getElementById('run')?.disabled === false", timeout=BOOT_MS)
        # back to Settings if a test left the Code tab open
        if not self.page.is_visible("#t-form") and self.page.locator("#t-tabs").count():
            self.page.locator("#t-tabs").get_by_text("Settings", exact=True).click()
        return self.page

    def close(self):
        self.ctx.close()


HOSTILE = quote(json.dumps({
    "m": "<img src=x onerror=window.__pwned=1>",
    "t": "md",
    "e": "<img src=x onerror=window.__pwned=1>",
    "q": ["<b>", "<b>"],
    "g": "<img src=x onerror=window.__pwned=1>",
    "p": {"steps": "<script>window.__pwned=1</script>", "ensemble": "<img src=x onerror=window.__pwned=1>"},
    "s": {"kind": "<img src=x onerror=window.__pwned=1>", "args": {"name": "<img src=x onerror=window.__pwned=1>"}},
    "c": "x = '</code><img src=x onerror=window.__pwned=1>'\n</pre><script>window.__pwned=1</script>",
}))


@pytest.fixture(scope="session")
def boot(browser, site):
    """Opens the pages every test needs at the same moment, so the slow starts overlap."""
    apps = {
        "main": App(browser, site, viewport={"width": 1280, "height": 800}),
        "link": App(browser, site, "#" + quote(json.dumps({"m": "EMT", "t": "relax", "p": {"fmax": 0.123, "optimizer": "FIRE"}})),
                    viewport={"width": 1280, "height": 800}),
        "example": App(browser, site, "#" + quote(json.dumps({"e": "graphene"})), viewport={"width": 1280, "height": 800}),
        "saddle": App(browser, site, "#" + quote(json.dumps({"e": "al-adatom-hop"})), viewport={"width": 1280, "height": 800}),
        "hostile": App(browser, site, "#" + HOSTILE, viewport={"width": 1280, "height": 800}),
        "mobile": App(browser, site, viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True, device_scale_factor=2),
    }
    yield apps
    for a in apps.values():
        a.close()


@pytest.fixture(scope="session")
def main(boot):
    return boot["main"]
