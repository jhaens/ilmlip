"""Engine-only benchmark in headless Chrome (real SIMD and threads).

    python docs/wasm/bench/bench_browser.py CASES_DIR OUT.json [ENGINE_DIR] [reps] [variant,...] [threads,...] [case substring]
CASES_DIR from dump_bench_cases.py. Variants: st, st_rs, mt, mt_rs.
"""
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

here = Path(__file__).resolve().parent
play = here.parents[1] / "assets" / "playground"
cases = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
eng = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else play / "engine"
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
want = sys.argv[5].split(",") if len(sys.argv) > 5 else ["st", "st_rs", "mt", "mt_rs"]
threads = [int(t) for t in sys.argv[6].split(",")] if len(sys.argv) > 6 else [1, 2, 4, 8]
FILES = {"st": ("ilmlip_engine", "createEngine"), "st_rs": ("ilmlip_engine_rs", "createEngine"),
         "mt": ("ilmlip_engine_mt", "createEngineMt"), "mt_rs": ("ilmlip_engine_mt_rs", "createEngineMt")}
only = sys.argv[7] if len(sys.argv) > 7 else ""
variants = [[FILES[v][0], FILES[v][1], threads if v.startswith("mt") else [1]] for v in want]


class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def translate_path(self, p):
        p = p.split("?")[0]
        for pre, root in (("/eng/", eng), ("/cases/", cases)):
            if p.startswith(pre):
                return str(root / p[len(pre):])
        if p == "/bench.html":
            return str(here / "bench.html")
        return str(play / p.lstrip("/"))


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    pg = b.new_context().new_page()
    pg.set_default_timeout(3600_000)
    pg.on("pageerror", lambda e: print("pageerror", e))
    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/bench.html")
    print("isolated", pg.evaluate("crossOriginIsolated"), "cores", pg.evaluate("navigator.hardwareConcurrency"))
    res = pg.evaluate("o => runBench(o)", dict(engDir="/eng", casesDir="/cases", variants=variants,
                                                models=["OAM-XS-omat", "OAM-S-omat"], reps=reps, only=only))
    b.close()
out.write_text(json.dumps(res))
for r in res:
    print(f"{r['file']:22s} {r['model']:12s} {r['case']:22s} t={r['threads']} min {r['min']:8.2f} ms  med {r['med']:8.2f}  us/atom(min) {r['min']*1000/r['n']:7.2f}  stages(ms) " + " ".join(f"{x:.1f}" for x in r['stage']))
