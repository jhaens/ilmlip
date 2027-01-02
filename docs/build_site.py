"""Build the documentation site: python docs/build_site.py --out _site

Copies docs/ and README.md, sets title and tags per page shell, writes the page text into <noscript>
(markdown-it-py needed for rendering), nav.json and llms.txt.
"""
import argparse
import hashlib
import html
import json
import re
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
SITE = "ILMlip"
OPTION_TABLES = ("option", "argument", "function", "key", "variable")


def plain(md):
    md = re.sub(r"<br\s*/?>", " ", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)
    md = re.sub(r"</(?:b|span|div|p|li|td|th|tr)>", " ", md)     # cards: title and text must not run together
    md = re.sub(r"<[^>]+>", "", md)
    md = re.sub(r"[`*]", "", md)
    return html.unescape(re.sub(r"\s+", " ", md)).strip()


def slug(text):
    return re.sub(r"\s+", "-", re.sub(r"[^\w\s-]", "", text.strip().lower(), flags=re.ASCII))


def source(md_name):
    path = DOCS / md_name
    return path if path.is_file() else ROOT / md_name


def description(md):
    for block in re.split(r"\n\s*\n", md):
        block = block.strip()
        if not block or block[0] in "#`|>-*" or block.startswith(("<div", "<a ")):
            continue
        text = plain(block)
        if len(text) >= 30:
            return text if len(text) <= 160 else text[:159].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return ""


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def sections(md, page, url):
    """Anchors of a page: one per heading and one per option-table row."""
    out = []
    cur = {"heading": "", "anchor": "", "prose": [], "code": []}
    owner, owner_head, fence, table = "", "", None, None
    used = {}

    def flush():
        text = " ".join(cur["prose"] + cur["code"]).strip()
        if text or cur["heading"]:
            out.append({"page": page, "url": url, "heading": cur["heading"], "anchor": cur["anchor"], "text": text[:500]})

    for line in md.splitlines():
        mark = re.match(r"\s*(```|~~~)", line)      # fences may be indented (inside list items)
        if mark and (fence is None or mark.group(1) == fence):
            fence = None if fence else mark.group(1)
            continue
        if fence:
            cur["code"].append(line.strip())
            continue
        m = re.match(r"(#{1,3})\s+(.*)", line)
        if m:
            flush()
            head = plain(m.group(2))
            if len(m.group(1)) > 1:
                owner, owner_head = slug(head), head
            cur = {"heading": "" if len(m.group(1)) == 1 else head, "anchor": slug(head) if len(m.group(1)) > 1 else "", "prose": [], "code": []}
            table = None
            continue
        if line.lstrip().startswith("|"):
            row = cells(line)
            if table is None:
                table = row[0].lower() in OPTION_TABLES
                continue
            if set("".join(row)) <= set("-: "):
                continue
            if table and row[0].startswith("**") or not table:
                cur["prose"].append(plain(" ".join(row)))
                continue
            code = re.search(r"`([^`]*)`", row[0])
            name = plain(row[0])
            key = re.sub(r"[^\w-]", "", re.sub(r"\(.*$", "", re.sub(r"^-+", "", code.group(1))), flags=re.ASCII) if code else slug(name)
            anchor = f"{owner}--{key}" if owner else key
            used[anchor] = used.get(anchor, 0) + 1      # a repeated id gets -2, -3 (same rule as site.js)
            out.append({"page": page, "url": url, "heading": name, "section": owner_head,
                        "anchor": anchor if used[anchor] == 1 else f"{anchor}-{used[anchor]}", "text": plain(" ".join(row[1:]))[:500]})
            continue
        table = None
        if line.strip():
            cur["prose"].append(plain(line))
    flush()
    return out


def render(md):
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        return f"<pre>{html.escape(md)}</pre>"
    return MarkdownIt("commonmark", {"html": True}).enable("table").render(md)


def static_nav(pages):
    links = " · ".join(f'<a href="{html.escape(p["href"])}">{html.escape(p["title"])}</a>' for p in pages if p["href"] != "@repo")
    return f'<nav aria-label="Main"><p>{links}</p></nav>'


def static_guides(md_name):
    """Guide cards (docs/guides.json) for guides.md and the guide pages."""
    path = DOCS / "guides.json"
    if not (md_name == "guides.md" or (md_name or "").startswith("guide-")) or not path.is_file():
        return ""
    cards = "".join(
        f'<a class="card" href="{html.escape(g["href"])}"{" aria-current=\"page\"" if g["href"] == md_name.replace(".md", ".html") else ""}>'
        f'<b>{html.escape(g["title"])}</b><span>{html.escape(g["blurb"])}</span></a>' for g in json.loads(path.read_text())["guides"])
    return f'<nav class="guide-strip" aria-label="Guides">{cards}</nav>'


def shell(text, md, md_name, nav=""):
    """The page shell with title, description, social tags and the static text (with a page list)."""
    title = re.search(r"<title>(.*?)</title>", text, re.S)
    h1 = re.search(r"^#\s+(.*)", md, re.M)
    title = html.unescape(title.group(1)) if title else (f"{plain(h1.group(1))} · {SITE}" if h1 else SITE)
    have = re.search(r'<meta name="description" content="([^"]*)">\s*', text)
    desc = html.unescape(have.group(1)) if have else description(md)
    text = re.sub(r'<meta name="description"[^>]*>\s*', "", text)
    q = lambda s: html.escape(s, quote=True)
    tags = [f"<title>{html.escape(title)}</title>"]
    if desc:
        tags.append(f'<meta name="description" content="{q(desc)}">')
    tags += [f'<meta property="og:title" content="{q(title)}">', f'<meta property="og:site_name" content="{SITE}">',
             '<meta property="og:type" content="website">', '<meta name="twitter:card" content="summary">',
             f'<meta name="twitter:title" content="{q(title)}">']
    if desc:
        tags += [f'<meta property="og:description" content="{q(desc)}">', f'<meta name="twitter:description" content="{q(desc)}">']
    text = re.sub(r"<title>.*?</title>", "\n  ".join(tags), text, count=1, flags=re.S) if "<title>" in text \
        else text.replace("</head>", "  " + "\n  ".join(tags) + "\n</head>", 1)
    if md_name:
        text = re.sub(r"(<main[^>]*>).*?(</main>)", lambda m: f"{m.group(1)}<noscript>{nav}{static_guides(md_name)}{render(md)}</noscript>{m.group(2)}", text, count=1, flags=re.S)
    else:
        text = text.replace("<noscript>", f"<noscript>{nav}", 1)
    return title, desc, text


def llms(pages, descriptions):
    """llms.txt: name, summary, key facts and pages; facts from README.md and pyproject.toml."""
    readme = (ROOT / "README.md").read_text()
    project = (ROOT / "pyproject.toml").read_text()
    fact = lambda key: re.search(rf'^{key}\s*=\s*"([^"]+)"', project, re.M).group(1)
    tagline = plain(re.search(r'<p align="center">\s*(Fast[^<]*(?:<br>[^<]*)?)</p>', readme).group(1))
    features = re.search(r"## Features\n\n(.*?)\n\n", readme, re.S).group(1)
    install = re.search(r"## Install\n\n(?:[^`]*\n\n)?```sh\n(pip install \S+)", readme).group(1)
    lines = [f"# {SITE}", "", f"> {tagline}", "", " ".join(plain(f.removeprefix("- ")) for f in features.splitlines()), "", "## Key facts", "",
             f"- Install: `{install}`", f"- Licence: {fact('license')}", f"- Python: {fact('requires-python')}",
             f"- Documentation: {fact('Documentation').rsplit('/', 1)[0]}/", "", "## Pages", ""]
    for p in pages:
        if p["href"] != "@repo":
            lines.append(f"- [{p['title']}]({p.get('md') or p['href']}): {descriptions.get(p['href'], '')}".rstrip(": "))
    return "\n".join(lines) + "\n"


def clean(out):
    """Remove an earlier build; refuses docs/, its parents and folders that are not a built site."""
    out = out.resolve()
    if out == DOCS or DOCS in out.parents or out in DOCS.parents:
        raise SystemExit(f"--out {out} is docs/ or contains or lies inside it")
    if out.exists():
        if any(out.iterdir()) and not (out / "nav.json").is_file():
            raise SystemExit(f"--out {out} exists and is not a built site (no nav.json); remove it by hand")
        shutil.rmtree(out)


SKIP = {"": {"build_site.py", "make_models_json.py", "check_links.py", "wasm"},
        "assets/playground": {"dev", "test", "VIEWER.md", "gen_reference.py"}}


def skip(folder, names):
    rel = "" if Path(folder) == DOCS else Path(folder).relative_to(DOCS).as_posix()
    return [n for n in names if n == "__pycache__" or n in SKIP.get(rel, ())]


def build(out):
    out = Path(out)
    clean(out)
    shutil.copytree(DOCS, out, ignore=skip)
    shutil.copy(ROOT / "README.md", out / "README.md")
    nav = json.loads((DOCS / "nav.json").read_text())
    nav["pages"] = [p for p in nav["pages"] if p["href"] == "@repo" or (DOCS / (p.get("md") or p["href"])).is_file()]
    nav["built"] = True
    # scripts and styles carry a hash of the build, so a browser never mixes a cached file with a newer one;
    # app.js passes it on to the worker, the viewer and the Python modules
    assets = sorted(p for p in (out / "assets").rglob("*") if p.suffix in (".js", ".css", ".py"))
    version = hashlib.sha1(b"".join(p.read_bytes() for p in assets)).hexdigest()[:10]
    descriptions = {}
    for page in sorted(DOCS.glob("*.html")):
        text = page.read_text()
        md_name = (re.search(r'data-md="([^"]+)"', text) or [None, None])[1]
        md = source(md_name).read_text() if md_name else ""
        title, desc, text = shell(text, md, md_name, static_nav(nav['pages']))
        text = re.sub(r'((?:src|href)="assets/[^"?#]+\.(?:js|css))"', rf'\1?v={version}"', text)
        (out / page.name).write_text(text)
        descriptions[page.name] = desc
    (out / "nav.json").write_text(json.dumps(nav, indent=1))
    (out / "llms.txt").write_text(llms(nav["pages"], descriptions))
    return nav


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="_site")
    out = ap.parse_args().out
    build(out)
    print(f"built {out}")
