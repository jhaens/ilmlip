"""Offline link check of the built site: python docs/check_links.py _site [--external]

Checks internal href/src of every HTML page and markdown source: target file exists inside the site
(no ../ out of it, no /root-absolute paths, which break on a project site) and, for #fragments, the
anchor exists. Also reports ids that occur twice on a page. Pages are rendered client-side, so anchors of markdown-backed pages
come from the markdown source (same slug rule as site.js). Exit code 1 lists every broken link.
"""
import argparse
import re
import sys
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_site import plain, sections, slug  # noqa: E402

HASH_ROUTED = {"builder.html", "playground.html"}    # fragments hold page state
SKIP = ("mailto:", "tel:", "data:", "javascript:")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids, self.md, self.id_list = [], set(), None, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
            self.id_list.append(a["id"])
        if a.get("name"):
            self.ids.add(a["name"])
        if a.get("data-md"):
            self.md = a["data-md"]
        for k in ("href", "src"):
            if a.get(k):
                self.links.append(a[k])
        for part in (a.get("srcset") or "").split(","):
            if part.strip():
                self.links.append(part.split()[0])


def readme_fix(url):
    """site.js relink(): the README's paths as they resolve on the site."""
    url = re.sub(r"^docs/", "", url)
    url = re.sub(r"^(models|reference)\.md\b", r"\1.html", url)
    return re.sub(r"^https://[^/]+\.github\.io/[^/]+/(.*)$", lambda m: m.group(1) or "./", url)


def md_links(text):
    text = re.sub(r"^(```|~~~).*?^\1", "", text, flags=re.S | re.M)
    text = re.sub(r"`[^`\n]*`", "", text)
    out = re.findall(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)", text)
    return out + re.findall(r"""(?:href|src)=["']([^"']+)""", text)


def check(site, external=False):
    """Returns (errors, warnings) as lists of (file, link, reason)."""
    site = Path(site).resolve()
    errors, warnings = [], []
    pages, md_page = {}, {}
    for f in sorted(site.rglob("*.html")):
        p = Page()
        p.feed(f.read_text())
        pages[f] = p
        if p.md:
            md_page[(site / p.md).resolve()] = f
    md_anchors, anchor_count = {}, {}
    for md_file, html_file in md_page.items():
        if md_file.exists():
            text = md_file.read_text()
            found = md_anchors.setdefault(html_file, set())
            found.update(re.findall(r'\bid="([^"]+)"', text))
            found.update(slug(plain(head)) for head in re.findall(r"^####\s+(.+)$", text, re.M))
            seen = anchor_count.setdefault(html_file, {})
            for e in sections(text, "", ""):
                if e["anchor"]:
                    found.add(e["anchor"])
                    seen[e["anchor"]] = seen.get(e["anchor"], 0) + 1

    def anchors(f):
        return pages[f].ids | md_anchors.get(f, set()) if f in pages else None

    def resolve(src, link, readme=False):
        link = link.strip()
        if link.startswith(SKIP):
            return
        if re.match(r"https?://", link):
            if external:
                try:
                    req = urllib.request.Request(link, method="HEAD", headers={"User-Agent": "link-check"})
                    urllib.request.urlopen(req, timeout=8)
                except Exception as exc:
                    warnings.append((src, link, f"external: {exc}"))
            return
        if readme:
            link = readme_fix(link)
        u = urlsplit(link)
        if u.scheme or u.netloc:
            return
        path = unquote(u.path)
        rel = src.relative_to(site)
        if path.startswith("/"):
            errors.append((str(rel), link, "root-absolute link; use a relative path (project sites live below /<repo>/)"))
            return
        target = src if not path else (src.parent / path).resolve()
        if not target.is_relative_to(site):
            errors.append((str(rel), link, "target outside the site"))
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            errors.append((str(rel), link, "target missing"))
            return
        if not u.fragment or target.name in HASH_ROUTED:
            return
        page = md_page.get(target, target)
        known = anchors(page)
        if known is None and target.suffix == ".md":
            known = set()
        if known is not None and unquote(u.fragment) not in known:
            errors.append((str(rel), link, f"anchor '{u.fragment}' not found in {target.name}"))

    for f, p in pages.items():
        dup = {i for i in p.id_list if p.id_list.count(i) > 1}
        if p.md:
            dup |= {a for a, n in anchor_count.get(f, {}).items() if n > 1}
        errors.extend((str(f.relative_to(site)), i, "duplicate id") for i in sorted(dup))
        for link in p.links:
            resolve(f, link)
    for f in sorted(site.glob("*.md")):
        for link in md_links(f.read_text()):
            resolve(f, link, readme=f.name == "README.md")
    return errors, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("site")
    ap.add_argument("--external", action="store_true", help="also check http(s) links (warnings only)")
    a = ap.parse_args()
    errors, warnings = check(a.site, a.external)
    for kind, rows in (("WARNING", warnings), ("BROKEN", errors)):
        for f, link, why in rows:
            print(f"{kind}: {f}: {link}: {why}")
    print(f"{len(errors)} broken link(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
