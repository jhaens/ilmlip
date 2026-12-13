// Header, markdown pages (README.md is the home page), code highlighting and copy buttons.
const site = (() => {
  const page = location.pathname.split("/").pop() || "index.html";
  const repo = "https://github.com/jhaens/ilmlip";

  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  async function navPages() {
    let nav = { pages: [] };
    try {
      const r = await fetch("nav.json");
      if (r.ok) nav = await r.json();
    } catch { /* no nav */ }
    if (nav.built) return nav.pages;
    // from a checkout nav.json lists pages that may not exist yet
    const found = await Promise.all(nav.pages.map(async (p) => {
      if (p.href === "@repo") return true;
      try { return (await fetch(p.md || p.href, { method: "HEAD" })).ok; } catch { return false; }
    }));
    return nav.pages.filter((_, i) => found[i]);
  }

  async function header() {
    const pages = (await navPages()).map((p) => p.href === "@repo" ? { ...p, href: repo } : p);
    const links = pages.map((p) =>
      `<a href="${p.href}"${p.href === page || (p.href === "guides.html" && page.startsWith("guide-")) ? ' aria-current="page"' : ""}>${esc(p.title)}</a>`).join("");
    const top = document.createElement("header");
    top.className = "top";
    top.innerHTML = `<a class="brand" href="./" aria-label="ILMlip home"><picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/logo-white.svg">
        <img src="assets/logo-black.svg" alt=""></picture></a>
      <button class="menu-btn" type="button" aria-label="Menu" aria-expanded="false" aria-controls="main-nav">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path class="bars" d="M4 7h16M4 12h16M4 17h16"/><path class="x" d="M6 6l12 12M18 6L6 18"/></svg></button>
      <nav id="main-nav" aria-label="Main">${links}</nav>`;
    document.querySelector(".skip").after(top);
    const btn = top.querySelector(".menu-btn");
    const setOpen = (o) => { top.classList.toggle("open", o); btn.setAttribute("aria-expanded", o); };
    btn.addEventListener("click", () => setOpen(!top.classList.contains("open")));
    top.addEventListener("keydown", (e) => { if (e.key === "Escape" && top.classList.contains("open")) { setOpen(false); btn.focus(); } });
    document.addEventListener("click", (e) => { if (!top.contains(e.target)) setOpen(false); });
  }

  const PY_KEYWORDS = "from|import|as|def|class|return|for|in|if|elif|else|while|with|try|except|finally|raise|lambda|yield|pass|break|continue|assert|del|global|nonlocal|async|await|and|or|not|is";
  const PY_BUILTINS = "None|True|False|self|print|len|range|open|dict|list|set|tuple|str|int|float|bool|zip|enumerate|isinstance|sorted|sum|min|max|abs|map|type|super|any|all|next|iter|round";
  const SH_KEYWORDS = "for|do|done|if|then|else|fi|in|while|case|esac|export";
  const RULES = {
    python: new RegExp(String.raw`(?<c>#[^\n]*)|(?<s>[rbfRBF]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'))|(?<d>(?<=^[ \t]*)@[\w.]+)|(?<k>\b(?:${PY_KEYWORDS})\b)|(?<b>\b(?:${PY_BUILTINS})\b)|(?<n>\b\d[\d_]*(?:\.\d*)?(?:[eE][+-]?\d+)?\b)|(?<f>(?<=\b(?:def|class) )\w+|\b[A-Za-z_]\w*(?=\())|(?<o>[-+*/%=<>!&|^~]+)`, "gm"),
    sh: new RegExp(String.raw`(?<c>(?<=^|\s)#[^\n]*)|(?<s>"(?:[^"\\\n]|\\.)*"|'[^'\n]*')|(?<v>\$(?:\{[^}\n]*\}|\w+))|(?<fl>(?<=\s)--?[A-Za-z][\w-]*)|(?<k>\b(?:${SH_KEYWORDS})\b)|(?<n>\b\d+(?:\.\d+)?\b)|(?<f>(?<=^[ \t]*|[|;]\s*|&&\s*)[A-Za-z_./][\w./-]*)`, "gm"),
  };
  RULES.py = RULES.python;
  RULES.bash = RULES.shell = RULES.sh;

  function highlight(code, lang) {
    const re = RULES[lang];
    if (!re) return;
    const text = code.textContent;
    let html = "", last = 0;
    for (const m of text.matchAll(re)) {
      const kind = Object.keys(m.groups).find((k) => m.groups[k] !== undefined);
      html += esc(text.slice(last, m.index)) + `<span class="t-${kind}">${esc(m[0])}</span>`;
      last = m.index + m[0].length;
    }
    code.innerHTML = html + esc(text.slice(last));
  }

  function copyButton(pre) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "copy";
    b.textContent = "Copy";
    b.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(pre.querySelector("code").textContent);
        b.textContent = "Copied";
      } catch {
        b.textContent = "Select and copy";
      }
      setTimeout(() => (b.textContent = "Copy"), 1500);
    });
    pre.append(b);
  }

  // install lines for uv: same packages, comments kept in their column
  function uv(line) {
    const m = line.match(/^pip install(.*?)( {2,}#.*)?$/);
    if (!m) return line;
    const note = m[2] ? " ".repeat(Math.max(2, m[2].indexOf("#") - 3)) + m[2].trim() : "";
    return `uv pip install${m[1]}${note}`;
  }

  // A bar of tabs. The choice is remembered under `key` and shared by all bars with that key.
  function tabBar(labels, key, show) {
    const bar = document.createElement("div");
    bar.className = "tabbar";
    bar.setAttribute("role", "tablist");
    bar.innerHTML = labels.map((l) => `<button type="button" role="tab">${esc(l)}</button>`).join("");
    const buttons = [...bar.children];
    const select = (label) => {
      buttons.forEach((b, i) => {
        const on = labels[i] === label;
        b.setAttribute("aria-selected", String(on));
        b.tabIndex = on ? 0 : -1;
      });
      show(label);
    };
    document.addEventListener("tabpick", (e) => {
      if (e.detail.key === key && labels.includes(e.detail.label)) select(e.detail.label);
    });
    const pick = (label) => {
      try { localStorage.setItem(key, label); } catch { /* private mode */ }
      document.dispatchEvent(new CustomEvent("tabpick", { detail: { key, label } }));
    };
    bar.addEventListener("click", (e) => {
      const i = buttons.indexOf(e.target.closest("button"));
      if (i >= 0) pick(labels[i]);
    });
    bar.addEventListener("keydown", (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!d) return;
      const i = (buttons.findIndex((b) => b.tabIndex === 0) + d + labels.length) % labels.length;
      buttons[i].focus();
      pick(labels[i]);
    });
    let saved = null;
    try { saved = localStorage.getItem(key); } catch { /* private mode */ }
    select(labels.includes(saved) ? saved : labels[0]);
    return bar;
  }

  // ```lang title="x" tab="y": label above the block; consecutive tab= blocks form a group
  function frames(root) {
    root.querySelectorAll("pre").forEach((pre) => {
      const label = pre.dataset.title || (pre.classList.contains("output") ? "Output" : "");
      if (!label && !pre.dataset.tab) return;
      const box = document.createElement("div");
      box.className = "code";
      if (pre.dataset.tab) box.dataset.tab = pre.dataset.tab;
      if (label) box.innerHTML = `<div class="code-label">${esc(label)}</div>`;
      pre.replaceWith(box);
      box.append(pre);
    });
    root.querySelectorAll("[data-tab]").forEach((first) => {
      if (first.closest(".tabgroup") || first.parentElement.closest("[data-tab]")) return;
      const panels = [first];
      while (panels.at(-1).nextElementSibling?.dataset.tab) panels.push(panels.at(-1).nextElementSibling);
      const labels = panels.map((p) => p.dataset.tab);
      const group = document.createElement("div");
      group.className = "tabgroup";
      first.before(group);
      const bar = tabBar(labels, "tab:" + labels.join("|").toLowerCase(), (label) => panels.forEach((p) => (p.hidden = p.dataset.tab !== label)));
      group.append(bar, ...panels);
      panels.forEach((p) => p.setAttribute("role", "tabpanel"));
    });
  }

  // `> **Note** text` or `> [!NOTE]` (also Tip, Warning)
  function callouts(root) {
    root.querySelectorAll("blockquote").forEach((q) => {
      const p = q.firstElementChild;
      if (p?.tagName !== "P") return;
      let kind = null;
      const m = p.innerHTML.match(/^\s*\[!(note|tip|warning)\]\s*(?:<br>\s*)?/i);
      if (m) {
        kind = m[1].toLowerCase();
        p.innerHTML = `<strong>${kind[0].toUpperCase() + kind.slice(1)}</strong>` + p.innerHTML.slice(m[0].length);
      } else if (p.firstChild === p.firstElementChild && p.firstElementChild?.tagName === "STRONG") {
        const t = p.firstElementChild.textContent.replace(/:$/, "").toLowerCase();
        if (["note", "tip", "warning"].includes(t)) kind = t;
      }
      if (kind) q.classList.add("callout", kind);
    });
  }

  function crumbs(main) {
    const h1 = main.querySelector("h1");
    if (!h1 || page === "index.html") return;
    const nav = document.createElement("nav");
    nav.className = "crumbs";
    nav.setAttribute("aria-label", "Breadcrumb");
    nav.innerHTML = `<a href="./">Home</a><span aria-hidden="true">/</span><span aria-current="page">${esc(h1.textContent)}</span>`;
    h1.before(nav);
  }

  function installer(code) {
    const pip = code.textContent;
    if (!/^pip install/m.test(pip)) return;
    const alt = pip.split("\n").map(uv).join("\n");
    const bar = tabBar(["pip", "uv"], "pm", (label) => {
      code.textContent = label === "uv" ? alt : pip;
      highlight(code, "sh");
    });
    const box = code.parentElement.parentElement;
    if (box.dataset.tab) code.parentElement.before(bar);
    else (box.classList.contains("code") ? box : code.parentElement).before(bar);
  }

  // the sections of a page, for jumping: a column beside the text on wide screens
  function toc(main, heads) {
    let html = "", open = false;
    for (const [h, text] of heads) {
      if (h.tagName === "H2") {
        html += `${open ? "</ul></li>" : ""}<li><a href="#${h.id}">${esc(text)}</a><ul>`;
        open = true;
      } else {
        html += `<li><a href="#${h.id}">${esc(text)}</a></li>`;
      }
    }
    const nav = document.createElement("nav");
    nav.className = "toc";
    nav.setAttribute("aria-label", "On this page");
    nav.innerHTML = `<ul>${html}${open ? "</ul></li>" : ""}</ul>`;
    const h1 = main.querySelector("h1"), doc = document.createElement("div");
    doc.className = "doc";
    while (h1.nextSibling) doc.append(h1.nextSibling);
    h1.after(nav, doc);
  }

  function slug(text) {
    return text.trim().toLowerCase().replace(/[^\w\s-]/g, "").replace(/\s+/g, "-");
  }

  // the README links to the repository's files from its root and to the site by its full URL
  function relink(root) {
    const fix = (url) => url.replace(/^docs\//, "").replace(/^(models|reference)\.md\b/, "$1.html")
      .replace(/^https:\/\/[^/]+\.github\.io\/[^/]+\/(.*)$/, (_, p) => p || "./");
    root.querySelectorAll("[src]").forEach((e) => e.setAttribute("src", fix(e.getAttribute("src"))));
    root.querySelectorAll("[srcset]").forEach((e) => e.setAttribute("srcset", fix(e.getAttribute("srcset"))));
    root.querySelectorAll("a[href]").forEach((e) => e.setAttribute("href", fix(e.getAttribute("href"))));
  }

  // everything above the first section: logo, name, links as buttons, figures
  function hero(root) {
    const box = document.createElement("div");
    box.className = "hero";
    const first = root.querySelector("h2");
    root.prepend(box);
    while (box.nextSibling && box.nextSibling !== first) box.append(box.nextSibling);
    // speed plots: a table on GitHub, a figure here
    const table = [...box.querySelectorAll(":scope > table")].find((t) => t.querySelectorAll("picture").length > 1);
    if (table) {
      const fig = document.createElement("figure");
      fig.className = "figures";
      fig.append(...table.querySelectorAll("picture"));
      const sub = table.querySelector("sub");
      if (sub) fig.insertAdjacentHTML("beforeend", `<figcaption>${sub.innerHTML}</figcaption>`);
      table.replaceWith(fig);
    }
    for (const p of box.querySelectorAll(":scope > p")) {
      const links = [...p.querySelectorAll("a")];
      const rest = links.reduce((t, a) => t.replace(a.textContent, ""), p.textContent);
      if (links.length > 1 && !rest.replace(/[\s·|]/g, "")) {
        p.className = "links";
        p.replaceChildren(...links);
      }
    }
  }

  // guide cards above guides.html and guide-*.md pages; the current one is marked
  async function guideStrip(main) {
    if (!(page === "guides.html" || /^guide-/.test(main.dataset.md))) return;
    let guides = [];
    try {
      const r = await fetch("guides.json");
      if (r.ok) guides = (await r.json()).guides;
    } catch { /* no strip */ }
    if (!guides.length) return;
    const nav = document.createElement("nav");
    nav.className = "guide-strip";
    nav.setAttribute("aria-label", "Guides");
    nav.innerHTML = guides.map((g) => `<a class="card" href="${esc(g.href)}"${g.href === page ? ' aria-current="page"' : ""}><b>${esc(g.title)}</b><span>${esc(g.blurb)}</span></a>`).join("");
    main.before(nav);
    const here = nav.querySelector("[aria-current]");
    if (here) nav.scrollLeft = here.offsetLeft - 16;      // phones: the strip scrolls sideways
  }

  async function markdown(main) {
    let text = null;
    for (const url of [main.dataset.md, "../" + main.dataset.md]) {    // the site, or docs/ of a checkout
      try {
        const r = await fetch(url);
        if (r.ok) { text = await r.text(); break; }
      } catch { /* next */ }
    }
    if (text === null) {
      main.textContent = location.protocol === "file:"
        ? `${main.dataset.md} could not be loaded. Open the site through a web server: run python -m http.server in the docs folder and visit http://localhost:8000.`
        : `${main.dataset.md} could not be loaded.`;
      return;
    }
    await guideStrip(main);
    main.innerHTML = marked.parse(text);
    callouts(main);
    relink(main);
    if (page === "index.html") hero(main);
    const heads = [...main.querySelectorAll("h2, h3")].map((h) => [h, h.textContent]);
    for (const [h, text] of heads) {
      h.id = slug(text);
      h.insertAdjacentHTML("beforeend", `<a class="anchor" href="#${h.id}" aria-label="link to this section">#</a>`);
    }
    for (const h of main.querySelectorAll("h4")) {
      h.id = slug(h.textContent);
      h.insertAdjacentHTML("beforeend", `<a class="anchor" href="#${h.id}" aria-label="link to this section">#</a>`);
    }
    const used = new Map();
    main.querySelectorAll("table").forEach((t) => {
      const first = t.querySelector("thead th")?.textContent.trim();
      if (OPTION_TABLES.includes(first)) optionList(t, used);
    });
    if ("toc" in main.dataset) {
      toc(main, heads);
      if (main.querySelector(".opt")) filter(main);
    }
    main.querySelectorAll("table").forEach((t) => {
      const box = document.createElement("div");
      box.className = "table";
      t.replaceWith(box);
      box.append(t);
      // phones show a row as a block: every cell after the first under its column's name
      const names = [...t.querySelectorAll("thead th")].map((th) => th.textContent.trim());
      t.querySelectorAll("tbody tr").forEach((tr) => [...tr.children].forEach((td, i) => {
        if (i && names[i] && names[i] !== "description") td.dataset.label = names[i];
      }));
    });
    window.addEventListener("hashchange", reveal);
    reveal();
  }

  // a section's target may sit inside folded options
  function reveal() {
    const el = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (!el) return;
    for (let d = el.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
    el.scrollIntoView();
    if (el.classList.contains("opt")) {
      el.classList.remove("hit");
      void el.offsetWidth;
      el.classList.add("hit");
    }
  }

  // option tables (first column "option", "argument", ...) as a list: name, description, default.
  // A row with only a bold first cell starts a group; the group "more" is folded.
  const OPTION_TABLES = ["option", "argument", "function", "key", "variable"];

  function optionList(t, used) {
    const names = [...t.querySelectorAll("thead th")].map((th) => th.textContent.trim());
    const section = t.closest("main").querySelectorAll("h2, h3");
    let owner = "";
    for (const h of section) if (h.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING) owner = h.id;
    const list = document.createElement("div");
    list.className = "opts";
    let box = list;
    for (const tr of t.querySelectorAll("tbody tr")) {
      const cells = [...tr.children];
      const group = cells[0].querySelector("strong");
      if (group && cells.slice(1).every((c) => !c.textContent.trim())) {
        const label = group.textContent.trim();
        if (label === "more") {
          box = document.createElement("details");
          box.className = "opt-more";
          box.innerHTML = "<summary></summary>";
          list.append(box);
        } else {
          box = list;
          list.insertAdjacentHTML("beforeend", `<div class="opt-group">${esc(label)}</div>`);
        }
        continue;
      }
      const row = document.createElement("div");
      row.className = "opt";
      const key = cells[0].querySelector("code")?.textContent.replace(/^-+/, "").replace(/\(.*$/, "").replace(/[^\w-]/g, "") || slug(cells[0].textContent);
      const id = owner ? `${owner}--${key}` : key;
      const n = (used.get(id) || 0) + 1;      // a repeated id gets -2, -3 (same rule as build_site.py)
      used.set(id, n);
      row.id = n > 1 ? `${id}-${n}` : id;
      const head = document.createElement("div");
      head.className = "opt-name";
      head.innerHTML = `<a class="opt-link" href="#${row.id}" aria-label="link to this option">${cells[0].innerHTML}</a>`;
      const body = document.createElement("div");
      body.className = "opt-desc";
      cells.slice(1).forEach((c, j) => {
        const name = names[j + 1];
        if (!c.innerHTML.trim()) return;
        if (name === "default" && c.textContent.trim() === "required") head.insertAdjacentHTML("beforeend", '<span class="opt-req">required</span>');
        else if (name === "default") body.insertAdjacentHTML("beforeend", `<div class="opt-def"><span>default</span> ${c.innerHTML}</div>`);
        else if (["description", "meaning", "returns"].includes(name) && names.length === 2 + names.includes("default")) {
          body.insertAdjacentHTML("afterbegin", `<div>${c.innerHTML}</div>`);
        } else body.insertAdjacentHTML("beforeend", `<div><span class="opt-label">${esc(name)}</span> ${c.innerHTML}</div>`);
      });
      row.append(head, body);
      box.append(row);
    }
    list.querySelectorAll("details.opt-more").forEach((d) => {
      const n = d.querySelectorAll(".opt").length;
      d.querySelector("summary").textContent = `${n} more option${n === 1 ? "" : "s"}`;
    });
    t.replaceWith(list);
  }

  // narrow the reference to the options that match
  function filter(main) {
    const box = document.createElement("div");
    box.className = "filter";
    box.innerHTML = '<input type="search" placeholder="Filter, e.g. lr or skin" aria-label="Filter options"><span class="filter-n" aria-live="polite"></span>';
    const input = box.querySelector("input"), count = box.querySelector(".filter-n");
    main.querySelector(".toc").prepend(box);
    const opts = [...main.querySelectorAll(".opt")];
    const blocks = [...main.querySelectorAll(".doc > *")];
    input.addEventListener("input", () => {
      const q = input.value.trim().toLowerCase();
      main.classList.toggle("filtering", !!q);
      let n = 0;
      for (const o of opts) {
        const hit = !q || o.textContent.toLowerCase().includes(q);
        o.hidden = !hit;
        n += hit;
      }
      main.querySelectorAll("details.opt-more").forEach((d) => {
        if (q) d.open = !!d.querySelector(".opt:not([hidden])");
      });
      // while filtering, show only the headings and lists that still hold a match
      let h2 = null, h3 = null;
      for (const el of blocks) {
        if (!q) { el.classList.remove("filtered-out"); continue; }
        if (el.tagName === "H2") { h2 = el; h3 = null; el.classList.add("filtered-out"); continue; }
        if (el.tagName === "H3") { h3 = el; el.classList.add("filtered-out"); continue; }
        const keep = el.classList.contains("opts") && el.querySelector(".opt:not([hidden])");
        el.classList.toggle("filtered-out", !keep);
        if (keep) { h2?.classList.remove("filtered-out"); h3?.classList.remove("filtered-out"); }
      }
      count.textContent = q ? `${n} match${n === 1 ? "" : "es"}` : "";
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && document.activeElement !== input && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
        e.preventDefault();
        input.focus();
      }
    });
  }

  function decorate(root) {
    // short inline code (flags, model names) is not broken at its hyphens
    root.querySelectorAll(":not(pre) > code").forEach((c) => c.textContent.length <= 28 && c.classList.add("nw"));
    frames(root);
    root.querySelectorAll("pre > code").forEach((code) => {
      const lang = (code.className.match(/language-(\w+)/) || [])[1];
      highlight(code, lang);
      if (lang !== "output") copyButton(code.parentElement);
      if (lang === "sh") installer(code);
    });
    // scrollable blocks are reachable by keyboard; blocks in hidden tabs have no size yet
    root.querySelectorAll("pre > code").forEach((el) => {
      if (el.scrollWidth > el.clientWidth || el.scrollHeight > el.clientHeight || el.closest("[hidden]")) el.tabIndex = 0;
    });
  }

  // info string: ```python title="run.py" tab="CPU"; ```output marks terminal output
  if (window.marked) {
    marked.use({ renderer: { code({ text, lang }) {
      const [name = "", ...rest] = (lang || "").split(/\s+/);
      const attr = Object.fromEntries([...rest.join(" ").matchAll(/(\w+)="([^"]*)"/g)].map((m) => [m[1], m[2]]));
      const data = ["title", "tab"].filter((k) => attr[k]).map((k) => ` data-${k}="${esc(attr[k])}"`).join("");
      return `<pre${name === "output" ? ' class="output"' : ""}${data}><code${name ? ` class="language-${esc(name)}"` : ""}>${esc(text)}\n</code></pre>\n`;
    } } });
  }

  const main = document.querySelector("main");
  main.id ||= "main";
  main.tabIndex = -1;
  document.body.prepend(Object.assign(document.createElement("a"), { className: "skip", href: "#" + main.id, textContent: "Skip to content" }));
  if (page !== "index.html") header();      // the home page has its links in the hero
  // <div data-widget="name"> mounts a widget of assets/widgets.js
  async function widgets(root) {
    const els = [...root.querySelectorAll("[data-widget]")];
    if (!els.length) return;
    const load = (tag, attrs) => new Promise((ok) => document.head.append(Object.assign(document.createElement(tag), attrs, { onload: ok, onerror: ok })));
    await Promise.all([load("link", { rel: "stylesheet", href: "assets/widgets.css" }), load("script", { src: "assets/widgets.js" })]);
    els.forEach((el) => window.ilmlipWidgets?.[el.dataset.widget]?.(el));
  }

  const ready = (main.dataset.md ? markdown(main) : Promise.resolve()).then(() => { decorate(main); crumbs(main); return widgets(main); });
  return { esc, highlight, copyButton, tabBar, ready };
})();
