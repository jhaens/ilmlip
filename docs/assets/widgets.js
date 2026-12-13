// Widgets mounted into <div data-widget="name"> by site.js: install, model-picker, speed-table.
window.ilmlipWidgets = (() => {
  const { esc, highlight, copyButton, tabBar } = site;
  const store = {
    get(key, fallback) { try { return { ...fallback, ...JSON.parse(localStorage.getItem(key)) }; } catch { return fallback; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode */ } },
  };
  let uid = 0;

  // radio buttons styled as segmented controls
  function radios(legend, options, value, onchange) {
    const name = `w${++uid}`;
    const box = document.createElement("fieldset");
    box.className = "w-field";
    box.innerHTML = `<legend>${esc(legend)}</legend><div class="w-seg">${options.map(([v, label]) =>
      `<label><input type="radio" name="${name}" value="${esc(v)}"${v === value ? " checked" : ""}><span>${esc(label)}</span></label>`).join("")}</div>`;
    box.addEventListener("change", (e) => onchange(e.target.value));
    return box;
  }

  // larger icon buttons with radio semantics (arrow keys move between them natively)
  const ICONS = {
    crystals: '<path d="M12 3l7.5 4.2v8.6L12 20l-7.5-4.2V7.2zM12 12l7.5-4.2M12 12L4.5 7.8M12 12v8"/>',
    molecules: '<circle cx="12" cy="8" r="3"/><circle cx="5.5" cy="17" r="2.2"/><circle cx="18.5" cy="17" r="2.2"/><path d="M10.4 10.5L7 15M13.6 10.5L17 15"/>',
    solidacids: '<path d="M4 4h16v16H4z"/><path d="M12 8l5 9H7zM12 8v5.5M12 13.5L7 17M12 13.5L17 17"/>',
    other: '<circle cx="6" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="18" cy="12" r="1.6"/>',
  };
  function tiles(legend, options, value, onchange) {
    const name = `w${++uid}`;
    const box = document.createElement("fieldset");
    box.className = "w-field";
    box.innerHTML = `<legend>${esc(legend)}</legend><div class="w-tiles">${options.map(([v, label, title]) =>
      `<label title="${esc(title || "")}"><input type="radio" name="${name}" value="${esc(v)}"${v === value ? " checked" : ""}><span>`
      + `<svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[v] || ""}</svg>`
      + `${esc(label)}</span></label>`).join("")}</div><p class="w-hint help"></p>`;
    box.addEventListener("change", (e) => onchange(e.target.value));
    return box;
  }

  function select(label, options, value, onchange) {
    const box = document.createElement("div");
    box.className = "w-field";
    const id = `w${++uid}`;
    box.innerHTML = `<label for="${id}">${esc(label)}</label><select id="${id}">${options.map(([v, l]) =>
      `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
    box.addEventListener("change", (e) => onchange(e.target.value));
    return box;
  }

  function codeBlock() {
    const pre = document.createElement("pre");
    pre.innerHTML = "<code></code>";
    copyButton(pre);
    const code = pre.firstChild;
    code.tabIndex = 0;
    return { pre, show(text, lang) { code.textContent = text; highlight(code, lang); } };
  }

  const failed = (el, what, page) => { el.innerHTML = `<p>The ${what} could not be loaded. See the <a href="${page}">table</a>.</p>`; };

  const install = (el) => {
    const EXTRAS = [
      ["jax", "JAX engine on the CPU", "Runs MD with the JAX engine on a CPU. The default C++ engine does not need it.", "cpu"],
      ["fused", "Fused GPU kernels", "cuEquivariance kernels for faster MD and training on NVIDIA GPUs.", "gpu"],
      ["d3", "D3 dispersion", "Grimme's D3 correction for energies, forces and stress (LGPL-3.0).", ""],
      ["wandb", "Weights & Biases", "Live training curves.", ""],
      ["mlflow", "MLflow", "Live training curves, kept in a local database.", ""],
    ];
    const state = store.get("w:install", { hw: "cpu", extras: [] });
    let manager = "pip";
    const out = codeBlock();
    const notes = document.createElement("ul");
    notes.className = "w-notes";

    function render() {
      const gpu = state.hw === "gpu";
      const extras = [...(gpu ? ["cuda12"] : []), ...EXTRAS.map((x) => x[0]).filter((id) => {
        const x = EXTRAS.find((e) => e[0] === id);
        return state.extras.includes(id) && (!x[3] || x[3] === state.hw);
      })];
      const spec = extras.length ? `"ilmlip[${extras.join(",")}]"` : "ilmlip";
      out.show(`${manager === "uv" ? "uv pip install" : "pip install"} ${spec}\npython -m ilmlip.doctor                    # checks the install\npython -m ilmlip.pretrained OAM-S-omat     # optional: fetch a model now (needs internet)`, "sh");
      notes.innerHTML = `<li>Python 3.12 or newer.</li>`
        + (gpu ? "<li><code>cuda12</code> is JAX with the matching CUDA 12 plugin; MD on the GPU needs it.</li>"
          : "<li>On a CPU, MD runs on the C++ engine; nothing else to install.</li>")
        + (extras.includes("fused") ? "<li><code>fused</code> installs JAX and the cuEquivariance packages; use it together with <code>cuda12</code>.</li>" : "");
      boxes.forEach(([x, row, input]) => {
        const off = x[3] && x[3] !== state.hw;
        row.hidden = off && x[3] === "cpu";
        input.disabled = off;
        input.checked = state.extras.includes(x[0]) && !off;
        row.classList.toggle("off", off);
        row.querySelector(".help").textContent = off && x[3] === "gpu" ? "Needs an NVIDIA GPU." : x[2];
      });
    }

    const boxes = EXTRAS.map((x) => {
      const row = document.createElement("div");
      row.className = "w-extra";
      row.innerHTML = `<label class="switch"><input type="checkbox"><span>${esc(x[1])}</span></label><div class="help"></div>`;
      const input = row.querySelector("input");
      input.addEventListener("change", () => {
        state.extras = input.checked ? [...state.extras, x[0]] : state.extras.filter((id) => id !== x[0]);
        store.set("w:install", state);
        render();
      });
      return [x, row, input];
    });

    const manBox = document.createElement("div");
    manBox.className = "w-field";
    manBox.innerHTML = `<div class="w-legend">Python tool</div>`;
    manBox.append(tabBar(["pip", "uv"], "pm", (label) => { manager = label; render(); }));
    const hw = radios("Hardware", [["cpu", "CPU only"], ["gpu", "NVIDIA GPU, CUDA 12"]], state.hw, (v) => {
      state.hw = v;
      store.set("w:install", state);
      render();
    });
    const extra = document.createElement("fieldset");
    extra.className = "w-field";
    extra.innerHTML = "<legend>Optional packages</legend>";
    extra.append(...boxes.map((b) => b[1]));
    const form = document.createElement("div");
    form.className = "w-form";
    form.append(manBox, hw, extra);
    const result = document.createElement("div");
    result.className = "w-out";
    result.setAttribute("aria-live", "polite");
    result.append(out.pre, notes);
    el.replaceChildren(form, result);
    el.classList.add("w-widget", "w-install");
    render();
  };

  const picker = async (el) => {
    let data;
    try { data = await (await fetch("assets/models.json")).json(); } catch { return failed(el, "model data", "#all-models"); }
    const state = store.get("w:picker", { material: "crystals", theory: "omat", stress: false, priority: "speed", hardware: "gpu" });
    const result = document.createElement("div");
    result.className = "w-out";
    result.setAttribute("aria-live", "polite");
    const out = codeBlock();
    const by = Object.fromEntries(data.models.map((m) => [m.name, m]));
    const WHY = {
      veryfast: "size XS, the fastest",
      speed: "size S, a good start",
      balanced: "size M, more accurate than S",
      accuracy: "the most accurate size",
    };

    function theories() {
      const m = data.materials[state.material];
      if (!m.theories.some((t) => t.key === state.theory)) state.theory = m.theories[0].key;
      return m.theories;
    }

    function render() {
      const th = theories();
      theoryBox.hidden = th.length < 2;
      material.querySelector(".w-hint").textContent = data.materials[state.material].label;
      stress.querySelector("input").checked = state.stress;
      const entry = data.picks[state.stress ? "stress" : "free"][`${state.material}/${state.theory}/${state.priority}/${state.hardware}`];
      const m = by[entry.model], fam = data.families[m.family];
      out.show(`from ilmlip import load_calculator\n\natoms.calc = load_calculator("${entry.model}")`, "python");
      const why = m.kind === "wise" ? "A weight average of ten runs: often more accurate, same cost."
        : `Trained on ${fam.label}; ${WHY[state.priority]}.`;
      const capped = state.priority === "accuracy" && state.hardware === "cpu" && fam.sizes.includes("XL");
      result.querySelector(".w-pick").innerHTML = `<p class="w-name">${esc(entry.model)}</p><p>${esc(why)}${capped ? ` On a CPU the picker stops at size ${data.cpu_max}.` : ""}${state.material === "other" ? ' To adapt it to your system, <a href="builder.html#finetune">fine-tune</a> it.' : ""}</p>`
        + (entry.warn ? `<p class="w-warn"><b>Note</b> ${esc(entry.warn)}.</p>` : "")
        + (entry.alts.length ? `<p class="w-sub">Alternatives</p><ul>${entry.alts.map((a) => `<li><code>${esc(a.model)}</code> ${esc(a.why)}</li>`).join("")}</ul>` : "")
        + '<p class="w-more">All models: <a href="#all-models">table</a>. How the names are built: <a href="#how-to-read-a-model-name">model names</a>.</p>';
    }

    const set = (k) => (v) => { state[k] = v; store.set("w:picker", state); render(); };
    const material = tiles("Material", Object.entries(data.materials).map(([k, v]) => [k, v.short, v.label]), state.material, (v) => {
      state.material = v;
      theoryBox.replaceWith(theoryBox = select("Level of theory", theories().map((t) => [t.key, t.label || t.key]), state.theory, set("theory")));
      store.set("w:picker", state);
      render();
    });
    let theoryBox = select("Level of theory", theories().map((t) => [t.key, t.label || t.key]), state.theory, set("theory"));
    const stress = document.createElement("div");
    stress.className = "w-field";
    stress.innerHTML = '<label class="switch"><input type="checkbox"><span>I need a stress (NPT, cell relaxation)</span></label>';
    stress.querySelector("input").addEventListener("change", (e) => set("stress")(e.target.checked));
    const form = document.createElement("div");
    form.className = "w-form";
    form.append(material, theoryBox, stress,
      radios("Priority", data.priorities.map((p) => [p.key, p.label]), state.priority, set("priority")),
      radios("Hardware", [["cpu", "CPU"], ["gpu", "GPU"]], state.hardware, set("hardware")));
    result.innerHTML = '<div class="w-pick"></div>';
    result.prepend(out.pre);
    el.replaceChildren(form, result);
    el.classList.add("w-widget", "w-picker");
    render();
  };

  const fmt = (v) => Math.round(v).toLocaleString("en");
  const ms = (v) => (v >= 100 ? String(Math.round(v)) : v.toPrecision(3));

  function sortable(columns, rows, caption) {
    const table = document.createElement("table");
    table.className = "w-sorted";
    table.innerHTML = `<caption>${esc(caption)}</caption><thead><tr>${columns.map((c) =>
      `<th scope="col"${c.num ? ' class="num"' : ""}><button type="button">${esc(c.label)}<span aria-hidden="true"></span></button></th>`).join("")}</tr></thead><tbody></tbody>`;
    let by = 0, dir = 1;
    const body = table.tBodies[0], heads = [...table.tHead.rows[0].cells];
    function paint() {
      const sorted = [...rows].sort((a, b) => {
        const x = a[by], y = b[by];
        return (x === y ? 0 : x == null ? 1 : y == null ? -1 : x < y ? -1 : 1) * dir;
      });
      body.innerHTML = sorted.map((r) => `<tr>${columns.map((c, i) =>
        `<td${c.num ? ' class="num"' : ""}>${r[i] == null ? "–" : c.fmt(r[i])}</td>`).join("")}</tr>`).join("");
      heads.forEach((th, i) => {
        th.setAttribute("aria-sort", i === by ? (dir > 0 ? "ascending" : "descending") : "none");
        th.querySelector("span").textContent = i === by ? (dir > 0 ? " ▲" : " ▼") : "";
      });
    }
    table.tHead.addEventListener("click", (e) => {
      const i = heads.indexOf(e.target.closest("th"));
      if (i < 0) return;
      dir = i === by ? -dir : 1;
      by = i;
      paint();
    });
    paint();
    return table;
  }

  const speedTable = async (el) => {
    let data;
    try { data = await (await fetch("assets/speed.json")).json(); } catch { return failed(el, "speed data", "#speed-on-gpu-and-cpu"); }
    const mace = new Map(data.mace);
    const views = {
      GPU: () => sortable(
        [{ label: "Atoms", num: true, fmt }, { label: "ILMlip S", num: true, fmt }, { label: "MACE-MP-0 small", num: true, fmt },
          { label: "ILMlip S, ms per step", num: true, fmt: ms }],
        data.gpu.map(([n, r]) => [n, r, mace.get(n) ?? null, n / r * 1000]),
        "Atom-steps per second on one NVIDIA B200. A dash: not measured; MACE-MP-0 small ran out of GPU memory above 50,000 atoms."),
      CPU: () => sortable(
        [{ label: "Atoms", num: true, fmt }, { label: "ILMlip S, 2 cores", num: true, fmt }, { label: "ms per step", num: true, fmt: ms }],
        data.cpu2.map(([n, r]) => [n, r, n / r * 1000]),
        "Atom-steps per second on a laptop CPU, two performance cores (C++ engine)."),
    };
    const panel = document.createElement("div");
    panel.className = "table w-table";
    const bar = tabBar(Object.keys(views), "perf", (label) => panel.replaceChildren(views[label]()));
    el.replaceChildren(bar, panel);
    el.classList.add("w-widget", "w-speed");
  };

  return { install, "model-picker": picker, "speed-table": speedTable };
})();
