// SVG plots with automatic scaling; colours come from the .pl-* CSS rules.
window.ilmlipPlots = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const lo = (a, s = Infinity) => a.reduce((m, v) => (v < m ? v : m), s), hi = (a, s = -Infinity) => a.reduce((m, v) => (v > m ? v : m), s);
  const W = 340, H = 156, L = 54, R = 10, T = 8, B = 38;

  function nice(lo, hi, n = 4) {
    if (!(hi > lo)) { const d = Math.abs(lo) * 0.05 || 1; lo -= d; hi += d; }
    const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
    const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
    const a = Math.floor(lo / step) * step, b = Math.ceil(hi / step) * step;
    const ticks = [];
    for (let v = a; v <= b + step / 2; v += step) ticks.push(+v.toPrecision(10));
    return { lo: a, hi: b, ticks, step };
  }

  function fmt(v, step) {
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e6 || a < 1e-4)) return v.toExponential(1);
    if (step) return v.toFixed(Math.min(8, Math.max(0, -Math.floor(Math.log10(step) + 1e-9))));
    return String(+v.toPrecision(5));
  }

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    parent?.append(e);
    return e;
  }

  // index of the value closest to x
  const nearest = (a, x) => a.reduce((j, v, i) => (Math.abs(v - x) < Math.abs(a[j] - x) ? i : j), 0);

  // a captioned plot in container: {box, val (the output beside the title), svg}
  function figure(container, title, attrs) {
    const box = document.createElement("figure");
    box.className = "plot";
    const cap = document.createElement("figcaption");
    const val = document.createElement("output");
    cap.append(Object.assign(document.createElement("span"), { textContent: title }), val);
    const svg = el("svg", attrs);
    box.append(cap, svg);
    container.append(box);
    return { box, val, svg };
  }

  // y grid lines, tick labels and the x label of a plot of height h; sx and sy map data to the view box
  function axes(svg, xr, yr, sx, sy, h, xlabel) {
    const grid = el("g", { class: "pl-grid" }, svg);
    for (const t of yr.ticks) {
      el("line", { x1: L, x2: W - R, y1: sy(t), y2: sy(t) }, grid);
      el("text", { x: L - 6, y: sy(t) + 3.5, "text-anchor": "end" }, grid).textContent = fmt(t, yr.step);
    }
    for (const t of xr.ticks) el("text", { x: sx(t), y: h - B + 14, "text-anchor": "middle" }, grid).textContent = fmt(t, xr.step);
    el("text", { x: L + (W - L - R) / 2, y: h - 6, "text-anchor": "middle", class: "pl-lab" }, grid).textContent = xlabel;
  }

  // create(container, {title, unit, xlabel, onpick}) -> {add, mark, remove}
  function create(container, { title, unit = "", xlabel = "step", onpick = null, onrange = null, last = true, xlim = null }) {
    // onrange(k, i): the user moved the start (k = 0) or end (k = 1) line to the point i
    const { box, val, svg } = figure(container, unit ? `${title} (${unit})` : title, { viewBox: `0 0 ${W} ${H}`, role: onrange ? "group" : "img", "aria-label": title });
    if (onpick) svg.classList.add("pick");
    let xs = [], ys = [], marked = null, sx = null, xr = null, shown2 = null, drag = null, place = null;
    // the fit line and its two handles stay the same elements over redraws, so a focused handle keeps the focus
    const over = el("g", {});

    function draw() {
      svg.replaceChildren();
      sx = null;
      if (!xs.length) { val.textContent = ""; return; }
      let x0 = xs[0], x1 = xs.at(-1), y0 = Infinity, y1 = -Infinity;
      for (const y of ys) { if (y < y0) y0 = y; if (y > y1) y1 = y; }
      xr = nice(x0, x1 > x0 ? x1 : x0 + 1, 4);
      if (xlim) xr = { ...xr, lo: xlim[0], hi: xlim[1], ticks: nice(...xlim, 4).ticks.filter((t) => t >= xlim[0] && t <= xlim[1]) };
      const yr = nice(y0, y1, 3);
      sx = (x) => L + ((x - xr.lo) / (xr.hi - xr.lo)) * (W - L - R);
      const sy = (y) => H - B - ((y - yr.lo) / (yr.hi - yr.lo)) * (H - B - T);
      axes(svg, xr, yr, sx, sy, H, xlabel);
      // long runs: the lowest and highest point of each of ~600 buckets draw the same line
      const pts = [], per = Math.ceil(xs.length / 600);
      for (let i = 0; i < xs.length; i += per) {
        let a = i, b = i;
        for (let j = i + 1; j < Math.min(i + per, xs.length); j++) { if (ys[j] < ys[a]) a = j; if (ys[j] > ys[b]) b = j; }
        for (const k of a === b ? [a] : [Math.min(a, b), Math.max(a, b)]) pts.push(`${sx(xs[k]).toFixed(1)},${sy(ys[k]).toFixed(1)}`);
      }
      el("polyline", { class: "pl-line", points: pts.join(" ") }, svg);
      if (onrange) {
        svg.append(over);
        place = () => {
          const [i0, i1, [y0, y1]] = shown2;
          for (const [k, v] of [["x1", sx(xs[i0])], ["x2", sx(xs[i1])], ["y1", sy(y0)], ["y2", sy(y1)]]) fitLine.setAttribute(k, v);
          [i0, i1].forEach((i, k) => { handles[k].setAttribute("transform", `translate(${sx(xs[i])} ${sy(k ? y1 : y0)})`); handles[k].setAttribute("aria-valuenow", +xs[i].toPrecision(3)); });
        };
        if (shown2) place();
      }
      if (xs.length <= 40) xs.forEach((x, i) => el("circle", { class: "pl-dot", cx: sx(x), cy: sy(ys[i]), r: 2.2 }, svg));
      let shown = ys.at(-1);
      if (marked != null) {
        const j = nearest(xs, marked);
        shown = ys[j];
        const g = el("g", { class: "pl-mark" }, svg);
        el("line", { x1: sx(xs[j]), x2: sx(xs[j]), y1: T, y2: H - B }, g);
        el("circle", { cx: sx(xs[j]), cy: sy(ys[j]), r: 4 }, g);
      }
      val.textContent = last || marked != null ? fmt(shown) : "";
      svg.setAttribute("aria-label", `${title}: ${xs.length} points, ${marked != null ? "at the shown frame" : "last"} ${fmt(shown)}${unit ? " " + unit : ""}`);
    }

    const at = (e) => {
      const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * W;
      return xr.lo + ((px - L) / (W - L - R)) * (xr.hi - xr.lo);
    };
    const fitLine = onrange && el("line", { class: "pl-fit" }, over);
    const handles = onrange ? [0, 1].map((k) => {
      const g = el("g", { class: "pl-handle", tabindex: 0, role: "slider", "aria-label": `Fit ${k ? "end" : "start"}, ${xlabel}` }, over);
      // a tick of a tenth of the plot height on the end of the fit line, in a much larger hit area
      const tick = (H - B - T) / 10;
      el("rect", { x: -12, y: -18, width: 24, height: 36 }, g);
      el("line", { x1: 0, x2: 0, y1: -tick / 2, y2: tick / 2 }, g);
      g.addEventListener("pointerdown", (e) => { drag = k; svg.setPointerCapture(e.pointerId); g.focus(); e.preventDefault(); });
      g.addEventListener("keydown", (e) => {
        const step = Math.max(1, Math.round(xs.length / 100)) * (e.shiftKey ? 10 : 1);
        const d = { ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step, Home: -xs.length, End: xs.length }[e.key];
        if (d) { e.preventDefault(); onrange(k, shown2[k] + d); }
      });
      return g;
    }) : [];
    if (onrange) {
      svg.addEventListener("pointermove", (e) => {
        if (drag == null) return;
        onrange(drag, nearest(xs, at(e)));
      });
      for (const t of ["pointerup", "pointercancel"]) svg.addEventListener(t, () => (drag = null));
    }

    svg.addEventListener("click", (e) => {
      if (onpick && sx && xs.length) onpick(xs[nearest(xs, at(e))]);
    });

    return {
      // points that start at or before the last x replace the series (a new NEB band, a new run)
      add(nx, ny) {
        nx = [].concat(nx); ny = [].concat(ny);
        if (!nx.length) return;
        if (xs.length && nx[0] < xs.at(-1)) { xs = []; ys = []; }
        for (let i = 0; i < nx.length; i++) if (Number.isFinite(ny[i])) { xs.push(nx[i]); ys.push(ny[i]); }
        draw();
      },
      mark(x) { marked = x; draw(); },
      range(i0, i1, ys01) { shown2 = [i0, i1, ys01]; place?.(); },      // handles at points i0, i1; fit line from ys01
      remove() { box.remove(); },
    };
  }

  // Stick spectrum with an optional broadened curve; {lines, curve, xlabel, onpick(i)}
  function spectrum(container, { lines, curve = null, xlabel = "cm⁻¹", onpick }) {
    const svg = el("svg", { viewBox: `0 0 ${W} 120`, role: "img", "aria-label": "Vibrational spectrum" });
    svg.classList.add("spec");
    container.append(svg);
    const H2 = 120, B2 = 34;
    const xv = lines.map((l) => l.x).concat(curve ? curve.x : []);
    const xr = nice(lo(xv, 0), hi(xv, 1), 4);
    const sx = (x) => L - 30 + ((x - xr.lo) / (xr.hi - xr.lo)) * (W - L + 30 - R);
    const ymax = hi(lines.map((l) => l.y ?? 1), 1e-12);
    const cmax = curve ? hi(curve.y, 1e-12) : 1;
    const sy = (y) => H2 - B2 - y * (H2 - B2 - T);
    const grid = el("g", { class: "pl-grid" }, svg);
    el("line", { x1: L - 30, x2: W - R, y1: H2 - B2, y2: H2 - B2 }, grid);
    for (const t of xr.ticks) el("text", { x: sx(t), y: H2 - B2 + 14, "text-anchor": "middle" }, grid).textContent = fmt(t, xr.step);
    el("text", { x: L - 30 + (W - L + 30 - R) / 2, y: H2 - 6, "text-anchor": "middle", class: "pl-lab" }, grid).textContent = xlabel;
    if (curve) el("polyline", { class: "pl-line pl-soft", points: curve.x.map((x, i) => `${sx(x).toFixed(1)},${sy(curve.y[i] / cmax * 0.9).toFixed(1)}`).join(" ") }, svg);
    const els = lines.map((l, i) => {
      const g = el("g", { class: "pl-stick" + (l.imag ? " imag" : "") + (l.rigid ? " rigid" : ""), "data-i": i }, svg);
      const x = sx(l.x);
      el("rect", { class: "hit", x: x - 5, y: T, width: 10, height: H2 - B2 - T }, g);
      el("line", { x1: x, x2: x, y1: sy(0), y2: sy(0.1 + 0.8 * (l.y ?? 1) / ymax) }, g);
      g.addEventListener("click", () => onpick(i));
      return g;
    });
    return { select(i) { els.forEach((g, k) => g.classList.toggle("on", k === i)); } };
  }
  // Energy against volume per atom: points (one per frame, step = their frame step), the fitted curve and
  // its minimum; {v, e, steps, curve: {v, e}, v0, e0, onpick(step)} -> {mark(step), remove}
  function eos(container, { v, e, steps, curve = null, v0 = null, e0 = null, onpick }) {
    const { box, val, svg } = figure(container, "Energy per atom (eV)", { viewBox: `0 0 ${W} ${H + 10}`, role: "img", "aria-label": "Energy against volume" });
    svg.classList.add("pick");
    const all = v.concat(curve ? curve.v : [], v0 != null ? [v0] : []), ally = e.concat(curve ? curve.e : []);
    const xr = nice(lo(all), hi(all), 4), yr = nice(lo(ally), hi(ally), 3);
    const h = H + 10;
    const sx = (x) => L + ((x - xr.lo) / (xr.hi - xr.lo)) * (W - L - R), sy = (y) => h - B - ((y - yr.lo) / (yr.hi - yr.lo)) * (h - B - T);
    axes(svg, xr, yr, sx, sy, h, "volume per atom (Å³)");
    if (curve) el("polyline", { class: "pl-line", points: curve.v.map((x, i) => `${sx(x).toFixed(1)},${sy(curve.e[i]).toFixed(1)}`).join(" ") }, svg);
    if (v0 != null) {
      const g = el("g", { class: "pl-min" }, svg);
      el("line", { x1: sx(v0), x2: sx(v0), y1: sy(e0), y2: h - B }, g);
      el("path", { d: `M${sx(v0) - 5},${sy(e0)}h10M${sx(v0)},${sy(e0) - 5}v10` }, g);
    }
    const dots = v.map((x, i) => {
      const d = el("circle", { class: "pl-dot", cx: sx(x), cy: sy(e[i]), r: 3.2, tabindex: 0 }, svg);
      d.append(Object.assign(document.createElementNS(NS, "title"), { textContent: `${fmt(x)} Å³, ${fmt(e[i])} eV` }));
      d.addEventListener("click", (ev) => { ev.stopPropagation(); onpick(steps[i]); });
      d.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); onpick(steps[i]); } });
      return d;
    });
    svg.addEventListener("click", (ev) => {
      const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W;
      onpick(steps[nearest(v.map(sx), px)]);
    });
    let ring = null;
    return {
      mark(step) {
        ring?.remove(); ring = null;
        const j = steps.indexOf(step);
        if (j < 0) return;
        ring = el("g", { class: "pl-mark" }, svg);
        el("circle", { cx: sx(v[j]), cy: sy(e[j]), r: 5 }, ring);
        val.textContent = `${fmt(v[j])} Å³, ${fmt(e[j])} eV`;
        svg.setAttribute("aria-label", `Energy against volume: frame at ${fmt(v[j])} Å³ per atom`);
      },
      remove() { box.remove(); },
    };
  }

  // Phonon bands along a path with labelled points, and the density of states beside them on the same frequency axis;
  // {x, bands: [branch][k], special, labels, dos: {f, g}}
  function bands(container, { x, bands, special, labels, dos }) {
    const BW = 232, DW = 88, GAP = 8, h = 220, B2 = 30, TOT = L + BW + GAP + DW + R;
    const svg = el("svg", { viewBox: `0 0 ${TOT} ${h}`, role: "img", "aria-label": "Phonon band structure and density of states" });
    container.append(svg);
    const flat = bands.flat(), yr = nice(lo(flat, 0), hi(flat), 5);
    const sy = (f) => h - B2 - ((f - yr.lo) / (yr.hi - yr.lo)) * (h - B2 - T);
    const xmax = x[x.length - 1] || 1, sx = (v) => L + (v / xmax) * BW;
    const grid = el("g", { class: "pl-grid" }, svg);
    for (const t of yr.ticks) {
      el("line", { x1: L, x2: L + BW + GAP + DW, y1: sy(t), y2: sy(t) }, grid);
      el("text", { x: L - 6, y: sy(t) + 3.5, "text-anchor": "end" }, grid).textContent = fmt(t, yr.step);
    }
    el("text", { x: 12, y: (h - B2 + T) / 2, "text-anchor": "middle", class: "pl-lab", transform: `rotate(-90 12 ${(h - B2 + T) / 2})` }, grid).textContent = "frequency (THz)";
    special.forEach((v, i) => {
      el("line", { x1: sx(v), x2: sx(v), y1: T, y2: h - B2 }, grid).setAttribute("stroke-dasharray", "2 3");
      el("text", { x: sx(v), y: h - B2 + 14, "text-anchor": "middle" }, grid).textContent = labels[i];
    });
    for (const b of bands) el("polyline", { class: "pl-branch", points: x.map((v, i) => `${sx(v).toFixed(1)},${sy(b[i]).toFixed(1)}`).join(" ") }, svg);
    const gmax = hi(dos.g, 1e-12), x0 = L + BW + GAP;
    const pts = dos.f.map((f, i) => `${(x0 + (dos.g[i] / gmax) * DW).toFixed(1)},${sy(f).toFixed(1)}`);
    el("polygon", { class: "pl-fill", points: `${x0},${sy(dos.f[0])} ${pts.join(" ")} ${x0},${sy(dos.f[dos.f.length - 1])}` }, svg);
    el("text", { x: x0 + DW / 2, y: h - B2 + 14, "text-anchor": "middle" }, grid).textContent = "DOS";
    return { remove() { svg.remove(); } };
  }

  return { create, spectrum, eos, bands, nearest };
})();
