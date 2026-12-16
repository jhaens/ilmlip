const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const NS = 'http://www.w3.org/2000/svg';

export function fmt(v, digits = 4) {
  if (v == null || Number.isNaN(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v), s = v < 0 ? '−' : '';
  if (a < 1e-3 || a > 1e4) {
    const [m, e] = a.toExponential(digits - 1).split('e');
    const mant = m.includes('.') ? m.replace(/\.?0+$/, '') : m;
    return `${s}${mant}×10${[...String(+e)].map(c => SUP[c]).join('')}`;
  }
  let t = a.toPrecision(digits);
  if (t.includes('e')) t = String(+t);
  if (t.includes('.')) t = t.replace(/\.?0+$/, '');
  return s + t;
}

const el = (tag, cls, parent, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  parent?.appendChild(e);
  return e;
};
const svg = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent?.appendChild(e);
  return e;
};

let tipEl;
export const tooltip = {
  show(text, x, y) {
    if (!tipEl) {
      tipEl = el('div', 'w-tip', document.body);
      document.addEventListener('pointerdown', e => { if (e.pointerType === 'touch' && !e.target.closest('[data-tip]')) tooltip.hide(); });
    }
    tipEl.textContent = text;
    tipEl.style.display = 'block';
    const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
    tipEl.style.left = Math.max(4, Math.min(x + 14, innerWidth - w - 4)) + 'px';
    tipEl.style.top = Math.max(4, y - h - 10 < 4 ? y + 18 : y - h - 10) + 'px';
  },
  hide() { if (tipEl) tipEl.style.display = 'none'; },
};

// pointer hover and touch tap on host; info(event) -> {text, ...} or null
export function track(host, info, onMove, onLeave) {
  host.dataset.tip = '';
  const move = e => {
    const r = info(e);
    if (!r) { tooltip.hide(); onLeave?.(); return; }
    tooltip.show(r.text, e.clientX, e.clientY);
    onMove?.(r, e);
  };
  host.addEventListener('pointermove', move);
  host.addEventListener('pointerdown', move);
  host.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') { tooltip.hide(); onLeave?.(); } });
}

// viridis at 11 stops; signed values map to t = (1 + sign sqrt(|v| / max)) / 2, so 0 sits at the middle
const VIR = [[68, 1, 84], [72, 36, 117], [65, 68, 135], [53, 95, 141], [42, 120, 142], [33, 145, 140],
  [34, 168, 132], [68, 191, 112], [122, 209, 81], [189, 223, 38], [253, 231, 37]];
export function viridis(t) {
  const x = Math.min(1, Math.max(0, t)) * 10, k = Math.min(9, Math.floor(x)), f = x - k;
  return VIR[k].map((a, q) => Math.round(a + (VIR[k + 1][q] - a) * f));
}
const level = (v, max) => (max > 0 ? 0.5 + 0.5 * Math.sign(v) * Math.sqrt(Math.min(1, Math.abs(v) / max)) : 0.5);
const tint = (v, max) => `rgb(${viridis(level(v, max)).join(',')})`;
const absMax = a => a.reduce((m, v) => (Number.isFinite(v) ? Math.max(m, Math.abs(v)) : m), 0);
const flat = v => v.flat(Infinity);
const to2D = v => (Array.isArray(v[0]) ? v : [v]);

export function grid(host, values, opts = {}) {
  const { rowLabels, colLabels, cat, cell = 11, title, caption, onHover, onLeave, compact } = opts;
  let data = to2D(values), max = opts.max;
  const root = el('div', `w-block${cat ? ' w-' + cat : ''}`, host);
  if (title) el('div', 'w-title', root, title);
  const wrap = el('div', 'w-wrap', root);
  const useCL = !compact && colLabels, useRL = !compact && rowLabels;
  if (!useRL) wrap.style.gridTemplateColumns = 'auto';
  if (useCL && useRL) el('div', null, wrap);
  const cl = useCL ? el('div', 'w-cl', wrap) : null;
  if (cl) { cl.style.gridColumn = useRL ? 2 : 1; colLabels.forEach(l => el('span', null, cl, l)); }
  const rl = useRL ? el('div', 'w-rl', wrap) : null;
  if (rl) rowLabels.forEach(l => el('span', null, rl, l));
  const cells = el('div', 'w-cells', wrap);
  cells.style.setProperty('--cell', cell + 'px');
  if (caption) el('p', 'w-cap', root, caption);

  const paint = () => {
    const sc = opts.scale ?? (x => x), nr = data.length, nc = data[0].length, m = max ?? absMax(flat(data).map(sc));
    cells.style.gridTemplateColumns = `repeat(${nc}, var(--cell))`;
    cells.replaceChildren();
    data.forEach((row, r) => row.forEach((v, c) => {
      const i = el('i', null, cells);
      if (!Number.isFinite(v)) { i.className = 'empty'; return; }
      i.style.background = tint(sc(v), m);
      i.dataset.r = r; i.dataset.c = c;
    }));
    if (rl) rl.style.cssText = `grid-template-rows:repeat(${nr},${cell}px);row-gap:1px;padding:3.5px 0`;
    if (cl) cl.style.cssText += `;grid-template-columns:repeat(${nc},${cell}px);column-gap:1px;padding:0 3.5px`;
  };
  paint();

  track(cells, e => {
    const t = e.target.closest('i:not(.empty)');
    if (!t) return null;
    const r = +t.dataset.r, c = +t.dataset.c, v = data[r][c];
    const lab = opts.label?.(r, c) ?? ([rowLabels?.[r], colLabels?.[c]].filter(x => x != null).join(', ') || `[${r}, ${c}]`);
    return { r, c, v, text: `${lab}\n${fmt(v)}` };
  }, h => onHover?.(h.r, h.c, h.v), () => onLeave?.());

  const clear = () => cells.querySelectorAll('.hl').forEach(n => n.classList.remove('hl'));
  return {
    el: root,
    highlight(list) {
      clear();
      const nc = data[0].length;
      for (const [r, c] of list) cells.children[r * nc + c]?.classList.add('hl');
    },
    clear,
    set(v) { data = to2D(v); paint(); },
  };
}

export function stair(host, blocks, opts = {}) {
  const root = el('div', 'w-stair', host);
  const max = opts.max ?? absMax(blocks.flatMap(b => flat(b.values)));
  const grids = blocks.map((b, k) => {
    const row = el('div', 'w-row', root);
    el('span', 'w-lab', row, b.name ?? `ℓ = ${k}`);
    return grid(row, b.values, { cell: 11, ...opts, ...b, max, compact: true, title: null });
  });
  return { el: root, blocks: grids, highlight: (k, cells) => grids.forEach((g, i) => (i === k ? g.highlight(cells) : g.clear())), clear: () => grids.forEach(g => g.clear()) };
}

const niceTicks = (lo, hi, n = 4) => {
  const step0 = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map(m => m * p).find(s => s >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(10));
  return out;
};

export function line(host, x, series, opts = {}) {
  const { xLabel, yLabel, marker, height = 160, onHoverX } = opts;
  const W = opts.width ?? 520, m = { l: 46, r: 10, t: 8, b: xLabel ? 34 : 22 };
  const ys = series.flatMap(s => s.y);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
  const x0 = x[0], x1 = x[x.length - 1];
  const sx = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const sy = v => height - m.b - (v - y0) / (y1 - y0) * (height - m.t - m.b);
  const box = el('div', 'w-block', host);
  box.style.display = 'block';
  const s = svg('svg', { class: 'w-svg', viewBox: `0 0 ${W} ${height}` }, box);
  niceTicks(y0, y1).forEach(v => {
    svg('line', { class: 'grid', x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, s);
    svg('text', { x: m.l - 6, y: sy(v) + 4, 'text-anchor': 'end' }, s).textContent = fmt(v, 3);
  });
  niceTicks(x0, x1, 5).forEach(v => svg('text', { x: sx(v), y: height - m.b + 15, 'text-anchor': 'middle' }, s).textContent = fmt(v, 3));
  svg('path', { class: 'ax', d: `M${m.l} ${m.t}V${height - m.b}H${W - m.r}` }, s);
  if (xLabel) svg('text', { x: (m.l + W - m.r) / 2, y: height - 4, 'text-anchor': 'middle' }, s).textContent = xLabel;
  if (yLabel) svg('text', { x: 0, y: m.t + 4, 'text-anchor': 'start', style: 'font-size:11px' }, s).textContent = yLabel;
  series.forEach(se => svg('path', {
    d: 'M' + x.map((v, i) => `${sx(v).toFixed(1)} ${sy(se.y[i]).toFixed(1)}`).join('L'),
    fill: 'none', stroke: se.color, 'stroke-width': se.width ?? 1.8, 'stroke-linejoin': 'round',
  }, s));
  const at = v => { // interpolate each series at v
    let i = x.findIndex(q => q >= v); i = i < 1 ? 1 : i;
    const f = (v - x[i - 1]) / (x[i] - x[i - 1]);
    return series.map(se => se.y[i - 1] + f * (se.y[i] - se.y[i - 1]));
  };
  const mk = svg('g', {}, s), cur = svg('g', { opacity: .5 }, s);
  const draw = (g, v) => {
    g.replaceChildren();
    if (v == null || v < x0 || v > x1) return;
    svg('line', { class: 'mk', x1: sx(v), x2: sx(v), y1: m.t, y2: height - m.b }, g);
    at(v).forEach((y, k) => svg('circle', { cx: sx(v), cy: sy(y), r: 3.5, fill: series[k].color, stroke: 'var(--bg)', 'stroke-width': 1.5 }, g));
  };
  draw(mk, marker);
  const hit = svg('rect', { class: 'hit', x: m.l, y: m.t, width: W - m.l - m.r, height: height - m.t - m.b }, s);
  track(hit, e => {
    const b = s.getBoundingClientRect(), v = x0 + ((e.clientX - b.left) / b.width * W - m.l) / (W - m.l - m.r) * (x1 - x0);
    if (v < x0 || v > x1) return null;
    const ysv = at(v);
    return { v, text: [`${xLabel ?? 'x'} ${fmt(v)}`, ...series.map((se, k) => `${se.label ?? 'y'} ${fmt(ysv[k])}`)].join('\n') };
  }, h => { draw(cur, h.v); onHoverX?.(h.v); }, () => { cur.replaceChildren(); onHoverX?.(null); });
  if (series.some(se => se.label)) {
    const lg = el('div', 'w-cap', box);
    lg.style.cssText = 'display:flex;gap:12px;flex-wrap:wrap';
    series.filter(se => se.label).forEach(se => {
      const t = el('span', null, lg, ' ' + se.label);
      const d = el('span', null); d.style.cssText = `display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;background:${se.color}`;
      t.prepend(d);
    });
  }
  return { el: s, setMarker(v) { draw(mk, v); } };
}

export function bars(host, values, opts = {}) {
  const { cat, labels, height = 110, max: mx, title } = opts;
  const n = values.length, avail = host.clientWidth ? host.clientWidth - 24 : 0, bw = avail ? (avail - 8) / n : opts.bw ?? 16, W = n * bw + 8, bottom = height - (labels ? 16 : 4);
  const pos = values.every((v) => v >= 0), neg = values.every((v) => v <= 0);
  const mid = pos ? bottom : neg ? 4 : (bottom + 4) / 2, m = mx ?? absMax(values), half = pos || neg ? bottom - 8 : mid - 4;
  const root = el('div', `w-block${cat ? ' w-' + cat : ''}`, host);
  if (title) el('div', 'w-title', root, title);
  const s = svg('svg', { class: 'w-svg', viewBox: `0 0 ${W} ${height}`, style: avail ? 'width:100%' : `width:${W}px` }, root);
  svg('line', { class: 'ax', x1: 0, x2: W, y1: mid, y2: mid }, s);
  values.forEach((v, i) => {
    const h = m ? Math.abs(v) / m * half : 0;
    svg('rect', { class: 'bar' + (v < 0 ? ' neg' : ''), x: 4 + i * bw + 1.5, width: bw - 3, y: v < 0 ? mid : mid - h, height: Math.max(h, 0.5), rx: 1.5, 'data-i': i }, s);
    if (labels) svg('text', { x: 4 + i * bw + bw / 2, y: height - 2, 'text-anchor': 'middle', style: 'font-size:9.5px' }, s).textContent = labels[i];
  });
  track(s, e => {
    const i = e.target.dataset?.i;
    return i == null ? null : { i: +i, text: `${labels?.[i] ?? `#${i}`}\n${fmt(values[i])}` };
  }, h => opts.onHover?.(h.i, values[h.i]), () => opts.onLeave?.());
  return { el: root };
}

export function matrix(host, { shape, scale, b64 }, opts = {}) {
  const [R, C] = shape, { height = 256 } = opts;
  const bin = atob(b64), codes = new Int8Array(R * C);
  for (let i = 0; i < codes.length; i++) codes[i] = bin.charCodeAt(i) << 24 >> 24;
  const sorted = Array.from(codes, Math.abs).sort((a, b) => a - b), m = opts.max ?? (sorted[Math.floor(0.99 * (sorted.length - 1))] || 1);  // a few large weights would wash out the rest
  const root = el('div', 'w-mat', host), cv = el('canvas', null, root);
  const dh = height, dw = Math.round(height * C / R * (opts.stretch ?? 1)), dpr = Math.min(3, Math.max(1, devicePixelRatio || 1));
  cv.style.cssText = `height:${dh}px;width:${dw}px`;
  const draw = () => {
    const ow = Math.max(1, Math.round(dw * dpr)), oh = Math.max(1, Math.round(dh * dpr));
    cv.width = ow; cv.height = oh;
    const lut = new Uint8ClampedArray(256 * 3);
    for (let c = -128; c < 128; c++) lut.set(viridis(level(c, m)), (c + 128) * 3);
    const img = new ImageData(ow, oh), rs = R / oh, cs = C / ow;
    for (let y = 0; y < oh; y++) {
      const r0 = Math.floor(y * rs), r1 = Math.max(r0 + 1, Math.floor((y + 1) * rs));
      for (let x = 0; x < ow; x++) {
        const c0 = Math.floor(x * cs), c1 = Math.max(c0 + 1, Math.floor((x + 1) * cs));
        let a = 0, b = 0, g = 0, n = 0;
        for (let r = r0; r < r1; r++) for (let c = c0; c < c1; c++) { const k = (codes[r * C + c] + 128) * 3; a += lut[k]; b += lut[k + 1]; g += lut[k + 2]; n++; }
        const o = (y * ow + x) * 4;
        img.data[o] = a / n; img.data[o + 1] = b / n; img.data[o + 2] = g / n; img.data[o + 3] = 255;
      }
    }
    cv.getContext('2d').putImageData(img, 0, 0);
  };
  draw();
  const box = (cls, x, y, w, h) => {
    const d = el('div', 'hl', root), b = cv.getBoundingClientRect(), px = b.width / C, py = b.height / R;
    d.style.cssText = `left:${x * px}px;top:${y * py}px;width:${Math.max(w * px, 2)}px;height:${Math.max(h * py, 2)}px`;
    return d;
  };
  const marks = [];
  const mark = (rows, cols) => {
    marks.splice(0).forEach(d => d.remove());
    rows?.forEach(r => marks.push(box('r', 0, r, C, 1)));
    cols?.forEach(c => marks.push(box('c', c, 0, 1, R)));
  };
  mark(opts.highlightRows, opts.highlightCols);
  track(cv, e => {
    const b = cv.getBoundingClientRect();
    const c = Math.floor((e.clientX - b.left) / b.width * C), r = Math.floor((e.clientY - b.top) / b.height * R);
    if (r < 0 || c < 0 || r >= R || c >= C) return null;
    return { r, c, text: `row ${r}, col ${c}\n${fmt(codes[r * C + c] * scale)}` };
  }, h => opts.onHover?.(h.r, h.c, codes[h.r * C + h.c] * scale), () => opts.onLeave?.());
  return {
    el: root, shape, get: (r, c) => codes[r * C + c] * scale,
    highlightCol(c) { mark(null, c == null ? [] : [c]); },
    highlight: mark,
  };
}
