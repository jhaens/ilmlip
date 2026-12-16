import { fmt, tooltip, viridis, track } from './widgets.js';

const NS = 'http://www.w3.org/2000/svg', W = 340;
const S = (tag, a = {}, p, t) => {
  const e = document.createElementNS(NS, tag);
  for (const k in a) e.setAttribute(k, a[k]);
  if (t != null) e.textContent = t;
  p?.appendChild(e);
  return e;
};
const H = (tag, cls, p, t) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (t != null) e.textContent = t;
  p?.appendChild(e);
  return e;
};
const canvas = (host, h) => {
  const box = H('div', 'p-box', host);
  return { box, s: S('svg', { class: 'w-svg', viewBox: `0 0 ${W} ${h}` }, box) };
};
const vir = t => `rgb(${viridis(t).join(',')})`;
const range = a => { let lo = Infinity, hi = -Infinity; for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
const hover = (n, text) => {
  n.dataset.tip = '';
  n.addEventListener('pointermove', e => tooltip.show(text, e.clientX, e.clientY));
  n.addEventListener('pointerleave', () => tooltip.hide());
};
const ticks = (lo, hi, n = 4) => {
  const s0 = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(s0));
  const st = [1, 2, 5, 10].map(m => m * p).find(s => s >= s0), out = [];
  for (let v = Math.ceil(lo / st) * st; v <= hi + st * 1e-9; v += st) out.push(+v.toPrecision(10));
  return out;
};
const txt = (s, x, y, t, anchor = 'middle', extra = {}) => S('text', { x, y, 'text-anchor': anchor, ...extra }, s, t);

function frame(host, { x0, x1, y0, y1, height, xLabel, yLabel }) {
  const m = { l: 40, r: 10, t: yLabel ? 16 : 8, b: xLabel ? 34 : 22 };
  const { box, s } = canvas(host, height);
  const sx = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const sy = v => height - m.b - (v - y0) / (y1 - y0) * (height - m.t - m.b);
  ticks(y0, y1).forEach(v => {
    S('line', { class: 'grid', x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, s);
    txt(s, m.l - 6, sy(v) + 4, fmt(v, 3), 'end');
  });
  ticks(x0, x1, 5).forEach(v => txt(s, sx(v), height - m.b + 15, fmt(v, 3)));
  S('path', { class: 'ax', d: `M${m.l} ${m.t}V${height - m.b}H${W - m.r}` }, s);
  if (xLabel) txt(s, (m.l + W - m.r) / 2, height - 4, xLabel);
  if (yLabel) txt(s, 0, 10, yLabel, 'start', { style: 'font-size:11px' });
  return { box, s, sx, sy, m };
}

export function periodicTable(host, { marks = [] } = {}) {
  const c = 9.1, x0 = 24, y0 = 18, h = y0 + 7 * c + 22;
  const { box, s } = canvas(host, h);
  const col = z => group_period(z);
  const mark = new Map(marks.map(m => [m.Z, m]));
  for (let z = 1; z <= 118; z++) {
    const [g, p] = col(z), m = mark.get(z);
    S('rect', { x: x0 + (g - 1) * c, y: y0 + (p - 1) * c, width: c - 1.2, height: c - 1.2, rx: 1.5, fill: m ? m.color : 'var(--line)', stroke: m ? 'none' : 'var(--track)', 'stroke-width': .5 }, s);
  }
  for (const m of marks) {
    const [g, p] = col(m.Z), x = x0 + (g - 1) * c + c / 2 - .6, y = y0 + p * c + 9;
    txt(s, x, y, m.label, 'middle', { style: `fill:${m.color};font-weight:600;font-size:12px`, 'paint-order': 'stroke', stroke: 'var(--bg)', 'stroke-width': 3 });
  }
  txt(s, x0 + 16 * c, 11, 'group (1 to 32 columns, f-block inline)', 'middle', { style: 'font-size:11px' });
  txt(s, 4, y0 + 3.5 * c + 4, 'period', 'middle', { style: 'font-size:11px', transform: `rotate(-90 4 ${y0 + 3.5 * c})` });
  for (let p = 1; p <= 7; p++) txt(s, x0 - 5, y0 + (p - .35) * c, p, 'end', { style: 'font-size:9px;fill:var(--faint)' });
  return { el: box };
}

function group_period(Z) {
  if (Z <= 2) return [Z === 1 ? 1 : 32, 1];
  if (Z <= 10) return [Z <= 4 ? Z - 2 : Z + 22, 2];
  if (Z <= 18) return [Z <= 12 ? Z - 10 : Z + 14, 3];
  if (Z <= 36) return [Z <= 20 ? Z - 18 : Z - 4, 4];
  if (Z <= 54) return [Z <= 38 ? Z - 36 : Z - 22, 5];
  if (Z <= 86) return [Z - 54, 6];
  return [Z - 86, 7];
}

export function scatter(host, points, opts = {}) {
  const { xLabel, yLabel, height = 220 } = opts, m = { l: yLabel ? 22 : 8, r: 8, t: 8, b: xLabel ? 24 : 8 };
  const { box, s } = canvas(host, height);
  const [xa, xb] = range(points.map(p => p.x)), [ya, yb] = range(points.map(p => p.y));
  const sx = v => m.l + (v - xa) / (xb - xa || 1) * (W - m.l - m.r), sy = v => height - m.b - (v - ya) / (yb - ya || 1) * (height - m.t - m.b);
  S('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: height - m.t - m.b, rx: 8, fill: 'color-mix(in srgb, var(--fg) 2.5%, transparent)' }, s);
  if (xLabel) txt(s, W / 2, height - 4, xLabel);
  if (yLabel) txt(s, 13, (m.t + height - m.b) / 2, yLabel, 'middle', { transform: `rotate(-90 13 ${(m.t + height - m.b) / 2})` });
  const dots = [...points].sort((a, b) => !!a.hl - !!b.hl);
  for (const p of dots) {
    const d = S('circle', { cx: sx(p.x), cy: sy(p.y), r: p.hl ? 5 : 2.6, fill: p.hl || 'var(--faint)', opacity: p.hl ? 1 : .55, stroke: p.hl ? 'var(--bg)' : 'none', 'stroke-width': 1.2 }, s);
    hover(d, `${p.name ?? p.label ?? ''}   ${fmt(p.x, 3)}, ${fmt(p.y, 3)}`.trim());
  }
  const placed = [];
  for (const p of [...points].filter(p => p.label).sort((a, b) => !!b.hl - !!a.hl)) {
    const w = p.label.length * (p.hl ? 7.5 : 6.3), x = sx(p.x) + (sx(p.x) + w + 8 > W ? -w - 6 : 6), y = sy(p.y) - 6;
    if (!p.hl && placed.some(q => x < q.x + q.w && q.x < x + w && Math.abs(y - q.y) < 12)) continue;
    placed.push({ x, w, y });
    txt(s, x, y + 3, p.label, 'start', { style: p.hl ? `font-weight:700;fill:${p.hl}` : 'font-size:10.5px;fill:var(--faint)' });
  }
  return { el: box };
}

export function angular(u, lmax) {
  const [x, y, z] = u, cs = [1], sn = [0];
  for (let k = 0; k < lmax; k++) { cs.push(x * cs[k] - y * sn[k]); sn.push(y * cs[k] + x * sn[k]); }
  const fact = n => (n < 2 ? 1 : n * fact(n - 1)), d = {};
  for (let k = 0; k <= lmax; k++) {
    let df = 1; for (let i = 1; i < 2 * k; i += 2) df *= i;
    d[k + ',' + k] = df;
    if (k < lmax) d[`${k + 1},${k}`] = (2 * k + 1) * z * df;
    for (let l = k + 2; l <= lmax; l++) d[`${l},${k}`] = ((2 * l - 1) * z * d[`${l - 1},${k}`] - (l + k - 1) * d[`${l - 2},${k}`]) / (l - k);
  }
  const out = [];
  for (let l = 0; l <= lmax; l++) for (let m = -l; m <= l; m++) {
    const k = Math.abs(m);
    out.push(Math.sqrt((m === 0 ? 1 : 2) * (2 * l + 1) * fact(l - k) / fact(l + k)) * d[`${l},${k}`] * (m < 0 ? sn[k] : cs[k]));
  }
  return out;
}

export function harmonics3d(host, { rhat, lmax = 2, view }) {
  const n = Math.hypot(...rhat), r = rhat.map(v => v / n);
  const [A, B, Cz] = view ?? (() => { const a = [0.94, -0.34, 0], b = [0.12, 0.33, 0.94], c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; return [a, b, c]; })();
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const cw = 66, rowH = 96, R = 25, NT = 22, NP = 44, H0 = (lmax + 1) * rowH + 8;
  const box = H('div', 'p-box', host), cv = H('canvas', null, box), dpr = Math.min(3, devicePixelRatio || 1);
  cv.style.cssText = `width:100%;aspect-ratio:${W}/${H0};display:block`;
  cv.width = W * dpr; cv.height = H0 * dpr;
  const g = cv.getContext('2d'); g.scale(dpr, dpr);
  const cs = getComputedStyle(host), col = k => cs.getPropertyValue(k).trim() || '#888';
  const pos = viridis(0.82), neg = viridis(0.18), y0 = angular(r, lmax), cells = [];
  const grid = [];
  for (let t = 0; t <= NT; t++) for (let p = 0; p <= NP; p++) {
    const th = Math.PI * t / NT, ph = 2 * Math.PI * p / NP, u = [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
    grid.push({ u, Y: angular(u, lmax) });
  }
  const V = (t, p) => grid[t * (NP + 1) + p];
  for (let l = 0; l <= lmax; l++) for (let m = -l; m <= l; m++) {
    const idx = l * l + l + m, cx = (W - (2 * l + 1) * cw) / 2 + (m + l + .5) * cw, cy = l * rowH + 38;
    let mx = 0; for (const v of grid) mx = Math.max(mx, Math.abs(v.Y[idx]));
    const sc = R / (mx || 1), P = v => { const q = v.u.map(x => x * Math.abs(v.Y[idx]) * sc); return [cx + dot(q, A), cy - dot(q, B), dot(q, Cz)]; };
    const quads = [];
    for (let t = 0; t < NT; t++) for (let p = 0; p < NP; p++) {
      const vs = [V(t, p), V(t + 1, p), V(t + 1, p + 1), V(t, p + 1)], pts = vs.map(P);
      const sg = vs.reduce((a, v) => a + v.Y[idx], 0);
      const e1 = [pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2]], e2 = [pts[3][0] - pts[1][0], pts[3][1] - pts[1][1], pts[3][2] - pts[1][2]];
      const nz = e1[0] * e2[1] - e1[1] * e2[0], nl = Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], nz) || 1;
      quads.push({ pts, z: (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) / 4, sg, sh: Math.abs(nz) / nl });
    }
    quads.sort((a, b) => a.z - b.z);
    for (const q of quads) {
      const c = q.sg >= 0 ? pos : neg, k = 0.55 + 0.45 * q.sh;
      g.fillStyle = `rgb(${c.map(x => Math.round(x * k)).join(',')})`;
      g.beginPath(); q.pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); g.fill();
      g.strokeStyle = g.fillStyle; g.lineWidth = 0.6; g.stroke();
    }
    const val = y0[idx], tip = r.map(x => x * Math.abs(val) * sc), L = R + 8;
    const ex = cx + dot(r, A) * L, ey = cy - dot(r, B) * L;
    g.strokeStyle = col('--accent'); g.fillStyle = col('--accent'); g.lineWidth = 1.6; g.lineCap = 'round';
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(ex, ey); g.stroke();
    const ang = Math.atan2(ey - cy, ex - cx), hl = Math.hypot(ex - cx, ey - cy) > 6 ? 5 : 0;
    if (hl) { g.beginPath(); g.moveTo(ex, ey); g.lineTo(ex - hl * Math.cos(ang - .5), ey - hl * Math.sin(ang - .5)); g.lineTo(ex - hl * Math.cos(ang + .5), ey - hl * Math.sin(ang + .5)); g.closePath(); g.fill(); }
    g.beginPath(); g.arc(cx + dot(tip, A), cy - dot(tip, B), 2.6, 0, 2 * Math.PI); g.fillStyle = col('--fg'); g.fill();
    g.textAlign = 'center'; g.fillStyle = col('--muted'); g.font = `10.5px ${col('--sans')}`;
    g.fillText(`ℓ=${l}, m=${m}`.replace('-', '−'), cx, cy + R + 22);
    g.fillStyle = col('--fg'); g.font = `600 11px ${col('--mono')}`;
    g.fillText(fmt(val, 3), cx, cy + R + 35);
    cells.push({ cx, cy, l, m, val });
  }
  track(cv, e => {
    const b = cv.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width, y = (e.clientY - b.top) * H0 / b.height;
    const c = cells.find(c => Math.abs(x - c.cx) < cw / 2 && Math.abs(y - c.cy - 10) < rowH / 2);
    return c ? { text: `Y(ℓ=${c.l}, m=${c.m}) in the edge direction: ${fmt(c.val, 4)}` } : null;
  });
  return { el: box };
}

export function distanceAxis(host, { items, rc }) {
  const rmax = Math.max(Math.max(...items.map(i => i.r)) + .5, rc + .3), m = { l: 10, r: 10 };
  const sx = r => m.l + r / rmax * (W - m.l - m.r), sorted = [...items].sort((a, b) => a.r - b.r), ends = [];
  const lv = sorted.map(it => {
    const x = sx(it.r), start = x - it.label.length * 6.4 - 12;
    let k = 0; while (ends[k] > start) k++;
    for (let q = 0; q <= k; q++) ends[q] = Math.max(ends[q] ?? -1e9, x + 5);
    return k;
  });
  const top = 34 + 15 * (Math.max(...lv) + 1), y = top + 40, { box, s } = canvas(host, y + 34);
  S('rect', { x: sx(0), y: 6, width: sx(Math.min(rc, rmax)) - sx(0), height: y - 6, fill: 'var(--accent)', opacity: .07 }, s);
  txt(s, sx(0) + 4, 16, 'inside cutoff', 'start', { style: 'font-size:10.5px;fill:var(--accent)' });
  S('line', { x1: sx(rc), x2: sx(rc), y1: 6, y2: y, stroke: 'var(--accent)', 'stroke-dasharray': '4 3' }, s);
  txt(s, sx(rc) + 4, 16, '', 'start', { style: 'fill:var(--accent);font-size:11px' }).innerHTML = `<tspan style="font:italic 12.5px var(--math)">r</tspan><tspan dy="3" style="font-size:8.5px">c</tspan><tspan dy="-3"> = ${fmt(rc, 3)} Å</tspan>`;
  S('line', { class: 'ax', x1: sx(0), x2: sx(rmax), y1: y, y2: y, opacity: 1 }, s);
  ticks(0, rmax, 6).forEach(v => { S('line', { class: 'ax', x1: sx(v), x2: sx(v), y1: y, y2: y + 4 }, s); txt(s, sx(v), y + 16, v); });
  txt(s, sx(rmax), y + 32, 'distance r (Å)', 'end', { style: 'font-size:10.5px' });
  sorted.forEach((it, i) => {
    const hy = y - 22 - 15 * lv[i], c = it.in ? 'var(--accent)' : 'var(--faint)', g = S('g', { opacity: it.in ? 1 : .7 }, s);
    S('line', { x1: sx(it.r), x2: sx(it.r), y1: y, y2: hy, stroke: c, 'stroke-width': 1.4 }, g);
    S('circle', { cx: sx(it.r), cy: hy, r: 3.6, fill: c }, g);
    txt(g, sx(it.r) - 7, hy + 4, it.label, 'end', { style: `font-size:11px;fill:${it.in ? 'var(--fg)' : 'var(--faint)'}`, 'paint-order': 'stroke', stroke: 'var(--bg)', 'stroke-width': 3 });
    hover(g, `${it.label}\nr = ${fmt(it.r, 4)} Å`);
  });
  return { el: box };
}

export const silu = x => x / (1 + Math.exp(-x));

export function curve(host, { x, ys, marker, xLabel, yLabel, height = 150, points = [] }) {
  const all = ys.flatMap(s => s.y).concat(points.map(p => p.y));
  let [y0, y1] = range(all); if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * .06, x0 = x[0], x1 = x[x.length - 1];
  const f = frame(host, { x0, x1, y0: y0 - pad, y1: y1 + pad, height, xLabel, yLabel }), { s, sx, sy, m } = f;
  ys.forEach(se => S('path', { d: 'M' + x.map((v, i) => `${sx(v).toFixed(1)} ${sy(se.y[i]).toFixed(1)}`).join('L'), fill: 'none', stroke: se.color, 'stroke-width': se.width ?? 1.8, 'stroke-linejoin': 'round' }, s));
  points.forEach(p => {
    const c = S('circle', { cx: sx(p.x), cy: sy(p.y), r: p.r ?? 2.5, fill: p.color ?? 'var(--accent)', opacity: p.r > 3 ? 1 : .6, stroke: p.r > 3 ? 'var(--bg)' : 'none', 'stroke-width': 1.2 }, s);
    hover(c, `${fmt(p.x, 3)}, ${fmt(p.y, 3)}`);
  });
  if (marker != null) S('line', { class: 'mk', x1: sx(marker), x2: sx(marker), y1: m.t, y2: height - m.b }, s);
  const cur = S('g', { opacity: .6 }, s), hit = S('rect', { class: 'hit', x: m.l, y: m.t, width: W - m.l - m.r, height: height - m.t - m.b }, s);
  hit.dataset.tip = '';
  hit.addEventListener('pointermove', e => {
    const b = s.getBoundingClientRect(), v = x0 + ((e.clientX - b.left) / b.width * W - m.l) / (W - m.l - m.r) * (x1 - x0);
    let i = x.findIndex(q => q >= v); i = Math.max(1, i < 0 ? x.length - 1 : i);
    const t = (v - x[i - 1]) / (x[i] - x[i - 1]), vals = ys.map(se => se.y[i - 1] + t * (se.y[i] - se.y[i - 1]));
    cur.replaceChildren();
    S('line', { class: 'mk', x1: sx(v), x2: sx(v), y1: m.t, y2: height - m.b }, cur);
    vals.forEach((y, k) => S('circle', { cx: sx(v), cy: sy(y), r: 3, fill: ys[k].color }, cur));
    tooltip.show([`${xLabel ?? 'x'} ${fmt(v)}`, ...ys.map((se, k) => `${se.label ?? 'y'} ${fmt(vals[k])}`)].join('\n'), e.clientX, e.clientY);
  });
  hit.addEventListener('pointerleave', () => { cur.replaceChildren(); tooltip.hide(); });
  return { el: f.box };
}

export function histogram(host, values, { bins = 30, xLabel, overlay, color = 'var(--a-inv)' } = {}) {
  let [lo, hi] = range(values); if (lo === hi) { lo -= .5; hi += .5; }
  const bw = (hi - lo) / bins, cnt = new Array(bins).fill(0);
  for (const v of values) cnt[Math.min(bins - 1, Math.floor((v - lo) / bw))]++;
  const top = Math.max(...cnt) * 1.1, f = frame(host, { x0: lo, x1: hi, y0: 0, y1: top, height: 140, xLabel }), { s, sx, sy } = f;
  cnt.forEach((c, i) => {
    const r = S('rect', { x: sx(lo + i * bw) + .5, y: sy(c), width: Math.max(1, sx(lo + bw) - sx(lo) - 1), height: sy(0) - sy(c), fill: color, opacity: .8 }, s);
    hover(r, `${fmt(lo + i * bw, 3)} to ${fmt(lo + (i + 1) * bw, 3)}\n${c} values`);
  });
  if (overlay) {
    const xs = Array.from({ length: 101 }, (_, i) => lo + (hi - lo) * i / 100);
    S('path', { d: 'M' + xs.map(v => `${sx(v).toFixed(1)} ${sy(overlay(v) * values.length * bw).toFixed(1)}`).join('L'), fill: 'none', stroke: 'var(--accent)', 'stroke-width': 1.5 }, s);
  }
  return { el: f.box };
}

export function bodyOrder(host) {
  const { box, s } = canvas(host, 112), nb = [-70, -10, 50, 130, 200], cw = W / 3, R = 30;
  const caps = [['ν = 1 · 2-body', 'distance'], ['ν = 2 · 3-body', 'angle'], ['ν = 3 · 4-body', 'dihedral / shape']];
  const conn = [[1], [1, 3], [0, 2, 4]];
  caps.forEach(([a, b], k) => {
    const cx = cw * (k + .5), cy = 42, pos = nb.map(d => [cx + R * Math.cos(d * Math.PI / 180), cy + R * Math.sin(d * Math.PI / 180)]), g = S('g', {}, s);
    if (k === 2) S('path', { d: `M${conn[k].map(i => pos[i].join(' ')).join('L')}Z`, fill: 'var(--accent)', opacity: .12 }, g);
    conn[k].forEach(i => S('line', { x1: cx, y1: cy, x2: pos[i][0], y2: pos[i][1], stroke: 'var(--accent)', 'stroke-width': 1.6 }, g));
    if (k === 1) {
      const [a1, a2] = conn[k].map(i => nb[i] * Math.PI / 180), r = 13;
      S('path', { d: `M${cx + r * Math.cos(a1)} ${cy + r * Math.sin(a1)}A${r} ${r} 0 0 1 ${cx + r * Math.cos(a2)} ${cy + r * Math.sin(a2)}`, fill: 'none', stroke: 'var(--accent)' }, g);
    }
    pos.forEach(([x, y], i) => S('circle', { cx: x, cy: y, r: 5, fill: conn[k].includes(i) ? 'var(--accent)' : 'var(--track)' }, g));
    S('circle', { cx, cy, r: 7, fill: 'var(--fg)' }, g);
    txt(g, cx, 92, a, 'middle', { style: 'fill:var(--fg);font-size:11.5px' });
    txt(g, cx, 106, b, 'middle', { style: 'font-size:11px' });
  });
  return { el: box };
}

export function couplingTable(host, rows, opts = {}) {
  const box = H('div', 'p-tbl', host), t = H('table', null, box);
  const head = H('tr', null, H('thead', null, t));
  ['first', 'second', '→', 'factor'].forEach(h => H('th', null, head, h));
  const body = H('tbody', null, t);
  rows.forEach(r => {
    const tr = H('tr', null, body);
    [r.a, r.b, r.out].forEach((v, i) => H('td', i === 2 ? 'out' : null, tr, v));
    H('td', 'num', tr, fmt(r.c, 4));
  });
  return { el: box };
}

export function layers(host, sizes, opts = {}) {
  const dot = 13, h = 12 * dot + 70, cx = i => 28 + i * (W - 56) / Math.max(1, sizes.length - 1), { box, s } = canvas(host, h);
  const cols = sizes.map((n, i) => {
    const shown = n <= 12 ? n : 12, ys = [];
    for (let k = 0; k < shown; k++) ys.push(10 + (k < 6 || n <= 12 ? k : k + 1) * dot);
    return { n, ys, x: cx(i) };
  });
  cols.slice(1).forEach((b, i) => cols[i].ys.forEach(ya => b.ys.forEach(yb => S('line', { x1: cols[i].x, y1: ya, x2: b.x, y2: yb, stroke: 'color-mix(in srgb, var(--fg) 12%, transparent)', 'stroke-width': .7 }, s))));
  cols.forEach((c, i) => {
    c.ys.forEach(y => S('circle', { cx: c.x, cy: y, r: 4.2, fill: opts.color ?? 'var(--a-inv)' }, s));
    if (c.n > 12) txt(s, c.x, 10 + 6.4 * dot + 4, '⋮', 'middle', { style: 'font-size:14px;fill:var(--fg)' });
    txt(s, c.x, 13 * dot + 22, c.n, 'middle', { style: 'font:600 11px var(--mono);fill:var(--fg)' });
    if (opts.labels?.[i]) txt(s, c.x, 13 * dot + 38, opts.labels[i], 'middle', { style: 'font-size:11px' });
  });
  return { el: box };
}

export function matrixInfo(host, { rows, cols, values, name }) {
  const n = values.length;
  let ss = 0; for (const v of values) ss += v * v;
  const rms = Math.sqrt(ss / n), p = histogram(host, values, { bins: 24, xLabel: name });
  H('p', 'w-cap', p.el, `${rows} × ${cols} = ${n.toLocaleString('en')} weights, RMS ${fmt(rms, 3)}`);
  return { el: p.el };
}

export function sizeBars(host, { items, refs = [], unit = '' }) {
  const rh = 17, top = refs.length ? 16 : 4, height = top + items.length * rh + 18, l = 62, r = 14;
  const { box, s } = canvas(host, height);
  const mx = Math.max(...items.map(it => it.v), ...refs.map(q => q.v)) * 1.08, sx = v => l + v / mx * (W - l - r);
  ticks(0, mx, 4).forEach(v => {
    S('line', { class: 'grid', x1: sx(v), x2: sx(v), y1: top, y2: height - 18 }, s);
    txt(s, sx(v), height - 5, fmt(v, 3), 'middle', { style: 'font-size:10px;fill:var(--faint)' });
  });
  items.forEach((it, k) => {
    const y = top + k * rh;
    const b = S('rect', { x: l, y: y + 3, width: Math.max(1.5, sx(it.v) - l), height: rh - 6, rx: 2.5, fill: it.color ?? 'var(--a-ten)' }, s);
    txt(s, l - 7, y + rh / 2 + 4, it.label, 'end', { style: `font-size:11.5px${it.bold ? ';font-weight:600' : ''}` });
    hover(b, it.tip ?? `${it.label}: ${fmt(it.v, 4)}${unit}`);
  });
  refs.forEach(q => {
    S('line', { x1: sx(q.v), x2: sx(q.v), y1: top - 4, y2: height - 18, stroke: 'var(--fg)', 'stroke-dasharray': '3 3', 'stroke-width': 1, opacity: .55 }, s);
    txt(s, sx(q.v), top - 6, q.label, sx(q.v) > W - 60 ? 'end' : 'middle', { style: 'font-size:10.5px' });
  });
  return { el: box };
}

export function gateCurve(host, { kappa, points }) {
  const height = 150, m = { l: 34, r: 10, t: 10, b: 32 }, lo = -2, hi = 3;
  const { box, s } = canvas(host, height);
  const sx = v => m.l + (Math.log10(Math.max(v, 1e-2)) - lo) / (hi - lo) * (W - m.l - m.r), sy = v => height - m.b - v * (height - m.t - m.b);
  const g = x => 1 / Math.sqrt(1 + (x * x) / (kappa * kappa));
  S('rect', { x: sx(kappa), y: m.t, width: W - m.r - sx(kappa), height: height - m.t - m.b, fill: 'color-mix(in srgb, var(--a-ten) 10%, transparent)' }, s);
  [0, .5, 1].forEach(v => { S('line', { class: 'grid', x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, s); txt(s, m.l - 6, sy(v) + 4, v, 'end'); });
  for (let e = lo; e <= hi; e++) txt(s, sx(10 ** e), height - m.b + 15, fmt(10 ** e), 'middle');
  txt(s, (m.l + W - m.r) / 2, height - 3, 'ρ, size of the sum / typical size', 'middle');
  txt(s, sx(kappa) + 6, m.t + 13, 'brake on', 'start', { style: 'font-size:10.5px' });
  txt(s, sx(kappa) - 6, sy(.5) + 4, 'brake off', 'end', { style: 'font-size:10.5px;fill:var(--faint)' });
  txt(s, sx(kappa) + 6, sy(0) - 5, `κ = ${kappa}`, 'start', { style: 'font-size:10px;fill:var(--faint)' });
  const xs = Array.from({ length: 160 }, (_, k) => 10 ** (lo + k * (hi - lo) / 159));
  S('path', { d: 'M' + xs.map(x => `${sx(x).toFixed(1)} ${sy(g(x)).toFixed(1)}`).join('L'), fill: 'none', stroke: 'var(--a-ten)', 'stroke-width': 2 }, s);
  [...points].sort((a, b) => !!a.me - !!b.me).forEach(p => {
    const c = S('circle', { cx: sx(p.x), cy: sy(g(p.x)), r: p.me ? 4.5 : 3, fill: p.me ? 'var(--accent)' : 'var(--faint)', stroke: p.me ? 'var(--bg)' : 'none', 'stroke-width': 1.2, opacity: p.me ? 1 : .7 }, s);
    hover(c, `${p.label}: ρ = ${fmt(p.x, 3)}, brake ${fmt(g(p.x), 5)}`);
  });
  return { el: box };
}
