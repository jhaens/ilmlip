import { createViewer } from '../playground/viewer.js';
import { fmt, grid as grid0, stair as stair0, line, bars, matrix } from './widgets.js';
import { periodicTable, scatter, harmonics3d, distanceAxis, curve, silu, histogram, bodyOrder, layers, matrixInfo, sizeBars, gateCurve } from './plots.js';

document.documentElement.classList.add('js');
document.body.classList.add('pg-app');
const d = await (await fetch(new URL('arch.json', import.meta.url))).json();
const CODE = 'https://github.com/jhaens/ilmlip/blob/main/ilmlip/model.py#L';
const N = d.atoms.symbols.length, NL = d.hparams.taper, W = d.weights;
const sym = (k) => d.atoms.symbols[k];
const name = (k) => sym(k) + (k + 1);
const S = { i: d.atoms.start, j: 3, node: null, mode: 'system' };
const $ = (id) => document.getElementById(id);
const h = (tag, cls, parent, html) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html != null) e.innerHTML = html;
  parent?.appendChild(e);
  return e;
};
const f4 = (v) => fmt(v, 4);
const lm = (l, m) => l * l + l + m;
const T = (a) => a[0].map((_, q) => a.map((r) => r[q]));
const rows = (a, w) => Array.from({ length: Math.ceil(a.length / w) }, (_, r) => a.slice(r * w, r * w + w));
const LMN = ['0,0', '1,−1', '1,0', '1,1', '2,−2', '2,−1', '2,0', '2,1', '2,2'];

const nbrs = (i) => d.edges.filter((e) => e.i === i).sort((a, b) => a.r - b.r);
const edge = () => d.edges.find((e) => e.i === S.i && e.j === S.j);
const atom = (k = S.i) => d.per_atom[k];
const pairKey = (e) => sym(e.i) + sym(e.j);
const cut = (a) => [a.slice(0, NL[0]), a.slice(NL[0], NL[0] + NL[1]), a.slice(NL[0] + NL[1])];
const film = (e) => ({ gamma: cut(d.film[pairKey(e)].gamma), beta: cut(d.film[pairKey(e)].beta) });
const hops = (i) => {
  const one = new Set(nbrs(i).map((e) => e.j)), two = new Set();
  for (const j of one) for (const e of nbrs(j)) if (e.j !== i && !one.has(e.j)) two.add(e.j);
  const far = [...Array(N).keys()].filter((k) => k !== i && !one.has(k) && !two.has(k));
  return { one, two, far };
};
const A1 = (k, l, n, m) => {
  const g = d.groups.findIndex(([gl, lo, hi]) => n >= lo && n < hi && gl >= l);
  return atom(k).A1[g][n - d.groups[g][1]][lm(l, m)];
};
const WRAP = 16;
const wrap = (a) => Object.assign(rows(a, WRAP), { wrapped: true });
const cellOf = (l, n, mi = 0) => (l === 0 ? [Math.floor(n / WRAP), n % WRAP] : [mi, n]);
const perL = (fn) => [0, 1, 2].map((l) => ({
  values: l === 0 ? wrap(Array.from({ length: NL[0] }, (_, n) => fn(0, n, 0))) : Array.from({ length: 2 * l + 1 }, (_, mi) => Array.from({ length: NL[l] }, (_, n) => fn(l, n, mi - l))),
  label: l === 0 ? (r, c) => `ℓ = 0, n = ${r * WRAP + c}` : (r, c) => `ℓ = ${l}, m = ${r - l}, n = ${c}`,
}));
const radial = (arr) => arr.map((v, l) => ({ values: l === 0 ? wrap(v) : [v], label: (r, c) => `ℓ = ${l}, n = ${l ? c : r * WRAP + c}` }));

function chebyshev(r, rc, K = 8, p = 5) {
  const t = Math.min(r / rc, 1);
  let env = 0;
  for (let j = p - 1; j >= 0; j--) env = env * t + ((j + 1) * (j + 2)) / 2;
  env *= (1 - t) ** 3;
  const s = 2 * t - 1, P = [1, s];
  while (P.length <= K) P.push(2 * s * P.at(-1) - P.at(-2));
  return P.slice(1, K + 1).map((v) => v * env);
}
const dot = (a, b) => a.reduce((s, x, k) => s + x * b[k], 0);
function radialAt(r, key) {
  const g = chebyshev(r, 4), F = { gamma: cut(d.film[key].gamma), beta: cut(d.film[key].beta) }, eta = d.species[key[1]].eta;
  const R = W.cR.map((c) => c.map((row) => dot(row, g))), B = W.cB.map((c) => c.map((row) => dot(row, g)));
  const Rt = R.map((a, l) => a.map((x, n) => (1 + F.gamma[l][n]) * x + F.beta[l][n] * B[l][n]));
  return { R, B, Rt, Rte: Rt.map((a) => a.map((x, n) => x * eta[n])) };
}
const RS = Array.from({ length: 90 }, (_, k) => 0.5 + (k * 3.6) / 89);

function decode(q) {
  const bin = atob(q.b64), u8 = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) u8[k] = bin.charCodeAt(k);
  const codes = q.bits === 16 ? new Int16Array(u8.buffer) : new Int8Array(u8.buffer);
  return Float32Array.from(codes, (c) => c * q.scale);
}
function toQ8(nr, nc, data) {
  let m = 0;
  for (const x of data) m = Math.max(m, Math.abs(x));
  m ||= 1;
  let s = '';
  for (const x of data) s += String.fromCharCode(Math.round((127 * x) / m) & 255);
  return { shape: [nr, nc], scale: m / 127, b64: btoa(s) };
}
const DENSE = [d.W1, d.W2, d.W3].map((q) => [decode(q), q.shape]);
function mat(host, v, opts = {}) {
  const [flat, nr, nc] = Array.isArray(v[0]) ? [v.flat(), v.length, v[0].length] : [v, opts.nr, opts.nc];
  const m = matrix(host, toQ8(nr, nc, flat), {
    height: opts.height ?? 2.5 * nr ** 0.6,
    stretch: opts.height ? 1 : (nr / nc) ** 0.4,
    onHover: (r, c) => info.calc(opts.text ? opts.text(r, c, flat[r * nc + c]) : `[${r}, ${c}] = <b>${f4(flat[r * nc + c])}</b>`),
    onLeave: () => info.idle(),
  });
  return m;
}

const v = (s, c) => `<span class="c-${c}">${s}</span>`;
const CELL = 7;
const cs = (n) => Math.max(4, Math.min(9, Math.round(7 * (n / 32) ** -0.2)));
const count = (v) => (Array.isArray(v[0]) ? v.reduce((a, r) => a + r.length, 0) : v.length);
const idx = (r, c) => `index ${r * WRAP + c}`;
const grid = (host, values, opts = {}) => grid0(host, values, { ...(values.wrapped ? { label: idx } : {}), ...opts, ...(opts.cell === CELL ? { cell: cs(count(values)) } : {}) });
const stair = (host, blocks, opts = {}) => stair0(host, blocks, opts.cell === CELL ? { ...opts, cell: cs(blocks.reduce((a, b) => a + count(b.values), 0)) } : opts);
const SHOW = new Set(['H', 'Li', 'Na', 'K', 'Cs', 'Be', 'Mg', 'Ca', 'B', 'Al', 'C', 'Si', 'N', 'P', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'He', 'Ne', 'Ar', 'Fe', 'Cu', 'Zn', 'Ag', 'Au', 'Pt', 'Ti', 'La', 'U']);
function pca(el, key, what, marks) {
  const M = d.elements.maps[key], hl = Object.fromEntries(marks.map((s, q) => [s, q ? 'var(--a-chem)' : 'var(--a-ten)']));
  lbl(el, `${what}, all ${d.elements.symbols.length} elements squeezed into 2D. Hover a dot.`);
  scatter(el, d.elements.symbols.map((s, k) => ({ x: M.xy[k][0], y: M.xy[k][1], name: s, label: SHOW.has(s) || hl[s] ? s : null, hl: hl[s] })), { xLabel: 'PC 1', yLabel: 'PC 2', height: 220 });
}
const info = {
  calc(html) { const c = $('calc'); if (!c) return; c.classList.remove('idle'); c.innerHTML = html.replace(/ \+ −/g, ' − '); },
  idle() { const c = $('calc'); if (!c) return; c.classList.add('idle'); c.textContent = 'Hover a cell to follow its number.'; },
};
const hover = (fn) => ({ onHover: (r, c, x) => info.calc(fn(r, c, x)), onLeave: () => info.idle() });
const lbl = (el, t) => h('div', 'lbl', el, t);

const ACC = [0.482, 0.431, 0.941], TEN = [0.78, 0.4, 0.16];
const css = (c) => `rgb(${c.map((x) => Math.round(255 * x)).join(',')})`;
function overlay(mode, w) {
  const i = S.i, nb = nbrs(i), { one, two, far } = hops(i);
  const ov = { edges: [], dim: Array(N).fill(0), halo: [i], spheres: [], arrows: [], colors: null };
  if (mode === 'edge' || mode === 'sum' || mode === 'cutoff') {
    ov.spheres.push({ center: i, radius: nb[0]?.rc ?? 4, color: ACC, alpha: 0.035 });
    for (let k = 0; k < N; k++) if (k !== i && !one.has(k)) ov.dim[k] = 0.75;
    for (const e of nb) {
      const on = mode === 'edge' && e.j === S.j;
      const r = w ? 0.012 + 0.09 * (w.get(e.j) ?? 0) : on ? 0.075 : mode === 'edge' ? 0.022 : 0.035;
      ov.edges.push({ a: i, b: e.j, color: on || mode !== 'edge' ? ACC : [0.62, 0.64, 0.7], radius: r });
    }
    if (mode === 'edge') ov.halo = [i, S.j];
  } else if (mode === 'hop2') {
    ov.spheres.push({ center: i, radius: 4, color: ACC, alpha: 0.03 });
    for (const e of nb) ov.edges.push({ a: i, b: e.j, color: ACC, radius: w ? 0.012 + 0.09 * (w.get(e.j) ?? 0) : 0.035 });
    for (const j of one) for (const e of nbrs(j)) if (two.has(e.j)) ov.edges.push({ a: j, b: e.j, color: TEN, radius: w ? 0.006 + 0.05 * (w.get(j) ?? 0) : 0.03 });
    for (const k of far) ov.dim[k] = 0.8;
  } else if (mode === 'reach') {
    const row = d.reach.E[i], top = Math.max(...row.filter((_, k) => k !== i));
    ov.colors = row.map((x, k) => {
      if (k === i || x === 0) return null;
      const t = Math.max(0.1, 1 + Math.log10(x / top) / 3.5);
      return [0.92, 0.92, 0.95].map((c, q) => c * (1 - t) + ACC[q] * t);
    });
    row.forEach((x, k) => { if (x === 0 && k !== i) ov.dim[k] = 0.8; });
  } else if (mode === 'forces') {
    ov.halo = [];
    d.per_atom.forEach((p, k) => ov.arrows.push({ a: k, vec: p.F.map((c) => c * 1.5), color: ACC }));
  } else ov.halo = mode === 'system' ? [] : [i];
  return ov;
}
const NOTES = {
  edge: () => `<i style="background:var(--accent)"></i>edge ${f4(edge().r)} Å`,
  cutoff: () => `<i style="background:var(--accent)"></i>edges within 4 Å`,
  sum: () => `edge width = share of the hovered number`,
  hop2: () => { const { far } = hops(S.i); return `<i style="background:var(--accent)"></i>neighbours <i style="background:${css(TEN)}"></i>their neighbours${far.length ? ` · out of reach: ${far.map(name).join(', ')}` : ''}`; },
  reach: () => `colour = |∂E<sub>${S.i + 1}</sub>/∂r<sub>k</sub>|, grey = exactly 0`,
  forces: () => `arrows = forces`,
};
let viewer;
function show(mode = S.mode, w) {
  S.mode = mode;
  viewer?.setOverlay?.(overlay(mode, w));
  $('vnote').innerHTML = NOTES[mode]?.() ?? '';
  $('pick').innerHTML = `<b>${name(S.i)}</b><span>→</span><b>${name(S.j)}</b>`;
  labels();
}
function viewAxes() {
  const c = d.atoms.positions[S.i], p0 = viewer?.project?.(c);
  if (!p0 || !p0.every(Number.isFinite)) return null;
  const ax = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e) => { const p = viewer.project(c.map((x, k) => x + e[k])); return [p[0] - p0[0], p0[1] - p[1]]; });
  const nrm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
  const a = nrm(ax.map((q) => q[0])), b0 = ax.map((q) => q[1]), ab = a.reduce((t, x, k) => t + x * b0[k], 0), b = nrm(b0.map((x, k) => x - ab * a[k]));
  return [a, b, [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]];
}
let yPending = false;
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], ...[[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]].map((v) => v.map((x) => x / Math.sqrt(3)))];
function fitBall() {
  const P = d.atoms.positions, c = P[S.i], r = nbrs(S.i)[0]?.rc ?? 4;
  viewer?.fitTo?.([...P, ...DIRS.map((u) => c.map((x, k) => x + (r - 0.8) * u[k]))]);
}
function labels() {
  if (S.redrawY && ['Yf', 'Y'].includes(S.node) && !yPending) { yPending = true; requestAnimationFrame(() => { yPending = false; S.redrawY?.(); }); }
  const host = $('vlabels');
  if (!viewer?.project) return;
  if (host.children.length !== N) for (let k = 0; k < N; k++) h('span', null, host, `${sym(k)}<sub>${k + 1}</sub>`);
  const { far } = hops(S.i);
  [...host.children].forEach((s, k) => {
    const p = viewer.project(k), ok = p && Number.isFinite(p[0]) && Number.isFinite(p[1]);
    s.style.visibility = ok ? 'visible' : 'hidden';
    if (!ok) return;
    s.style.left = p[0] + 'px'; s.style.top = p[1] + 'px';
    s.className = k === S.i ? 'ctr' : far.includes(k) && S.mode === 'hop2' ? 'dim' : '';
  });
}

function stack(el, parts, cat, on, off) {
  const mx = Math.max(...parts.flatMap(([, a]) => a.map(Math.abs))), box = h('div', 'stack', el), cell = cs(parts.reduce((t, [, a]) => t + a.length, 0));
  for (const [t, a] of parts) {
    const row = h('div', 'srow', box);
    const pi = parts.findIndex((q) => q[0] === t);
    grid(row, wrap(a), { cat, compact: true, cell, max: mx, onHover: (r, c, x) => info.calc(on?.(pi, r * WRAP + c, x) ?? `${t}, ${r * WRAP + c}: <b>${f4(x)}</b>`), onLeave: () => { off?.(); info.idle(); } });
    h('span', 'plab', row, `${t}<br>${a.length}`);
  }
}

function step(el, n, title, right) {
  const b = h('div', 'step', el);
  h('div', 'sh', b, `<span class="num">${n}</span>${title}${right ? `<em>${right}</em>` : ''}`);
  return b;
}
function labelled(el, labels, values, opts) {
  const box = h('div', 'rowlab', el), rl = h('div', opts.small ? 'rl sm' : 'rl', box);
  const cell = opts.cell ?? 12;
  rl.style.cssText = `grid-template-rows:repeat(${labels.length},${cell + 1}px);padding:2px 0${opts.lw ? `;width:${opts.lw}px` : ''}`;
  for (const t of labels) h('span', null, rl, t);
  return grid(box, values, { compact: true, ...opts, cell });
}
const IROW = ['<i>I</i><sub>0</sub>', '<i>I</i><sub>1,−1</sub>', '<i>I</i><sub>1,0</sub>', '<i>I</i><sub>1,1</sub>'];
const PROW = ['φ<sub>0</sub>', 'φ<sub>1,−1</sub>', 'φ<sub>1,0</sub>', 'φ<sub>1,1</sub>'];
const SROW = ['φ<sub>0</sub><i>I</i><sub>0</sub>', 'φ<sub>0</sub><i>I</i><sub>1,−1</sub>', 'φ<sub>0</sub><i>I</i><sub>1,0</sub>', 'φ<sub>0</sub><i>I</i><sub>1,1</sub>', 'φ<sub>1,−1</sub><i>I</i><sub>0</sub>', 'φ<sub>1,0</sub><i>I</i><sub>0</sub>', 'φ<sub>1,1</sub><i>I</i><sub>0</sub>', 'φ<sub>1</sub>·<i>I</i><sub>1</sub>/3'];
const SUBS = { 0: '₀', 1: '₁', 2: '₂', 3: '₃', 4: '₄', 5: '₅', 6: '₆', 7: '₇', 8: '₈', 9: '₉', '−': '₋', '-': '₋', '+': '₊', i: 'ᵢ', j: 'ⱼ', k: 'ₖ', l: 'ₗ', m: 'ₘ', n: 'ₙ' };
const subs = (t) => t.replace(/<sub>(.*?)<\/sub>/g, (_, x) => [...x.replace(/<[^>]+>/g, '')].map((c) => SUBS[c] ?? c).join('')).replace(/<[^>]+>/g, '');
function miniGraph(el) {
  const i = S.i, j = S.j, ks = nbrs(j).filter((e) => e.j !== i).map((e) => e.j), H0 = Math.max(70, ks.length * 22 + 34), yc = (H0 - 18) / 2;
  const P = { [i]: [300, yc], [j]: [170, yc] };
  ks.forEach((k, q) => { P[k] = [40, yc + (q - (ks.length - 1) / 2) * 22]; });
  let svg = `<svg class="mini" viewBox="0 0 340 ${H0}">`;
  for (const k of ks) svg += `<line class="e2" x1="${P[k][0] + 12}" y1="${P[k][1]}" x2="${P[j][0] - 14}" y2="${P[j][1]}"/>`;
  svg += `<line class="e1" x1="${P[j][0] + 14}" y1="${P[j][1]}" x2="${P[i][0] - 16}" y2="${P[i][1]}"/>`;
  for (const [k, [x, y]] of Object.entries(P)) svg += `<circle cx="${x}" cy="${y}" r="${+k === i ? 14 : 11}" fill="${+k === i ? 'var(--sel)' : +k === j ? 'color-mix(in srgb, var(--a-ten) 22%, var(--s1))' : 'var(--well)'}"/><text x="${x}" y="${y + 4}" text-anchor="middle">${name(+k)}</text>`;
  svg += `<text x="2" y="${H0 - 2}" text-anchor="start" style="font-weight:400;fill:var(--muted)">neighbours of ${name(j)}</text><text x="235" y="${yc - 8}" text-anchor="middle" style="font-weight:400;fill:var(--muted)">message</text></svg>`;
  h('div', null, el, svg);
}
const phiMsg = (e) => [0, 1, 2, 3].map((r) => Array.from({ length: 14 }, (_, n) => (r ? e.phi[1][n] * e.Y[r] : e.phi[0][n] * e.Y[0])));
const L4 = ['ℓ=0', '', 'ℓ=1', ''], L8 = ['ℓ=0', '', 'ℓ=1', '', '', 'ℓ=1', '', 'ℓ=0'];
function messageSteps(el) {
  const e = edge(), i = S.i, j = S.j, pj = atom(j), Ij = T(pj.I), back = T(e.back), Ii = T(e.I);
  const phiM = phiMsg(e);
  const box = h('div', 'steps', el);
  miniGraph(box);
  let b = step(box, 1, `${name(j)} packs a message`, '4 × 14');
  h('p', null, b, `The weights <i>w</i> mix everything ${name(j)} found into 14 channels, each one number (ℓ = 0) and one arrow (ℓ = 1).`);
  const gI = labelled(b, IROW, Ij, { cat: 'ten', ...hover((r, q, x) => `<i>I</i><sub>${name(j)}</sub>, ${IROW[r]}, channel ${q} = <b>${f4(x)}</b>`) });
  b = step(box, 2, 'Drop the echo', '4 × 14');
  h('p', null, b, `Part of it came from ${name(i)} in the first place. That part is removed, so ${name(i)} only learns something new.`);
  const gB = labelled(b, IROW, back, { cat: 'ten', ...hover((r, q, x) => `echo, ${IROW[r]}, channel ${q} = <b>${f4(x)}</b>`) });
  b = step(box, 3, `Message ${name(j)} → ${name(i)}`, '4 × 14');
  labelled(b, IROW, Ii, { cat: 'ten', onHover: (r, q, x) => { gI.highlight([[r, q]]); gB.highlight([[r, q]]); info.calc(`${f4(Ij[r][q])} − ${f4(back[r][q])} = <b>${f4(x)}</b>`); }, onLeave: () => { gI.clear(); gB.clear(); info.idle(); } });
  b = step(box, 4, 'Add the edge', '4 × 14');
  h('p', null, b, `The edge itself says where the message comes from: how far, and from which direction.`);
  const gP = labelled(b, PROW, phiM, { cat: 'ten', ...hover((r, q, x) => `${PROW[r]}, channel ${q} = <b>${f4(x)}</b>`) });
  b = step(box, 5, 'Combine them', '8 × 14');
  h('p', null, b, `Four kinds of product. Arrow · arrow gives the angle between message and edge. Hover a cell.`);
  const gM = (r, q) => { const L = [], R = []; if (r === 0) { L.push([0, q]); R.push([0, q]); } else if (r < 4) { L.push([0, q]); R.push([r, q]); } else if (r < 7) { L.push([r - 3, q]); R.push([0, q]); } else for (const m of [1, 2, 3]) { L.push([m, q]); R.push([m, q]); } return [L, R]; };
  labelled(b, SROW, T(e.psi), { cat: 'ten', cell: 8, onHover: (r, q, x) => {
    const [L, R] = gM(r, q); gP.highlight(L); gI.clear(); gB.clear();
    let t;
    if (r < 7) t = `${f4(phiM[L[0][0]][q])} × ${f4(Ii[R[0][0]][q])}`;
    else t = `(${[1, 2, 3].map((m) => `${f4(phiM[m][q])}×${f4(Ii[m][q])}`).join(' + ')}) / 3`;
    info.calc(`ψ ${SROW[r]}, ch. ${q} = ${t} = <b>${f4(x)}</b>`);
  }, onLeave: () => { gP.clear(); info.idle(); } });
}
function pairTable(el) {
  const p = atom(), pt = p.pairs, nb = nbrs(S.i), rh = Object.fromEntries(nb.map((e) => [e.j, e.rhat]));
  const box = h('div', 'steps', el);
  let b = step(box, 1, 'Three ways to multiply');
  h('div', 'fx', b, '<span class="w">number</span> ⊗ <span class="w">number → number</span><br><span class="w">number</span> ⊗ <span class="w">arrow → arrow</span><br><span class="w">arrow</span> ⊗ <span class="w">arrow → number</span> <span class="w">(dot product)</span>');
  h('p', null, b, `ℓ = 0 parts are plain numbers, ℓ = 1 parts arrows. The Clebsch–Gordan coefficients are the fixed recipe for each case, so the product turns along with the molecule.`);
  b = step(box, 2, 'One product, every angle', `channel ${pt.channel}`);
  h('div', 'fx', b, `<i>A</i> = Σ<sub><i>j</i></sub> <b>v</b><sub><i>j</i></sub> &nbsp;⇒&nbsp; <i>A</i> ⊗ <i>A</i> = Σ<sub><i>j</i></sub> Σ<sub><i>k</i></sub> <b>v</b><sub><i>j</i></sub>·<b>v</b><sub><i>k</i></sub>`);
  h('p', null, b, `The ℓ = 1 part of <i>A</i> is an arrow: three numbers per channel, like x, y and z. It is a sum of one arrow <b>v</b><sub><i>j</i></sub> per neighbour, pointing from ${name(S.i)} towards <i>j</i> and scaled by distance and element. Square it and you get one term per pair of neighbours, each holding the angle between them at ${name(S.i)}. Hover a cell.`);
  const names = pt.nb.map(name), cell = Math.max(14, Math.min(26, Math.floor(220 / names.length)));
  const t = h('div', 'rowlab', b), rl = h('div', 'rl', t);
  rl.style.cssText = `grid-template-rows:repeat(${names.length},${cell + 1}px);padding:2px 0;font-family:var(--sans);font-size:10.5px`;
  for (const n of names) h('span', null, rl, n);
  grid(t, pt.T, { cat: 'ten', compact: true, cell, label: (r, c) => `${names[r]}, ${names[c]}`, onHover: (r, c, x) => {
    const cos = dot(rh[pt.nb[r]], rh[pt.nb[c]]);
    info.calc(`<b>v</b><sub>${names[r]}</sub>·<b>v</b><sub>${names[c]}</sub>/3, θ = ${fmt((180 / Math.PI) * Math.acos(Math.max(-1, Math.min(1, cos))), 3)}° → <b>${f4(x)}</b>`);
  }, onLeave: () => info.idle() });
  h('div', 'sub', b, `All ${names.length * names.length} cells add up to <b>${f4(pt.value)}</b>, one entry of ℬ<sup>(2)</sup>. Diagonal: each neighbour with itself.`);
  b = step(box, 3, 'Triples too');
  h('div', 'fx', b, `<i>A</i> ⊗ <i>A</i> ⊗ <i>A</i> = Σ<sub><i>j</i></sub> Σ<sub><i>k</i></sub> Σ<sub><i>l</i></sub> …`);
  h('p', null, b, `Multiply the pairs with <i>A</i> once more (ν = 3). Each term now holds three neighbours <i>j</i>, <i>k</i>, <i>l</i> at once: all three angles between them, e.g. whether they lie in a plane. ${name(S.i)} has ${nb.length} neighbours, so one multiplication covers all ${nb.length}³ = ${nb.length ** 3} combinations. Looping would cost more with every neighbour, the product does not.`);
}
const rms = (v) => Math.sqrt(v.reduce((q, x) => q + x * x, 0) / v.length);
function shares(layer) {
  return nbrs(S.i).map((e) => [e.j, layer ? e.psi.flat() : d.groups.flatMap(([gl, lo, hi]) => Array.from({ length: hi - lo }, (_, n) =>
    Array.from({ length: (gl + 1) ** 2 }, (_, q) => e.phi[Math.floor(Math.sqrt(q))][lo + n] * e.Y[q])).flat())]);
}
function gateSteps(el, layer) {
  const p = atom(), rho = Math.sqrt(p.rho2[layer]), kappa = d.hparams.bound, a0 = d.hparams.bond_scale, sig = d.train.bond_rms[layer];
  const brake = 1 / Math.sqrt(1 + (rho * rho) / (kappa * kappa)), f = layer ? p.f1 : p.f0, sz = rho * sig, n = layer ? 112 : 120;
  const box = h('div', 'steps', el);
  let b = step(box, 1, 'Add up and measure', `ρ = ${fmt(rho, 3)}`);
  sizeBars(b, {
    items: [...shares(layer).map(([j, v]) => ({ label: name(j), v: rms(v), color: 'color-mix(in srgb, var(--a-ten) 45%, var(--s1))', tip: `typical size of what ${name(j)} sends: ${f4(rms(v))}` })),
      { label: 'sum', v: sz, color: 'var(--a-ten)', bold: true, tip: `typical size of the ${n} numbers in A: ${f4(sz)}` }],
    refs: [{ v: sig, label: 'typical atom σ' }],
  });
  h('div', 'fx', b, `ρ = ${fmt(sz, 4)} / ${fmt(sig, 4)} = ${fmt(rho, 3)}`);
  b = step(box, 2, 'Brake', fmt(brake, 5));
  gateCurve(b, { kappa, points: d.per_atom.map((q, k) => ({ x: Math.sqrt(q.rho2[layer]), label: name(k), me: k === S.i })) });
  h('p', null, b, `Off for every atom here. It switches on only for very crowded atoms, e.g. under high pressure, and keeps the sum below <i>a</i><sub>0</sub>κ.`);
  b = step(box, 3, 'Rescale', `<i>f</i> = ${fmt(f, 4)}`);
  h('div', 'fx', b, `<i>f</i> = <i>a</i><sub>0</sub>/σ × <span class="w">brake</span> = ${a0}/${fmt(sig, 4)} × ${fmt(brake, 4)} = ${fmt(f, 4)}`);
  sizeBars(b, {
    items: [{ label: 'A', v: sz, color: 'color-mix(in srgb, var(--a-ten) 45%, var(--s1))' }, { label: 'f · A', v: f * sz, color: 'var(--a-ten)', bold: true }],
    refs: [{ v: a0, label: `typical atom a₀` }],
  });
  h('p', null, b, `A typical atom lands at a₀, whatever the layer.`);
}
function gramSteps(el) {
  const p = atom(), f = p.f1, P = p.P, Q = p.Q, box = h('div', 'steps', el);
  let b = step(box, 1, 'Sort by ℓ', `× f = ${fmt(f, 4)}`);
  h('p', null, b, `<i>A</i><sup>(2)</sup> has 14 channels × 8 kinds (see ψ). After rescaling, sort them: 28 plain numbers (ℓ = 0: φ<sub>0</sub><i>I</i><sub>0</sub> and φ<sub>1</sub>·<i>I</i><sub>1</sub>, 14 channels each) and 28 arrows (ℓ = 1: φ<sub>0</sub><i>I</i><sub>1</sub> and φ<sub>1</sub><i>I</i><sub>0</sub>).`);
  b = step(box, 2, 'Mix', '<i>P</i><sub>ℓ</sub>: (2ℓ+1) × 14');
  h('div', 'fx', b, '<i>P</i><sub>ℓ<i>m</i>,<i>q</i></sub> = Σ<sub><i>c</i></sub> <i>A</i><sub>ℓ<i>m</i>,<i>c</i></sub> <i>W</i><sup>G</sup><sub>ℓ,<i>cq</i></sub>');
  h('p', null, b, `In: the 28 numbers or arrows <i>c</i> from step 1. Out: 14 channels <i>q</i>. Each row <i>m</i> is mixed the same way, so column <i>q</i> stays a number (ℓ = 0) or an arrow (ℓ = 1).`);
  const gP = [0, 1].map((l) => labelled(b, l ? ['ℓ = 1, <i>m</i> = −1', 'ℓ = 1, <i>m</i> = 0', 'ℓ = 1, <i>m</i> = 1'] : ['ℓ = 0'], P[l], { cat: 'inv', cell: 9, lw: 78, ...hover((r, q, x) => `<i>P</i><sub>${l}</sub>, row ${r}, channel ${q} = <b>${f4(x)}</b>`) }));
  b = step(box, 3, 'Compare every pair', '2 × 105');
  h('div', 'fx', b, '<span class="w">Gram</span><sub>ℓ,<i>qq′</i></sub> = Σ<sub><i>m</i></sub> <i>P</i><sub>ℓ<i>m</i>,<i>q</i></sub> <i>P</i><sub>ℓ<i>m</i>,<i>q′</i></sub>');
  h('p', null, b, `The dot product of arrows <i>q</i> and <i>q′</i>: their lengths and the angle between them. It does not change when the molecule turns. The table is symmetric, so 105 of 196 cells are enough. Below: ℓ = 1. Hover a cell.`);
  const G = Array.from({ length: 14 }, (_, q) => Array.from({ length: 14 }, (_, q2) => P[1].reduce((a, row) => a + row[q] * row[q2], 0)));
  grid(b, G, { cat: 'inv', compact: true, cell: 11, label: (r, c) => `channels ${r}, ${c}`, onHover: (r, c, x) => {
    gP[1].highlight([0, 1, 2].flatMap((m) => [[m, r], [m, c]]));
    info.calc(`${[0, 1, 2].map((m) => `${f4(P[1][m][r])}×${f4(P[1][m][c])}`).join(' + ')} = <b>${f4(x)}</b>`);
  }, onLeave: () => { gP[1].clear(); info.idle(); } });
  b = step(box, 4, 'Products of three', '2 × 8');
  h('div', 'fx', b, '<i>Q</i><sub>ℓ<i>m</i>,<i>c</i></sub> = Σ<sub><i>c′</i></sub> <i>A</i><sub>ℓ<i>m</i>,<i>c′</i></sub> <i>W</i><sup>B</sup><sub>ℓ,<i>c′c</i></sub>');
  h('p', null, b, `A second mix like <i>P</i>, with its own weights and 8 channels <i>c</i>. <i>Q</i><sub>0,<i>c</i></sub> is the number of channel <i>c</i>, <b>Q</b><sub>1,<i>c</i></sub> its arrow with parts <i>Q</i><sub>1<i>m</i>,<i>c</i></sub>, <i>m</i> = −1, 0, 1. The Gram matrix multiplies two factors, the bispectrum three, in two ways:`);
  h('div', 'fx', b, '<i>b</i><sub>1,<i>c</i></sub> = <i>Q</i><sub>0,<i>c</i></sub> · <i>Q</i><sub>0,<i>c</i></sub> · <i>Q</i><sub>0,<i>c</i></sub><br><span class="w">number · number · number</span>');
  h('div', 'fx', b, '<i>b</i><sub>2,<i>c</i></sub> = <i>Q</i><sub>0,<i>c</i></sub> · (<b>Q</b><sub>1,<i>c</i></sub> · <b>Q</b><sub>1,<i>c</i></sub>) / 3<br><span class="w">number · arrow · arrow</span>');
  const gQ = [0, 1].map((l) => labelled(b, l ? ['ℓ = 1, <i>m</i> = −1', 'ℓ = 1, <i>m</i> = 0', 'ℓ = 1, <i>m</i> = 1'] : ['ℓ = 0'], Q[l], { cat: 'inv', cell: 12, lw: 78, ...hover((r, q, x) => `<i>Q</i><sub>${l}</sub>, row ${r}, channel ${q} = <b>${f4(x)}</b>`) }));
  const bis = [Q[0][0].map((x) => x ** 3), Q[0][0].map((x, c) => (x * (Q[1][0][c] ** 2 + Q[1][1][c] ** 2 + Q[1][2][c] ** 2)) / 3)];
  labelled(b, ['<i>b</i><sub>1</sub>', '<i>b</i><sub>2</sub>'], bis, { cat: 'inv', cell: 12, lw: 78, onHover: (r, c, x) => {
    gQ[0].highlight([[0, c]]); if (r) gQ[1].highlight([[0, c], [1, c], [2, c]]); else gQ[1].clear();
    info.calc(r ? `<i>b</i><sub>2,${c}</sub> = ${f4(Q[0][0][c])} × (${[0, 1, 2].map((m) => `${f4(Q[1][m][c])}²`).join(' + ')}) / 3 = <b>${f4(x)}</b>` : `<i>b</i><sub>1,${c}</sub> = ${f4(Q[0][0][c])} × ${f4(Q[0][0][c])} × ${f4(Q[0][0][c])} = <b>${f4(x)}</b>`);
  }, onLeave: () => { gQ.forEach((g) => g.clear()); info.idle(); } });
}
const INV = {};
for (const [g, o, rs] of d.inv_rows) (INV[g] ??= {})[o] = rs;
const showInv = (on) => { const f = document.querySelector('.flow[data-card="2"]'); f?.classList.toggle('showinv', on || ['inv', 'x1'].includes(S.node)); f?.classList.toggle('showmsg', S.node === 'w'); };

const calcOn = (el, fn) => { el.addEventListener('pointerenter', () => info.calc(fn())); el.addEventListener('pointerleave', () => info.idle()); return el; };
const delta = (e) => d.atoms.positions[e.j].map((x, k) => x - d.atoms.positions[e.i][k]);
const zCalc = (s, n) => {
  const bits = d.species[s].onehot.map((x, c) => (x ? c : -1)).filter((c) => c >= 0), a = W.We[n][bits[0]], b = W.We[n][bits[1]];
  return `z<sub>${s},${n}</sub> = W<sub>e</sub>[${n}, group ${bits[0] + 1}] + W<sub>e</sub>[${n}, period ${bits[1] - 31}] = ${f4(a)} + ${f4(b)} = <b>${f4(d.species[s].z[n])}</b>`;
};
const etaCalc = (s, n) => {
  const z = d.species[s].z, row = W.Wc[n];
  return `η<sub>${s},${n}</sub> = Σ<sub>k</sub> W<sub>c</sub>[${n}, k] z<sub>k</sub> = ${[0, 1, 2].map((k) => `${f4(row[k])}×${f4(z[k])}`).join(' + ')} + … (32 terms) = <b>${f4(d.species[s].eta[n])}</b>`;
};
const yCalc = (e, l, m) => {
  const [x, y, z] = e.rhat, Y = e.Y[lm(l, m)], q = (t) => `${t} = <b>${f4(Y)}</b>`.replace(/(<sub>[12],)-/, '$1−');
  if (l === 0) return '<i>Y</i><sub>0,0</sub> = <b>1</b>, the same in every direction';
  if (l === 1) { const c = { [-1]: ['y', y], 0: ['z', z], 1: ['x', x] }[m]; return q(`<i>Y</i><sub>1,${m}</sub> = √3 r̂<sub>${c[0]}</sub> = √3 × ${f4(c[1])}`); }
  const F = { [-2]: `√15 r̂<sub>x</sub>r̂<sub>y</sub> = √15 × ${f4(x)} × ${f4(y)}`, [-1]: `√15 r̂<sub>y</sub>r̂<sub>z</sub> = √15 × ${f4(y)} × ${f4(z)}`, 0: `(√5/2)(3r̂<sub>z</sub>² − 1) = (√5/2)(3 × ${f4(z)}² − 1)`, 1: `√15 r̂<sub>x</sub>r̂<sub>z</sub> = √15 × ${f4(x)} × ${f4(z)}`, 2: `(√15/2)(r̂<sub>x</sub>² − r̂<sub>y</sub>²) = (√15/2)(${f4(x)}² − ${f4(y)}²)` };
  return q(`<i>Y</i><sub>2,${m}</sub> = ${F[m]}`);
};
const psiCalc = (e, r, q) => {
  const pM = phiMsg(e), Ii = T(e.I), x = T(e.psi)[r][q];
  const t = r === 0 ? `${f4(pM[0][q])} × ${f4(Ii[0][q])}` : r < 4 ? `${f4(pM[0][q])} × ${f4(Ii[r][q])}` : r < 7 ? `${f4(pM[r - 3][q])} × ${f4(Ii[0][q])}` : `(${[1, 2, 3].map((m) => `${f4(pM[m][q])}×${f4(Ii[m][q])}`).join(' + ')}) / 3`;
  return `ψ ${SROW[r]}, ch. ${q} = ${t} = <b>${f4(x)}</b>`;
};
const TRI = []; for (let a = 0; a < 14; a++) for (let b = a; b < 14; b++) TRI.push([a, b]);
const x2Calc = (pi, k, x) => {
  const p = atom();
  if (pi === 0) { const c = k >> 1, r = k & 1 ? 7 : 0; return `<i>A</i><sup>(2)</sup> ${SROW[r]}, ch. ${c} × <i>f</i> = ${f4(p.A2[c][r])} × ${f4(p.f1)} = <b>${f4(x)}</b>`; }
  if (pi < 3) { const l = pi - 1, [a, b] = TRI[k], P = p.P[l]; return `Gram<sub>${l}</sub>[${a}, ${b}] = ${P.map((row) => `${f4(row[a])}×${f4(row[b])}`).join(' + ')} = <b>${f4(x)}</b>`; }
  const c = k >> 1, Q0 = p.Q[0][0][c];
  return k & 1 ? `<i>Q</i><sub>0</sub>|<b>Q</b><sub>1</sub>|²/3, ch. ${c} = ${f4(Q0)} × (${p.Q[1].map((row) => `${f4(row[c])}²`).join(' + ')}) / 3 = <b>${f4(x)}</b>` : `<i>Q</i><sub>0</sub>³, ch. ${c} = ${f4(Q0)}³ = <b>${f4(x)}</b>`;
};
const NODES = {};
const node = (id, o) => { NODES[id] = { id, ...o }; };
const op = (id, o) => node(id, { op: true, cat: 'op', ...o });
const glyph = (html) => (el) => h('div', 'glyph', el, html);
const gateText = (layer) => `Add up what the neighbours send, then multiply by one number <i>f</i>. The sum grows with every neighbour, so a crowded atom would get numbers far larger than any seen in training. <i>f</i> keeps them in range, a built-in regularisation. Three steps for ${name(S.i)}:`;
function siluPlot(el, k) {
  const p = atom(), xs = Array.from({ length: 100 }, (_, q) => -6 + (q * 12) / 99);
  curve(el, { x: xs, ys: [{ y: xs.map(silu), color: 'var(--a-inv)', width: 2 }], xLabel: 'input of the neuron', yLabel: 'output',
    points: p.pre[k].map((x, q) => ({ x, y: p.h[k][q], color: 'var(--accent)', r: 2 })), height: 150 });
  h('p', 'note', el, `SiLU: a smooth ramp. Dots: the 256 neurons of ${name(S.i)}.`);
}
function hidden(id, k, at) {
  node(id, {
    card: 3, at, sym: `<b>h</b><sub>${k + 1}</sub>`, size: '256', cat: 'inv', mode: 'system', code: 'readout',
    title: `Hidden layer ${k + 1}`,
    text: () => `256 neurons. Each adds up its inputs${k === 0 ? ', plus the element head start α,' : ''} and bends the result with SiLU. Hover one.`,
    eq: () => `<b>h</b><sub>${k + 1}</sub> = SiLU(<b>W</b><sub>${k + 1}</sub>${k ? `<b>h</b><sub>${k}</sub>` : '<b>x′</b>'} + <b>b</b><sub>${k + 1}</sub>${k ? '' : ` + ${v('α', 'chem')}<sub><i>Z<sub>i</sub></i></sub>`})`,
    draw: (el) => {
      const p = atom(), al = d.species[sym(S.i)].alpha, b = [d.b1, d.b2, d.b3][k];
      grid(el, rows(p.h[k], WRAP), { cat: 'inv', compact: true, cell: CELL, ...hover((r, q, x) => {
        const u = r * WRAP + q, pre = p.pre[k][u], extra = k === 0 ? al[u] : 0;
        return `Σ W·in = ${f4(pre - b[u] - extra)}, + b ${f4(b[u])}${k === 0 ? ` + α ${f4(al[u])}` : ''} = ${f4(pre)} → SiLU → <b>${f4(x)}</b>`;
      }) });
    },
    extra: (el) => siluPlot(el, k),
  });
}
function dense(id, k, at) {
  const [data, [nr, nc]] = DENSE[k];
  const text = (r, c, w) => `W<sub>${k + 1}</sub>[${r}, ${c}] = <b>${f4(w)}</b>`;
  op(id, {
    card: 3, at, sym: `<b>W</b><sub>${k + 1}</sub>`, size: `${nr} × ${nc}`, learned: true, mode: 'system', code: 'readout',
    title: `Weights W<sub>${k + 1}</sub>`,
    text: () => `${(nr * nc).toLocaleString('en')} learned numbers. Row <i>u</i>: how much neuron <i>u</i> listens to each input. Bright is positive, dark negative.`,
    eq: () => `(<b>W</b><sub>${k + 1}</sub>${k ? `<b>h</b><sub>${k}</sub>` : '<b>x′</b>'})<sub><i>u</i></sub> = Σ<sub><i>q</i></sub> <i>W</i><sub><i>uq</i></sub> ${k ? `<i>h</i><sub>${k},<i>q</i></sub>` : '<i>x′</i><sub><i>q</i></sub>'}`,
    draw: (el) => mat(el, data, { nr, nc, text }),
    extra: (el) => { mat(el, data, { nr, nc, height: Math.min(300, (el.clientWidth || 336) * nr / nc), text }); matrixInfo(el, { rows: nr, cols: nc, values: data, name: `weights of W${'₁₂₃'[k]}` }); },
  });
}

node('r', {
  card: 1, at: [1, 1], sym: '|<b>r</b><sub><i>ij</i></sub>|', size: 'Å', cat: 'rad', mode: 'cutoff', code: 'vc_scale',
  title: 'Who is close?',
  text: () => `Each atom only looks 4 Å around itself (up to 6 Å for heavy elements). Every atom inside is a neighbour, bonded or not. ${name(S.i)} has ${nbrs(S.i).length}. Pick one:`,
  eq: () => `<i>r</i><sub>c,<i>ij</i></sub> = max[<i>r</i><sub>c</sub>(<i>Z<sub>i</sub></i>), <i>r</i><sub>c</sub>(<i>Z<sub>j</sub></i>)] = 4 Å`,
  draw: (el) => calcOn(h('div', 'scalar', el, `<b>${f4(edge().r)}</b>`), () => { const v = delta(edge()); return `|<b>r</b><sub>${name(S.j)}</sub> − <b>r</b><sub>${name(S.i)}</sub>| = √(${v.map((x) => `${f4(x)}²`).join(' + ')}) = <b>${f4(edge().r)}</b> Å`; }),
  extra: (el) => {
    const box = h('div', 'nbrs', el);
    for (const e of nbrs(S.i)) {
      const b = h('button', null, box, `${name(e.j)} <span>${fmt(e.r, 3)} Å</span>`);
      b.type = 'button'; b.setAttribute('aria-pressed', e.j === S.j); b.onclick = () => choose(e.j);
    }
    const P = d.atoms.positions, one = hops(S.i).one, items = [];
    for (let k = 0; k < N; k++) if (k !== S.i) items.push({ r: Math.hypot(...P[k].map((x, q) => x - P[S.i][q])), label: name(k), in: one.has(k) });
    distanceAxis(el, { items, rc: 4 });
  },
});
op('cheb', {
  card: 1, at: [1, 2], sym: 'Chebyshev', size: 'fixed', mode: 'edge', code: 'radial_basis',
  title: 'Fixed wiggles',
  text: () => `Nothing learned here: 8 smooth curves of the distance, all fading to zero at the cutoff. Dashed line: this edge.`,
  eq: () => `${v('<i>g<sub>k</sub></i>', 'rad')} = <i>T<sub>k</sub></i>(2<i>t</i> − 1) <i>e</i>(<i>t</i>), &nbsp;<i>t</i> = <i>r</i>/<i>r</i><sub>c</sub> = ${f4(edge().t)}`,
  draw: glyph('<i>T<sub>k</sub></i>(2<i>t</i>−1) <i>e</i>(<i>t</i>)'),
  extra: (el) => {
    const e = edge(), xs = Array.from({ length: 121 }, (_, k) => (k * 4.4) / 120);
    line(el, xs, Array.from({ length: 8 }, (_, k) => ({ y: xs.map((x) => chebyshev(x, e.rc)[k]), color: `color-mix(in srgb, var(--a-rad) ${100 - k * 9}%, var(--faint))`, width: 1.4, label: k % 2 ? null : `g${k + 1}` })), { xLabel: 'r (Å)', marker: e.r, height: 150, width: 340 });
  },
});
node('g', {
  card: 1, at: [1, 3], sym: v('<i>g<sub>k</sub></i>', 'rad'), size: '8', cat: 'rad', mode: 'edge', code: 'radial_basis',
  title: 'Distance as 8 numbers',
  text: () => `${f4(edge().r)} Å, written as 8 numbers. Move the atom a little and they change a little.`,
  eq: () => `${v('<b>g</b>', 'rad')}(${f4(edge().r)} Å)`,
  draw: (el) => { const e = edge(); grid(el, [e.g], { cat: 'rad', compact: true, cell: CELL, ...hover((_, k, x) => {
    const t = Math.min(e.r / e.rc, 1), s0 = 2 * t - 1, P = [1, s0];
    while (P.length <= 8) P.push(2 * s0 * P.at(-1) - P.at(-2));
    let env = 0; for (let q = 4; q >= 0; q--) env = env * t + ((q + 1) * (q + 2)) / 2;
    env *= (1 - t) ** 3;
    return `<i>T</i><sub>${k + 1}</sub>(2 × ${f4(t)} − 1) × <i>e</i>(${f4(t)}) = ${f4(P[k + 1])} × ${f4(env)} = <b>${f4(x)}</b>`;
  }) }); },
  extra: (el) => { const e = edge(); bars(el, e.g, { cat: 'rad', labels: e.g.map((_, k) => `g${k + 1}`), bw: 40, height: 120 }); },
});
op('cRB', {
  card: 1, at: [1, 4], sym: '<i>c</i><sup>R</sup>, <i>c</i><sup>B</sup>', size: '2 × 56 × 8', learned: true, mode: 'edge', code: 'radial',
  title: 'Learned curves',
  text: () => `Mix the 8 wiggles into smooth curves: 32 for ℓ = 0, 16 for ℓ = 1, 8 for ℓ = 2. There are two such sets, <i>R</i> and <i>B</i>. Below: the 32 curves for ℓ = 0, then both tables.`,
  eq: () => `${v('<i>R<sub>nℓ</sub></i>', 'rad')} = Σ<sub><i>k</i></sub> <i>c</i><sup>R</sup><sub><i>nℓk</i></sub> ${v('<i>g<sub>k</sub></i>', 'rad')}`,
  draw: (el) => { const row = h('div', 'prow', el); mat(row, W.cR.flat()); mat(row, W.cB.flat()); },
  extra: (el) => {
    const ys = RS.map((r) => radialAt(r, pairKey(edge())).R[0]);
    lbl(el, '<i>R</i><sub><i>n</i>,ℓ=0</sub>(<i>r</i>), 32 channels');
    curve(el, { x: RS, ys: ys[0].map((_, n) => ({ y: ys.map((a) => a[n]), color: `color-mix(in srgb, var(--a-rad) ${35 + (n % 8) * 8}%, transparent)`, width: 1.1 })), marker: edge().r, xLabel: 'r (Å)', height: 150 });
    lbl(el, '<i>c</i><sup>R</sup> and <i>c</i><sup>B</sup>: one row of 8 weights per radial function');
    const row = h('div', 'prow top', el);
    for (const [k, M] of [['R', W.cR], ['B', W.cB]]) {
      const col = h('div', 'pcol', row);
      stair(col, M.map((m, l) => ({ values: m, name: `ℓ = ${l}`, label: (r, c) => `c${k}, ℓ = ${l}, n = ${r}, k = ${c + 1}` })), { cat: 'rad', cell: 7, onHover: () => {}, onLeave: () => {} });
      h('span', 'plab', col, `<i>c</i><sup>${k}</sup>, 56 × 8`);
    }
  },
});
node('RB', {
  card: 1, at: [1, 5], sym: `${v('<i>R<sub>nℓ</sub></i>', 'rad')}, ${v('<i>B<sub>nℓ</sub></i>', 'rad')}`, size: '2 × (32 | 16 | 8)', cat: 'rad', mode: 'edge', code: 'radial',
  title: 'Curves at this distance',
  text: () => `All curves, read off at ${f4(edge().r)} Å. Finer angles get fewer curves, which keeps the model small.`,
  eq: () => `${v('<i>R</i>', 'rad')}, ${v('<i>B</i>', 'rad')} <span class="w">at</span> <i>r<sub>ij</sub></i>`,
  draw: (el) => {
    const e = edge(), row = el;
    NODES.RB.R = stair(row, radial(e.R), { cat: 'rad', cell: CELL });
    NODES.RB.B = stair(row, radial(e.B), { cat: 'rad', cell: CELL });
    rowHover(NODES.RB.R, (l, n) => `<i>R</i><sub>${n},ℓ=${l}</sub> = Σ<sub>k</sub> c·g = <b>${f4(e.R[l][n])}</b>`);
    rowHover(NODES.RB.B, (l, n) => `<i>B</i><sub>${n},ℓ=${l}</sub> = <b>${f4(e.B[l][n])}</b>`);
  },
});
node('Z', {
  card: 1, at: [2, 1], sym: '<i>Z<sub>i</sub></i>, <i>Z<sub>j</sub></i>', size: 'group | period', cat: 'chem', mode: 'edge', code: 'type_onehot',
  title: 'Element as a place in the table',
  text: () => `The model only knows where an element sits in the periodic table: one bit for its column, one for its row. ${sym(S.i)} and ${sym(S.j)} are marked.`,
  eq: () => `[group | period] ∈ {0, 1}<sup>39</sup>`,
  draw: (el) => { const e = edge(); for (const k of [e.i, e.j]) grid(el, wrap(d.species[sym(k)].onehot), { cat: 'chem', compact: true, cell: CELL, ...hover((r, c0) => { const c = r * WRAP + c0; return `${sym(k)}: ${c < 32 ? `group column ${c + 1}` : `period ${c - 31}`}`; }) }); },
  extra: (el) => { const e = edge(); periodicTable(el, { marks: [...new Set([sym(e.i), sym(e.j)])].map((s) => ({ Z: d.species[s].Z, label: s, color: s === 'O' ? 'var(--a-ten)' : 'var(--a-chem)' })) }); },
});
const embedOp = (id, at) => op(id, {
  card: 1, at, sym: '<b>W</b><sub>e</sub>', size: '32 × 39', learned: true, mode: 'edge', code: 'embed',
  title: 'Look up the element',
  text: () => `The two bits just pick two columns of <b>W</b><sub>e</sub> and add them. Highlighted: the columns for ${sym(S.j)}.`,
  eq: () => `${v('<b>z</b><sub><i>Z</i></sub>', 'chem')} = <b>W</b><sub>e</sub>[:, group] + <b>W</b><sub>e</sub>[:, period]`,
  draw: (el) => mat(el, W.We),
  extra: (el) => {
    const bits = d.species[sym(S.j)].onehot.map((x, c) => (x ? c : -1)).filter((c) => c >= 0);
    lbl(el, `<b>W</b><sub>e</sub>, 32 × 39. Columns ${bits.map((c) => (c < 32 ? `group ${c + 1}` : `period ${c - 31}`)).join(' and ')} add up to z<sub>${sym(S.j)}</sub>`);
    const gr = grid(el, W.We, { cat: 'chem', compact: true, cell: 7, ...hover((r, c, x) => `W<sub>e</sub>[${r}, ${c}] = <b>${f4(x)}</b>`) });
    gr.highlight(W.We.flatMap((_, r) => bits.map((c) => [r, c])));
  },
});
embedOp('We', [2, 2]);
node('zz', {
  card: 1, at: [2, 3], sym: `${v('<b>z</b><sub><i>Z<sub>i</sub></i></sub>', 'chem')} ⊕ ${v('<b>z</b><sub><i>Z<sub>j</sub></i></sub>', 'chem')}`, size: '32 + 32', cat: 'chem', mode: 'edge', code: 'embed',
  title: 'Element fingerprints',
  text: () => `32 learned numbers per element. Similar elements get similar numbers. Below: all elements in 2D. Hover a dot.`,
  eq: () => `${v('<b>z</b><sub><i>Z<sub>i</sub></i></sub>', 'chem')} ⊕ ${v('<b>z</b><sub><i>Z<sub>j</sub></i></sub>', 'chem')} ∈ ℝ<sup>64</sup>`,
  draw: (el) => { const e = edge(); grid(el, [...wrap(d.species[sym(e.i)].z), ...wrap(d.species[sym(e.j)].z)], { cat: 'chem', compact: true, cell: CELL, label: (r, c) => `${sym(r > 1 ? e.j : e.i)}, index ${(r % 2) * WRAP + c}`, ...hover((r, c) => zCalc(sym(r > 1 ? e.j : e.i), (r % 2) * WRAP + c)) }); },
  extra: (el) => { const e = edge(); pca(el, 'z', 'Embeddings <b>z</b>', [sym(e.i), sym(e.j)]); },
});
op('mlp', {
  card: 1, at: [2, 4], word: true, sym: 'FiLM network', size: '64 → 32 → 112', learned: true, mode: 'edge', code: 'film_mlp',
  title: 'FiLM network',
  text: () => `A small network reads both elements and returns 56 γ and 56 β, one pair per curve. Below: its layers, the hidden values for ${sym(edge().i)}–${sym(edge().j)}, and its two weight matrices.`,
  eq: () => `(${v('γ', 'chem')}, ${v('β', 'chem')}) = <b>W</b><sub>2</sub> SiLU(<b>W</b><sub>1</sub>(${v('<b>z</b><sub><i>Z<sub>i</sub></i></sub>', 'chem')} ⊕ ${v('<b>z</b><sub><i>Z<sub>j</sub></i></sub>', 'chem')}) + <b>b</b><sub>1</sub>) + <b>b</b><sub>2</sub>`,
  draw: (el) => { const row = h('div', 'prow', el); mat(row, W.film0); mat(row, W.film2); },
  extra: (el) => {
    layers(el, [64, 32, 112], { labels: ['z ⊕ z', 'hidden', 'γ, β'], color: 'var(--a-chem)' });
    const row = h('div', 'prow top', el);
    for (const [M, t] of [[W.film0, '<b>W</b><sub>1</sub>, 32 × 64'], [W.film2, '<b>W</b><sub>2</sub>, 112 × 32']]) { const c = h('div', 'pcol', row); mat(c, M, { height: 130 }); h('span', 'plab', c, t); }
    lbl(el, `hidden layer for ${sym(edge().i)}–${sym(edge().j)}, 32 values`);
    grid(el, wrap(d.film_hidden[pairKey(edge())]), { cat: 'chem', compact: true, cell: 9, ...hover((r, c, x) => `hidden ${r * WRAP + c}: <b>${f4(x)}</b>`) });
  },
});
node('gb', {
  card: 1, at: [2, 5], sym: `${v('γ', 'chem')}, ${v('β', 'chem')}`, size: '2 × (32 | 16 | 8)', cat: 'chem', mode: 'edge', code: 'film_table',
  title: 'Tuning knobs for this pair',
  text: () => `γ stretches each curve, β mixes in the <i>B</i> set. They depend only on the two elements, so H and O need just 4 sets.`,
  eq: () => `(${v('γ', 'chem')}, ${v('β', 'chem')})<sub>${sym(edge().i)}${sym(edge().j)}</sub>`,
  draw: (el) => {
    const F = film(edge()), row = el;
    NODES.gb.G = stair(row, radial(F.gamma), { cat: 'chem', cell: CELL });
    NODES.gb.Bt = stair(row, radial(F.beta), { cat: 'chem', cell: CELL });
    rowHover(NODES.gb.G, (l, n) => `γ<sub>${n},ℓ=${l}</sub> = <b>${f4(F.gamma[l][n])}</b>`);
    rowHover(NODES.gb.Bt, (l, n) => `β<sub>${n},ℓ=${l}</sub> = <b>${f4(F.beta[l][n])}</b>`);
  },
  extra: (el) => {
    const F = film(edge());
    lbl(el, 'γ for ℓ = 0'); bars(el, F.gamma[0], { cat: 'chem', bw: 10, height: 90 });
    lbl(el, 'β for ℓ = 0'); bars(el, F.beta[0], { cat: 'chem', bw: 10, height: 90 });
  },
});
op('film', {
  card: 1, at: [2, 6], sym: 'FiLM', size: 'per channel', mode: 'edge', code: 'film_apply',
  title: 'Tune the curves',
  text: () => `The same learned curve, bent differently for each element pair. Below: channel 0 for O–H, O–O, H–H and H–O.`,
  eq: () => `${v('<i>R̃</i>', 'rad')} = (1 + ${v('γ', 'chem')}) ${v('<i>R</i>', 'rad')} + ${v('β', 'chem')} ${v('<i>B</i>', 'rad')}`,
  draw: glyph('(1+γ)<i>R</i> + β<i>B</i>'),
  extra: (el) => {
    const pairs = ['OH', 'OO', 'HH', 'HO'], cols = ['var(--a-ten)', 'var(--a-chem)', 'var(--a-rad)', 'var(--a-ang)'];
    const ys = [{ y: RS.map((r) => radialAt(r, 'OH').R[0][0]), color: 'var(--faint)', width: 2.5, label: 'R, before' }];
    pairs.forEach((pk, q) => ys.push({ y: RS.map((r) => radialAt(r, pk).Rt[0][0]), color: cols[q], width: 1.5, label: `R̃ ${pk[0]}–${pk[1]}` }));
    line(el, RS, ys, { marker: edge().r, xLabel: 'r (Å)', height: 160, width: 340 });
  },
});
node('Rt', {
  card: 1, at: [2, 7], sym: v('<i>R̃<sub>nℓ</sub></i>', 'rad'), size: '32 | 16 | 8', cat: 'rad', mode: 'edge', code: 'film_apply',
  title: 'Curves for this pair',
  text: () => `Hover a cell: <i>R</i>, <i>B</i>, γ and β light up and the sum is worked out with the real numbers. Below: all final curves.`,
  eq: () => `${v('<i>R̃</i>', 'rad')} = (1 + ${v('γ', 'chem')}) ${v('<i>R</i>', 'rad')} + ${v('β', 'chem')} ${v('<i>B</i>', 'rad')}`,
  draw: (el) => {
    const e = edge(), F = film(e);
    NODES.Rt.st = stair(el, radial(e.Rt), { cat: 'rad', cell: CELL });
    rowHover(NODES.Rt.st, (l, n) => {
      for (const s of [NODES.RB.R, NODES.RB.B, NODES.gb.G, NODES.gb.Bt, NODES.Rt.st]) s?.highlight(l, [cellOf(l, n)]);
      return `<i>R̃</i><sub>${n},ℓ=${l}</sub> = (1 + ${f4(F.gamma[l][n])}) × ${f4(e.R[l][n])} + ${f4(F.beta[l][n])} × ${f4(e.B[l][n])} = <b>${f4(e.Rt[l][n])}</b>`;
    }, () => [NODES.RB.R, NODES.RB.B, NODES.gb.G, NODES.gb.Bt].forEach((s) => s?.clear()));
  },
  extra: (el) => {
    const e = edge(), ys = RS.map((r) => radialAt(r, pairKey(e)).Rte);
    for (const l of [0, 1, 2]) {
      lbl(el, `<i>R̃</i> η, ℓ = ${l}, ${NL[l]} channels, ${sym(e.i)}–${sym(e.j)}`);
      curve(el, { x: RS, ys: ys[0][l].map((_, n) => ({ y: ys.map((a) => a[l][n]), color: `color-mix(in srgb, var(--a-rad) ${35 + (n % 8) * 8}%, transparent)`, width: 1.1 })), marker: e.r, xLabel: 'r (Å)', height: 110 });
    }
  },
});
node('rhat', {
  card: 1, at: [3, 1], sym: '<b>r̂</b><sub><i>ij</i></sub>', size: '3', cat: 'ang', mode: 'edge', code: 'descriptor',
  title: 'Which direction?',
  text: () => `The edge from ${name(S.i)} to ${name(S.j)}, shrunk to length 1.`,
  eq: () => `<b>r̂</b> = <b>r</b><sub><i>ij</i></sub>/|<b>r</b><sub><i>ij</i></sub>| = (${edge().rhat.map(f4).join(', ')})`,
  draw: (el) => grid(el, [edge().rhat], { cat: 'ang', compact: true, cell: CELL, label: (_, c) => 'xyz'[c], ...hover((_, c, x) => `r̂<sub>${'xyz'[c]}</sub> = Δ${'xyz'[c]} / |<b>r</b>| = ${f4(delta(edge())[c])} / ${f4(edge().r)} = <b>${f4(x)}</b>`) }),
});
op('Yf', {
  card: 1, at: [3, 3], sym: 'harmonics', size: 'fixed, ℓ ≤ 2', mode: 'edge', code: 'angular',
  title: 'Direction patterns',
  text: () => `Nine fixed patterns. A shape’s distance from the centre is its size in that direction: yellow positive, purple negative. The arrow is this edge, seen as in the 3D view. Where it meets the shape (dot) gives the number below.`,
  eq: () => `${v('<i>Y<sub>ℓm</sub></i>', 'ang')}(<b>r̂</b>), &nbsp;ℓ = 0, 1, 2; &nbsp;<i>m</i> = −ℓ … ℓ`,
  draw: glyph('<i>Y<sub>ℓm</sub></i>(<b>r̂</b>)'),
  extra: (el) => {
    const host = h('div', null, el), draw = () => { host.replaceChildren(); harmonics3d(host, { rhat: edge().rhat, lmax: 2, view: viewAxes() }); };
    draw(); S.redrawY = draw;
    h('p', 'note', el, 'Turn the molecule in the 3D view and the shapes turn with it.');
  },
});
node('Y', {
  card: 1, at: [3, 5], sym: v('<i>Y<sub>ℓm</sub></i>', 'ang'), size: '1 | 3 | 5', cat: 'ang', mode: 'edge', code: 'angular',
  title: 'Direction as 9 numbers',
  text: () => `Turn the molecule and these numbers mix in a known way. Later only the parts that never change are kept, so turning the molecule cannot change the energy.`,
  eq: () => `${v('<i>Y<sub>ℓm</sub></i>', 'ang')}(<b>r̂</b><sub><i>ij</i></sub>)`,
  draw: (el) => {
    const e = edge();
    NODES.Y.st = stair(el, [0, 1, 2].map((l) => ({ values: [e.Y.slice(l * l, (l + 1) ** 2)] })), { cat: 'ang', cell: CELL });
    rowHover(NODES.Y.st, (l, mi) => yCalc(e, l, mi - l));
  },
  extra: (el) => bars(el, edge().Y, { cat: 'ang', labels: LMN, bw: 36, height: 120 }),
});
node('Zj', {
  card: 1, at: [4, 1], sym: '<i>Z<sub>j</sub></i>', size: '39', cat: 'chem', mode: 'edge', code: 'type_onehot',
  title: 'The neighbour’s element', text: () => `The same two bits, for ${name(S.j)} only.`, eq: () => `[group | period]`,
  draw: (el) => grid(el, wrap(d.species[sym(S.j)].onehot), { cat: 'chem', compact: true, cell: CELL, ...hover((r, c0, x) => { const c = r * WRAP + c0; return `${sym(S.j)}: ${c < 32 ? `group column ${c + 1}` : `period ${c - 31}`} = <b>${x}</b>`; }) }),
  extra: (el) => periodicTable(el, { marks: [{ Z: d.species[sym(S.j)].Z, label: sym(S.j), color: 'var(--a-chem)' }] }),
});
embedOp('We2', [4, 2]);
node('zj', {
  card: 1, at: [4, 3], sym: v('<b>z</b><sub><i>Z<sub>j</sub></i></sub>', 'chem'), size: '32', cat: 'chem', mode: 'edge', code: 'embed',
  title: 'Its fingerprint', text: () => `The same 32 numbers as above, for ${sym(S.j)}.`, eq: () => `${v('<b>z</b><sub><i>Z<sub>j</sub></i></sub>', 'chem')} = <b>W</b><sub>e</sub> [group | period]`,
  draw: (el) => grid(el, wrap(d.species[sym(S.j)].z), { cat: 'chem', compact: true, cell: CELL, ...hover((r, c) => zCalc(sym(S.j), r * WRAP + c)) }),
  extra: (el) => pca(el, 'z', 'Embeddings <b>z</b>', [sym(S.j)]),
});
op('Wc', {
  card: 1, at: [4, 4], sym: '<b>W</b><sub>c</sub>', size: '32 × 32', learned: true, mode: 'edge', code: 'chem0',
  title: 'Volume per channel',
  text: () => `A learned 32 × 32 matrix turns the fingerprint into one weight per channel, η.`,
  eq: () => `${v('η', 'chem')}<sub><i>Z</i></sub> = <b>W</b><sub>c</sub> ${v('<b>z</b><sub><i>Z</i></sub>', 'chem')}`,
  draw: (el) => mat(el, W.Wc),
  extra: (el) => grid(el, W.Wc, { cat: 'chem', compact: true, cell: 8, ...hover((r, c, x) => `W<sub>c</sub>[${r}, ${c}] = <b>${f4(x)}</b>`) }),
});
node('eta', {
  card: 1, at: [4, 5], sym: v('η<sub><i>Z<sub>j</sub></i>,<i>n</i></sub>', 'chem'), size: '32', cat: 'chem', mode: 'edge', code: 'chem0',
  title: 'How loud is this element?',
  text: () => `One weight per channel. H and O use the same channels at very different volumes. That is how the model tells them apart.`,
  eq: () => `${v('η', 'chem')}<sub>${sym(S.j)}</sub> = <b>W</b><sub>c</sub> ${v('<b>z</b>', 'chem')}<sub>${sym(S.j)}</sub>`,
  draw: (el) => { NODES.eta.g = grid(el, wrap(d.species[sym(S.j)].eta), { cat: 'chem', compact: true, cell: CELL, ...hover((r, n) => etaCalc(sym(S.j), r * WRAP + n)) }); },
  extra: (el) => { for (const s of ['H', 'O']) { lbl(el, `η<sub>${s}</sub>`); bars(el, d.species[s].eta, { cat: 'chem', bw: 10, height: 80 }); } pca(el, 'eta', 'Channel weights η', [sym(S.j)]); },
});
op('prod1', {
  card: 1, at: [3, 7], sym: 'multiply', size: 'element-wise', mode: 'edge', code: 'object',
  title: 'Multiply',
  text: () => `Each number is how far × which direction × which element.`,
  eq: () => `${v('<i>R̃<sub>nℓ</sub></i>', 'rad')} · ${v('<i>Y<sub>ℓm</sub></i>', 'ang')} · ${v('η<sub><i>n</i></sub>', 'chem')}`,
  draw: glyph('<i>R̃</i> · <i>Y</i> · η'),
});
node('phi', {
  card: 1, at: [4, 7], span: 2, sym: v('φ<sub><i>ij</i>,<i>nℓm</i></sub>', 'ten'), size: '32 + 3·16 + 5·8 = 120', cat: 'ten', mode: 'edge', code: 'object',
  title: 'Everything about one edge',
  text: () => `120 numbers for this edge. Rows: <i>m</i>, columns: channels. Hover a cell to see its three factors.`,
  eq: () => `${v('φ', 'ten')}<sub><i>ij</i>,<i>nℓm</i></sub> = ${v('<i>R̃<sub>nℓ</sub></i>', 'rad')} ${v('<i>Y<sub>ℓm</sub></i>', 'ang')} ${v('η<sub><i>Z<sub>j</sub></i>,<i>n</i></sub>', 'chem')}`,
  draw: (el) => {
    const e = edge(), eta = d.species[sym(e.j)].eta;
    const st = stair(el, perL((l, n, m) => e.Rt[l][n] * e.Y[lm(l, m)] * eta[n]), { cat: 'ten', cell: CELL });
    rowHover(st, (l, n, r) => {
      const m = r - l;
      NODES.Rt.st?.highlight(l, [cellOf(l, n)]); NODES.Y.st?.highlight(l, [[0, l + m]]); NODES.eta.g?.highlight([cellOf(0, n)]);
      return `φ<sub>${n},${l},${m}</sub> = ${f4(e.Rt[l][n])} × ${f4(e.Y[lm(l, m)])} × ${f4(eta[n])} = <b>${f4(e.Rt[l][n] * e.Y[lm(l, m)] * eta[n])}</b>`;
    }, () => { NODES.Rt.st?.clear(); NODES.Y.st?.clear(); NODES.eta.g?.clear(); });
  },
});

const sumOp = (id, at, layer) => op(id, {
  card: 2, at, sym: 'sum + gate', size: 'over neighbours', mode: layer ? 'hop2' : 'sum', code: 'gate',
  title: 'Add up, then rescale',
  text: () => gateText(layer),
  eq: () => `<i>f</i> = <i>a</i><sub>0</sub>/σ · (1 + ρ²/κ²)<sup>−1/2</sup> = ${f4(layer ? atom().f1 : atom().f0)}`,
  draw: glyph('<i>f</i> · Σ<sub><i>j</i></sub>'),
  extra: (el) => gateSteps(el, layer),
});
sumOp('sum1', [1, 1], 0);
node('A1', {
  card: 2, at: [1, 2], sym: `${v('<i>A</i>', 'ten')}<sup>(1)</sup><sub><i>i</i></sub>`, size: '120', cat: 'ten', mode: 'sum', code: 'bond_sum',
  title: 'Add up the neighbours',
  text: () => `All ${nbrs(S.i).length} edges, added up. The order does not matter. Hover a cell: the 3D view shows each neighbour’s share.`,
  eq: () => `${v('<i>A</i>', 'ten')}<sup>(1)</sup><sub><i>i</i></sub> = Σ<sub><i>j</i> ∈ 𝒩(<i>i</i>)</sub> ${v('φ', 'ten')}<sub><i>ij</i></sub>`,
  draw: (el) => {
    const nb = nbrs(S.i), st = stair(el, perL((l, n, m) => A1(S.i, l, n, m)), { cat: 'ten', cell: CELL });
    rowHover(st, (l, n, r) => {
      const m = r - l, parts = nb.map((e) => [e.j, e.phi[l][n] * e.Y[lm(l, m)]]), top = Math.max(...parts.map((q) => Math.abs(q[1]))) || 1;
      show('sum', new Map(parts.map(([j, x]) => [j, Math.abs(x) / top])));
      return parts.map(([j, x]) => `${f4(x)}<sub>${name(j)}</sub>`).join(' + ') + ` = <b>${f4(A1(S.i, l, n, m))}</b>`;
    }, () => show('sum'));
  },
});
op('cg1', {
  card: 2, at: [1, 3], sym: 'CG product', size: 'fixed', mode: 'cutoff', code: 'products',
  title: 'The density trick (ACE)',
  text: () => `Pairs and triples of neighbours without looping over them: multiply the sum <i>A</i> with itself. This is the trick of the atomic cluster expansion (ACE). Three steps:`,
  eq: () => `(${v('<i>A</i>', 'ten')}${v('<i>A</i>', 'ten')})<sub><i>LM</i></sub> = Σ <i>C</i><sup><i>LM</i></sup><sub>ℓ<sub>1</sub><i>m</i><sub>1</sub>ℓ<sub>2</sub><i>m</i><sub>2</sub></sub> ${v('<i>A</i>', 'ten')}<sub>ℓ<sub>1</sub><i>m</i><sub>1</sub></sub>${v('<i>A</i>', 'ten')}<sub>ℓ<sub>2</sub><i>m</i><sub>2</sub></sub>`,
  draw: glyph('<i>A</i> ⊗ <i>A</i> ⊗ <i>A</i>'),
  extra: (el) => pairTable(el),
});
node('prod', {
  card: 2, at: [1, 4], cspan: 2, sym: `${v('ℬ', 'ten')}<sup>(ν)</sup><sub><i>i</i></sub>`, size: 'ν = 1 · 2 · 3', cat: 'ten', mode: 'cutoff', code: 'products',
  title: 'Body orders',
  text: () => `ν = how many neighbours meet in one term: 1 alone (distances), 2 in pairs (angles), 3 in triples. With the centre atom, that is body order ν + 1. Rows: ℓ = 0 on top, then ℓ = 1 (and ℓ = 2 for ν = 1). Colours show the ν-th root, so one big cube does not hide the rest.`,
  eq: () => `${v('ℬ', 'ten')}<sup>(2)</sup> = ${v('<i>A</i>', 'ten')} ⊗ ${v('<i>A</i>', 'ten')}, &nbsp;${v('ℬ', 'ten')}<sup>(3)</sup> = ${v('ℬ', 'ten')}<sup>(2)</sup> ⊗ ${v('<i>A</i>', 'ten')}`,
  draw: (el) => {
    const p = atom(), row = h('div', 'prow top', el);
    NODES.prod.g = {};
    for (const o of ['1', '2', '3']) {
      const col = h('div', 'pcol', row);
      p.prod.forEach((pg, g) => {
        const v = T(pg[o]), meta = d.prod_meta[g][o], cell = cs(count(v)), lo = d.groups[g][1], box = h('div', 'pblk', col);
        const scale = (x) => Math.sign(x) * Math.abs(x) ** (1 / +o);
        const sets = [0, 1, 2].map((L) => meta.map((q, r) => [q[0], r]).filter(([l]) => l === L).map(([, r]) => r));
        const what = (r) => { const [L, M, lab] = meta[r]; return [lab, L ? `ℓ = ${L}, m = ${String(M).replace('-', '−')}` : 'ℓ = 0']; };
        const grids = sets.map((rs, L) => rs.length ? grid(box, rs.map((r) => v[r]), { cat: 'ten', compact: true, cell, scale,
          label: (k, c) => { const [lab, lm] = what(rs[k]); return `${subs(lab)}, ${lm}, channel ${lo + c}`; },
          ...hover((k, c, x) => { const [lab, lm] = what(rs[k]); return `ℬ<sup>(${o})</sup>: ${lab} → ${lm}, channel ${lo + c} = <b>${f4(x)}</b> · ${['invariant, kept in <b>x</b><sup>(1)</sup>', 'turns with the molecule, goes into the message', 'turns with the molecule, not used further'][L]}`; }) }) : null);
        for (const L of [1, 2]) grids[L]?.el.querySelectorAll('.w-cells i').forEach((c) => c.classList.add('nv', ...(L === 2 ? ['nw'] : [])));
        NODES.prod.g[g + o] = {
          clear: () => grids.forEach((q) => q?.clear()),
          highlight: (list) => { grids.forEach((q) => q?.clear()); for (const [r, c] of list) { const L = sets.findIndex((q) => q.includes(r)); grids[L]?.highlight([[sets[L].indexOf(r), c]]); } },
        };
      });
      h('span', 'plab', col, `ν = ${o}`);
    }
  },
  extra: (el) => bodyOrder(el),
});
op('inv', {
  card: 2, at: [1, 6], sym: 'keep ℓ = 0', size: 'invariant', mode: 'cutoff', code: 'features',
  title: 'Keep what never changes',
  text: () => `Keep the ℓ = 0 rows of ℬ (the top rows). They stay the same when the molecule turns. The ℓ ≤ 1 rows also go on into the message.`,
  eq: () => `${v('<b>x</b>', 'inv')}<sup>(1)</sup> = <span class="up">[</span>${v('ℬ', 'ten')}<sup>(ν)</sup><span class="up">]</span><sub>ℓ=0</sub>`,
  draw: glyph('<span class="up">[</span> ℬ <span class="up">]</span><sub>ℓ=0</sub>'),
});
node('x1', {
  card: 2, at: [1, 7], sym: `${v('<b>x</b>', 'inv')}<sup>(1)</sup><sub><i>i</i></sub>`, size: '32 + 56 + 64 = 152', cat: 'inv', mode: 'cutoff', code: 'features',
  title: 'Layer 1 features',
  text: () => `152 invariant numbers (ℓ = 0 only) about the surroundings of ${name(S.i)} within 4 Å. They do not change when the molecule turns. Below: the three oxygens. Same element, different surroundings, different numbers.`,
  eq: () => `${v('<b>x</b>', 'inv')}<sup>(1)</sup><sub><i>i</i></sub> ∈ ℝ<sup>152</sup>`,
  draw: (el) => {
    const p = atom(); let off = 0; const by = { 1: [], 2: [], 3: [] }, src = { 1: [], 2: [], 3: [] };
    for (const [g, o, n] of d.x1_parts) {
      by[o].push(...p.x1.slice(off, off + n)); off += n;
      const rs = INV[g][o];
      for (let k = 0; k < n; k++) src[o].push([g, rs[k % rs.length], Math.floor(k / rs.length)]);
    }
    stack(el, [1, 2, 3].map((o) => [`ν = ${o}`, by[o]]), 'inv', (pi, k, x) => {
      const [g, r, c] = src[pi + 1][k] ?? [];
      if (g == null) return null;
      showInv(true);
      Object.values(NODES.prod.g).forEach((q) => q.clear());
      NODES.prod.g[g + String(pi + 1)].highlight([[r, c]]);
      return `x<sup>(1)</sup> = ℬ<sup>(${pi + 1})</sup>, function ${r}, channel ${d.groups[g][1] + c} = <b>${f4(x)}</b>`;
    }, () => { Object.values(NODES.prod.g).forEach((q) => q.clear()); showInv(false); });
  },
  extra: (el) => { for (const k of [0, 3, 6]) { lbl(el, name(k)); grid(el, rows(d.per_atom[k].x1, 38), { cat: 'inv', compact: true, cell: 7, max: 1.5 }); } },
});
op('w', {
  card: 2, at: [2, 4], sym: '<i>w</i><sup>(ν)</sup>', size: '240 × 14', learned: true, mode: 'hop2', code: 'reduce',
  title: 'Message weights',
  text: () => `Learned weights pack each atom’s products into a 14-channel message <i>I</i>. Per channel <i>q</i>: one number <i>I</i><sub>0</sub> (ℓ = 0) and one arrow <i>I</i><sub>1,−1</sub>, <i>I</i><sub>1,0</sub>, <i>I</i><sub>1,1</sub> (ℓ = 1, its y, z and x parts). The same weights act on x, y and z, so the message turns with the molecule. Highlighted in ℬ: the entries it uses, every ℓ ≤ 1 row.`,
  eq: () => `${v('<i>I</i>', 'ten')}<sub><i>j</i>,<i>qℓm</i></sub> = Σ<sub>ν,<i>p</i>,<i>n</i></sub> <i>w</i><sup>(ν)</sup><sub><i>qnp</i></sub> ${v('ℬ', 'ten')}<sup>(ν)</sup><sub><i>j</i>,<i>npm</i></sub>`,
  draw: (el) => { const all = W.mix.flatMap((m) => m.values); mat(el, all, { nr: all.length / 14, nc: 14}); },
  extra: (el) => {
    messageSteps(el);
    for (const m of W.mix) { lbl(el, `<i>w</i>, channel group ${m.group}, ℓ = ${m.l}, ${m.shape.join(' × ')}`); mat(el, m.values, { nr: m.shape[0] * m.shape[1], nc: 14, height: Math.min(120, m.shape[0] * m.shape[1]) }); }
  },
});
node('Ij', {
  card: 2, at: [2, 5], sym: `${v('<i>I</i>', 'ten')}<sub><i>j</i></sub>`, size: '4 × 14 · at j', cat: 'ten', mode: 'hop2', code: 'reduce',
  title: 'What the neighbour says',
  text: () => `Every atom packs what it found into a message. Here: ${name(S.j)}, the neighbour picked in the 3D view. Step by step:`,
  eq: () => `${v('<i>I</i>', 'ten')}<sub><i>j</i></sub> = Σ <i>w</i> ${v('ℬ', 'ten')}<sub><i>j</i></sub>`,
  draw: (el) => labelled(el, L4, T(atom(S.j).I), { cat: 'ten', cell: 8, small: true, label: (r, q) => `${subs(IROW[r])}, channel ${q}`, ...hover((r, q, x) => `<i>I</i><sub>${name(S.j)}</sub>, ${IROW[r]}, channel ${q} = <b>${f4(x)}</b>`) }),
  extra: (el) => messageSteps(el),
});
op('echo', {
  card: 2, at: [2, 6], sym: '− echo', size: 'fixed', mode: 'hop2', code: 'backflow',
  title: 'Drop the echo',
  text: () => `${name(S.j)}’s sum includes the edge back to ${name(S.i)}. That part is removed, so ${name(S.i)} only hears something new.`,
  eq: () => `${v('<i>I</i>', 'ten')}<sub><i>j</i>→<i>i</i></sub> = ${v('<i>I</i>', 'ten')}<sub><i>j</i></sub> − <span class="w">echo</span><sub><i>i</i>→<i>j</i></sub>`,
  draw: glyph('<i>I<sub>j</sub></i> − <span class="w">echo</span>'),
  extra: (el) => messageSteps(el),
});
node('I', {
  card: 2, at: [2, 7], sym: `${v('<i>I</i>', 'ten')}<sub><i>j</i>→<i>i</i></sub>`, size: '4 × 14 · edge j→i', cat: 'ten', mode: 'hop2', code: 'backflow',
  title: `Message ${name(S.j)} → ${name(S.i)}`,
  text: () => { const { two } = hops(S.i); return `A summary of everything within 4 Å of ${name(S.j)}. Through its messages, ${name(S.i)} learns about ${[...two].map(name).join(', ') || 'no further atoms'}, which it cannot see itself.`; },
  eq: () => `${v('<i>I</i>', 'ten')}<sub><i>j</i>→<i>i</i></sub> = ${v('<i>I</i>', 'ten')}<sub><i>j</i></sub> − <span class="w">echo</span><sub><i>i</i>→<i>j</i></sub>`,
  draw: (el) => {
    const e = edge(), pj = atom(S.j);
    labelled(el, L4, T(e.I), { cat: 'ten', cell: 8, small: true, label: (r, q) => `${subs(IROW[r])}, channel ${q}`, ...hover((r, q) => `${f4(pj.I[q][r])} − ${f4(e.back[q][r])} = <b>${f4(e.I[q][r])}</b>`) });
  },
  extra: (el) => messageSteps(el),
});
node('phim', {
  card: 2, at: [3, 1], sym: `${v('φ', 'ten')}<sub><i>ij</i></sub>, ℓ ≤ 1`, size: '4 × 14 · from 1', cat: 'ten', mode: 'edge', code: 'object',
  title: 'The edge, again',
  text: () => `The same φ as in card 1, first 14 channels only, ℓ ≤ 1: one row ℓ = 0 and three rows ℓ = 1 (m = −1, 0, 1). In card 1 the 32 ℓ = 0 channels are wrapped into two rows. They say how far away and in which direction the message comes from.`,
  eq: () => `${v('φ', 'ten')}<sub><i>ij</i>,<i>n</i>ℓ<i>m</i></sub>, &nbsp;<i>n</i> < 14, ℓ ≤ 1`,
  draw: (el) => labelled(el, L4, phiMsg(edge()), { cat: 'ten', cell: 8, small: true, label: (r, q) => `${subs(PROW[r])}, channel ${q}`, ...hover((r, q, x) => { const e = edge(), l = r ? 1 : 0; return `${PROW[r]}, ch. ${q} = <i>R̃</i>η × <i>Y</i> = ${f4(e.phi[l][q])} × ${f4(e.Y[r])} = <b>${f4(x)}</b>`; }) }),
  extra: (el) => messageSteps(el),
});
op('cg2', {
  card: 2, at: [3, 2], sym: 'CG coupling', size: 'fixed', mode: 'hop2', code: 'ycouple',
  title: 'Join message and edge',
  text: () => `Now the result knows where the message came from. Step by step:`,
  eq: () => `${v('ψ', 'ten')}<sub><i>ij</i></sub> = CG(${v('φ', 'ten')}<sub><i>ij</i></sub> ⊗ ${v('<i>I</i>', 'ten')}<sub><i>j</i>→<i>i</i></sub>)`,
  draw: glyph('φ ⊗ <i>I</i>'),
  extra: (el) => messageSteps(el),
});
node('psi', {
  card: 2, at: [3, 3], sym: v('ψ<sub><i>ij</i></sub>', 'ten'), size: '8 × 14 · edge j→i', cat: 'ten', mode: 'hop2', code: 'ycouple',
  title: 'Joined message', text: () => `8 kinds of product × 14 channels for ${name(S.i)}–${name(S.j)}. Step by step:`,
  extra: (el) => messageSteps(el),
  eq: () => `${v('ψ', 'ten')}<sub><i>ij</i></sub>`,
  draw: (el) => labelled(el, L8, T(edge().psi), { cat: 'ten', cell: 8, small: true, label: (r, q) => `${subs(SROW[r])}, channel ${q}`, ...hover((r, q) => psiCalc(edge(), r, q)) }),
});
sumOp('sum2', [3, 4], 1);
node('A2', {
  card: 2, at: [3, 5], sym: `${v('<i>A</i>', 'ten')}<sup>(2)</sup><sub><i>i</i></sub>`, size: '8 × 14 · at i', cat: 'ten', mode: 'hop2', code: 'ycouple',
  title: 'Add up again: neighbours of neighbours',
  text: () => { const { two, far } = hops(S.i); return `${name(S.i)} now feels atoms two edges away: ${[...two].map(name).join(', ') || 'none'}.${far.length ? ` ${far.map(name).join(', ')} is out: too far from every neighbour.` : ''} Hover a cell to see each neighbour’s share. A share includes what that neighbour heard from its own neighbours, so their edges grow with it.`; },
  eq: () => `${v('<i>A</i>', 'ten')}<sup>(2)</sup><sub><i>i</i></sub> = Σ<sub><i>j</i></sub> ${v('ψ', 'ten')}<sub><i>ij</i></sub>`,
  draw: (el) => {
    const p = atom(), nb = nbrs(S.i);
    const lmOf = (r) => (r === 0 || r === 7 ? 'ℓ = 0' : `ℓ = 1, m = ${['−1', '0', '1'][(r - 1) % 3]}`);
    grid(el, T(p.A2), { cat: 'ten', compact: true, cell: CELL, label: (r, q) => `${subs(SROW[r])}, ${lmOf(r)}, channel ${q}`, onHover: (r, q) => {
      const parts = nb.map((x) => [x.j, x.psi[q][r]]), top = Math.max(...parts.map((z) => Math.abs(z[1]))) || 1;
      show('hop2', new Map(parts.map(([j, x]) => [j, Math.abs(x) / top])));
      info.calc(`${SROW[r]}, ${lmOf(r)}, channel ${q}: ` + parts.map(([j, x]) => `${f4(x)}<sub>${name(j)}</sub>`).join(' + ') + ` = <b>${f4(p.A2[q][r])}</b>`);
    }, onLeave: () => { show('hop2'); info.idle(); } });
  },
});
op('WG', {
  card: 2, at: [3, 6], sym: '<b>W</b><sup>G</sup>, <b>W</b><sup>B</sup>', size: '2 × 28 × (14 + 8)', learned: true, mode: 'reach', code: 'gram',
  title: 'Mix for comparing',
  text: () => `Two learned mixes of <i>A</i><sup>(2)</sup>: <i>P</i> with 14 channels for the Gram matrices (products of two), <i>Q</i> with 8 channels for the bispectrum (products of three). Step by step for ${name(S.i)}:`,
  eq: () => `<i>P</i><sub>ℓ</sub> = ${v('<i>A</i>', 'ten')}<sup>(2)</sup><sub>ℓ</sub> <b>W</b><sup>G</sup><sub>ℓ</sub>, &nbsp;<span class="w">Gram</span><sub>ℓ</sub> = <i>P</i><sub>ℓ</sub><sup>⊤</sup><i>P</i><sub>ℓ</sub>`,
  draw: (el) => { const row = h('div', 'prow', el); for (const M of [...W.WG, ...W.WB]) mat(row, M); },
  extra: (el) => {
    gramSteps(el);
    const row = h('div', 'prow top', el);
    [...W.WG, ...W.WB].forEach((M, k) => { const c = h('div', 'pcol', row); mat(c, M, { height: 150 }); h('span', 'plab', c, ['W<sup>G</sup><sub>0</sub>', 'W<sup>G</sup><sub>1</sub>', 'W<sup>B</sup><sub>0</sub>', 'W<sup>B</sup><sub>1</sub>'][k]); });
  },
});
node('x2', {
  card: 2, at: [3, 7], sym: `${v('<b>x</b>', 'inv')}<sup>(2)</sup><sub><i>i</i></sub>`, size: '28 + 2 × 105 + 16 = 254', cat: 'inv', mode: 'reach', code: 'gram',
  title: 'Layer 2 features',
  text: () => `254 numbers, built step by step below. Layer 2 is what lets neighbours of neighbours count: the last plot shows which atoms move the energy of ${name(S.i)}. Anything further away: exactly zero.`,
  eq: () => `${v('<b>x</b>', 'inv')}<sup>(2)</sup> = [${v('<i>A</i>', 'ten')}<sup>(2)</sup><sub>ℓ=0</sub>, <span class="w">Gram</span><sub>0</sub>, <span class="w">Gram</span><sub>1</sub>, <span class="w">bispectrum</span>]`,
  draw: (el) => {
    const [s0, g0, g1, bs] = atom().x2;
    stack(el, [['ℓ = 0', s0], ['Gram ℓ = 0', g0], ['Gram ℓ = 1', g1], ['bispectrum', bs]], 'inv', x2Calc);
  },
  extra: (el) => {
    gramSteps(el);
    const row = d.reach.E[S.i];
    lbl(el, `How much the energy of ${name(S.i)} changes when atom <i>k</i> moves: |∂<i>E</i><sub>${S.i + 1}</sub>/∂<b>r</b><sub><i>k</i></sub>| in eV/Å`);
    bars(el, row, { cat: 'inv', labels: row.map((_, k) => name(k)), bw: 36, height: 110 });
    h('p', 'note', el, row.map((x, k) => `${name(k)} ${x === 0 ? '<b>0</b>' : fmt(x, 2)}`).join(' · '));
  },
});

node('xin', { card: 3, at: [1, 1], stub: '<span class="from"><span class="m"><b>x</b><sup>(1)</sup> ⊕ <b>x</b><sup>(2)</sup></span> <span class="w">from</span> <span class="num sm">2</span></span>' });
op('std', {
  card: 3, at: [1, 2], sym: 'standardise', size: 'μ, σ from training', mode: 'system', code: 'whiten',
  title: 'Standardise',
  text: () => `Shift and scale each of the 406 features with numbers from training. Afterwards they sit around 0 with a spread of about 1. Line: a standard bell curve.`,
  eq: () => `${v('<i>x′</i>', 'inv')} = (${v('<i>x</i>', 'inv')} − μ) / σ`,
  draw: glyph('(<i>x</i> − μ) / σ'),
  extra: (el) => histogram(el, atom().xw, { bins: 30, xLabel: `x′ of ${name(S.i)}, 406 values`, overlay: (x) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI) }),
});
node('xw', {
  card: 3, at: [1, 3], sym: `${v('<b>x′</b>', 'inv')}<sub><i>i</i></sub>`, size: '406', cat: 'inv', mode: 'system', code: 'whiten',
  title: 'All features',
  text: () => `406 numbers: all the network knows about ${name(S.i)} and its surroundings. Hover a cell to see μ and σ at work.`,
  eq: () => `${v('<b>x′</b>', 'inv')}<sub><i>i</i></sub> ∈ ℝ<sup>406</sup>`,
  draw: (el) => {
    const p = atom(), x = [...p.x1, ...p.x2.flat()], mu = d.train.feat_mean, sd = d.train.feat_std;
    grid(el, wrap(p.xw), { cat: 'inv', compact: true, cell: CELL, ...hover((r, q) => { const k = r * WRAP + q; return `x′<sub>${k}</sub> = (${f4(x[k])} − ${f4(mu[k])}) / ${f4(sd[k])} = <b>${f4(p.xw[k])}</b>`; }) });
  },
});
dense('W1', 0, [1, 4]);
hidden('h1', 0, [1, 5]);
dense('W2', 1, [1, 6]);
hidden('h2', 1, [1, 7]);
node('alpha', {
  card: 3, at: [2, 1], cspan: 2, sym: v('α', 'chem') + '<sub><i>Z<sub>i</sub></i></sub>', size: '256 per element', cat: 'chem', mode: 'system', code: 'readout',
  title: 'Element head start',
  text: () => `256 learned numbers per element, added in the first layer. H and O start from different places.`,
  eq: () => `${v('α', 'chem')}<sub>${sym(S.i)}</sub> ∈ ℝ<sup>256</sup>`,
  draw: (el) => grid(el, wrap(d.species[sym(S.i)].alpha), { cat: 'chem', compact: true, cell: CELL, ...hover((r, q, x) => `α<sub>${sym(S.i)}</sub>[${r * WRAP + q}] = <b>${f4(x)}</b>`) }),
  extra: (el) => {
    for (const s of ['H', 'O']) { lbl(el, `α<sub>${s}</sub>`); grid(el, rows(d.species[s].alpha, 32), { cat: 'chem', compact: true, cell: 7, label: (r, c) => `index ${r * 32 + c}` }); }
    pca(el, 'alpha', 'Element biases α', [sym(S.i)]);
  },
});
dense('W3', 2, [2, 3]);
hidden('h3', 2, [2, 4]);
op('u', {
  card: 3, at: [2, 5], sym: `· ${v('<b>u</b>', 'chem')}<sub><i>Z<sub>i</sub></i></sub>`, size: '256 per element', learned: true, mode: 'system', code: 'head',
  title: 'One number out',
  text: () => `A learned vector per element turns 256 neurons into one number, times a fixed scale <i>s</i> = ${f4(d.train.energy_scale)} eV. Below: the 256 parts for ${name(S.i)}.`,
  eq: () => `<i>s</i> <b>h</b><sub><i>i</i></sub> · ${v('<b>u</b>', 'chem')}<sub><i>Z<sub>i</sub></i></sub> = <i>s</i> Σ<sub><i>k</i></sub> <i>h<sub>k</sub></i> <i>u<sub>k</sub></i>`,
  draw: (el) => grid(el, wrap(d.species[sym(S.i)].u), { cat: 'chem', compact: true, cell: CELL, ...hover((r, q, x) => `u<sub>${sym(S.i)}</sub>[${r * WRAP + q}] = <b>${f4(x)}</b>`) }),
  extra: (el) => {
    const p = atom(), u = d.species[sym(S.i)].u;
    histogram(el, p.h[2].map((x, k) => x * u[k]), { bins: 30, xLabel: 'terms hₖ·uₖ' });
    h('p', 'note', el, `Σ = ${f4(p.e_net / d.train.energy_scale)}`);
    pca(el, 'u', 'Output vectors <b>u</b>', [sym(S.i)]);
  },
});
node('Ei', {
  card: 3, at: [2, 6], sym: '<i>E<sub>i</sub></i>', size: 'eV', cat: 'inv', mode: 'system', code: 'head',
  title: 'Energy of one atom',
  text: () => `Add the element’s base energy <i>E</i><sup>0</sup> and a fixed repulsion (ZBL) that only matters when atoms nearly collide. <i>s</i> = ${fmt(d.train.energy_scale, 4)} eV is a fixed energy unit from the training data. <i>S<sub>i</sub></i> = ${fmt(atom().switch, 4)} is a switch: 1 normally, it fades the learned part to 0 when atoms nearly collide, so only ZBL is left.`,
  eq: () => `<i>E<sub>i</sub></i> = ${v('<i>E</i><sup>0</sup><sub><i>Z<sub>i</sub></i></sub>', 'chem')} + <i>s S<sub>i</sub></i> <b>h</b><sub><i>i</i></sub>·${v('<b>u</b><sub><i>Z<sub>i</sub></i></sub>', 'chem')} + <i>E</i><sup>ZBL</sup><sub><i>i</i></sub>`,
  draw: (el) => {
    const p = atom(), s = d.train.energy_scale, hu = p.e_net / s;
    const t = h('div', 'terms', el), E0 = d.species[sym(S.i)].E0;
    const row = (a, b, fn) => { const x = h('span', null, t, a), y = h('b', null, t, b); for (const q of [x, y]) calcOn(q, fn); };
    row(`E⁰<sub>${sym(S.i)}</sub>`, f4(E0), () => `learned reference energy of ${sym(S.i)} = <b>${f4(E0)}</b> eV`);
    row('learned', f4(s * p.switch * hu), () => `<i>s</i> × <i>S</i> × <b>h</b>·<b>u</b> = ${f4(s)} × ${f4(p.switch)} × ${f4(hu)} = <b>${f4(s * p.switch * hu)}</b> eV`);
    row('ZBL', fmt(p.zbl, 2), () => `fixed nuclear repulsion = <b>${fmt(p.zbl, 3)}</b> eV`);
    const tot = h('div', 'tot', t);
    for (const q of [h('span', null, tot, `E<sub>${S.i + 1}</sub>`), h('b', null, tot, f4(p.E))]) calcOn(q, () => `${f4(E0)} + ${f4(s * p.switch * hu)} + ${fmt(p.zbl, 3)} = <b>${f4(p.E)}</b> eV`);
  },
  extra: (el) => { lbl(el, '<i>E<sub>i</sub></i> of all atoms in eV'); bars(el, d.per_atom.map((q) => q.E), { cat: 'inv', labels: d.per_atom.map((_, k) => name(k)), bw: 36, height: 110 }); },
});
node('EF', {
  card: 3, at: [2, 7], sym: '<i>E</i>, <b>F</b>', size: 'eV, eV/Å', cat: 'inv', mode: 'forces', code: 'autograd',
  title: 'Energy and forces',
  text: () => { const e = d.energy; return `Add up all atom energies. Forces are minus the slope, computed exactly, so they always match. The same model on the parts alone, at the same positions: the third water is bound by ${fmt(-(e.total - e.dimer - e.third), 3)} eV, the two waters of the dimer by ${fmt(-(e.dimer - e.A - e.B), 3)} eV.`; },
  eq: () => `<i>E</i> = Σ<sub><i>i</i></sub> <i>E<sub>i</sub></i>, &nbsp;<b>F</b><sub><i>i</i></sub> = −∂<i>E</i>/∂<b>r</b><sub><i>i</i></sub>`,
  draw: (el) => calcOn(h('div', 'scalar big', el, `<b>${d.energy.total.toFixed(3)}</b> eV`), () => `Σ<sub>i</sub> <i>E<sub>i</sub></i> = ${d.per_atom.map((q) => f4(q.E)).join(' + ')} = <b>${fmt(d.energy.total, 7)}</b> eV`),
  extra: (el) => {
    const t = h('table', 'ftab', el);
    t.innerHTML = '<tr><th></th><th>F<sub>x</sub></th><th>F<sub>y</sub></th><th>F<sub>z</sub></th><th>E<sub>i</sub></th></tr>' + d.per_atom.map((p, k) => `<tr${k === S.i ? ' class="on"' : ''}><td>${name(k)}</td>${p.F.map((x) => `<td>${fmt(x, 3)}</td>`).join('')}<td>${fmt(p.E, 5)}</td></tr>`).join('');
  },
});

const LINKS = [
  ['r', 'cheb'], ['cheb', 'g'], ['g', 'cRB'], ['cRB', 'RB'], ['RB', 'film'],
  ['Z', 'We'], ['We', 'zz'], ['zz', 'mlp'], ['mlp', 'gb'], ['gb', 'film'], ['film', 'Rt'],
  ['rhat', 'Yf'], ['Yf', 'Y'], ['Y', 'prod1'],
  ['Zj', 'We2'], ['We2', 'zj'], ['zj', 'Wc'], ['Wc', 'eta'], ['eta', 'prod1', '', 'low'],
  ['Rt', 'prod1', '', 'v'], ['prod1', 'phi', '', 'v'],
  ['sum1', 'A1'], ['A1', 'cg1'], ['cg1', 'prod'], ['prod', 'inv'], ['inv', 'x1'], ['prod', 'w', '<tspan class="m">ℓ ≤ 1</tspan>, of every <tspan class="m">j</tspan>', 'v'], ['w', 'Ij'], ['Ij', 'echo'], ['echo', 'I'], ['I', 'cg2', '', 'back'], ['phim', 'cg2'],
  ['cg2', 'psi'], ['psi', 'sum2'], ['sum2', 'A2'], ['A2', 'WG'], ['WG', 'x2'],
  ['xin', 'std'], ['std', 'xw'], ['xw', 'W1'], ['W1', 'h1'], ['h1', 'W2'], ['W2', 'h2'], ['h2', 'W3', '', 'wrap'], ['W3', 'h3'], ['h3', 'u'], ['u', 'Ei'],
  ['alpha', 'W1', '<tspan class="m">+ α</tspan>', 'up'], ['Ei', 'EF', '<tspan class="m">Σ, −∂/∂r</tspan>'],
];
const CARDS = [
  [1, 'One edge', 'distance, direction and elements become numbers', ['distance', 'element pair', 'direction', 'element j']],
  [2, 'From edges to atoms', 'sum, products, and a message from the neighbours', ['layer 1 · <span>φ</span> from 1', 'message <span>j → i</span>', 'layer 2']],
  [3, 'Readout', 'from features to energy and forces', ['', '']],
];
const ORDER = Object.keys(NODES).filter((k) => !NODES[k].stub);
const PARENTS = {};
for (const [a, b] of [...LINKS, ['phi', 'sum1'], ['phi', 'phim'], ['x1', 'std'], ['x2', 'std']]) (PARENTS[b] ??= []).push(a);
function lineage(id) {
  const out = new Set(), todo = [id];
  while (todo.length) for (const p of PARENTS[todo.pop()] ?? []) if (!out.has(p)) { out.add(p); todo.push(p); }
  return out;
}
const FOCUS = {
  rad: (o) => o.cat === 'rad', ang: (o) => o.cat === 'ang', chem: (o) => o.cat === 'chem', ten: (o) => o.cat === 'ten', inv: (o) => o.cat === 'inv',
  op: (o) => o.op && !o.learned, learned: (o) => o.learned, num: (o) => !o.op,
};
const PART_IDS = { readout: ['W1', 'W2', 'W3', 'h1', 'h2', 'h3'], au: ['alpha', 'u'], film: ['mlp'], w: ['w'], emb: ['We', 'We2', 'Wc'], gram: ['WG'], crb: ['cRB'], e0: ['Ei'] };
function focus(test) {
  $('diagram').classList.toggle('focus', !!test);
  for (const o of Object.values(NODES)) o.el?.classList.toggle('hot', !!test && !o.stub && test(o));
}
const hoverFocus = (el, test) => { el.addEventListener('pointerenter', () => focus(test)); el.addEventListener('pointerleave', () => focus(null)); };

function rowHover(st, fn, leave) {
  st.blocks.forEach((g, l) => {
    g.el.addEventListener('pointerover', (ev) => {
      const t = ev.target.closest('i[data-r]');
      if (!t) return;
      const r = +t.dataset.r, c = +t.dataset.c;
      info.calc(l === 0 ? fn(0, r * WRAP + c, 0) : fn(l, c, r));
    });
    g.el.addEventListener('pointerleave', () => { leave?.(); st.clear(); info.idle(); });
  });
}

function build() {
  const dg = $('diagram');
  for (const [n, title, sub, lanes] of CARDS) {
    const card = h('section', 'acard', dg);
    card.id = `card${n}`;
    const hd = h('header', null, card, `<span class="num">${n}</span><h2>${title}</h2><small>${sub}</small>`);
    if (n === 2) h('span', 'keys', hd, '<span><span class="m"><b>x</b><sup>(1)</sup>, <b>x</b><sup>(2)</sup></span> go on to <span class="num sm">3</span></span>');
    const g = h('div', 'flow', h('div', 'fit', card));
    g.dataset.card = n;
    h('div', 'links', g).innerHTML = '<svg></svg>';
    const off = lanes.some(Boolean) ? 1 : 0;
    if (off) lanes.forEach((t, r) => { const e = h('div', 'lane', g, t); e.style.gridArea = `${r + 1} / 1`; });
    for (const id of Object.keys(NODES).filter((k) => NODES[k].card === n)) {
      const o = NODES[id];
      if (o.stub) {
        o.el = h('div', 'stub', g, o.stub);
        o.el.style.gridArea = `${o.at[0]} / ${o.at[1] + off}`;
        continue;
      }
      const el = h('div', `node c-${o.cat}${o.op ? ' op' : ''}${o.learned ? ' learned' : ''}`, g);
      el.style.gridArea = `${o.at[0]} / ${o.at[1] + off} / span ${o.span ?? 1} / span ${o.cspan ?? 1}`;
      el.dataset.id = id;
      el.tabIndex = 0;
      h('div', `nsym${o.word ? ' word' : ''}`, el, o.sym);
      o.body = h('div', 'nbody', el);
      h('div', 'nsize', el, o.size);
      el.addEventListener('click', () => select(id));
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(id); } });
      o.el = el;
    }
  }
  const tr = h('section', 'acard train', dg);
  h('header', null, tr, '<span class="num">4</span><h2>Training</h2><small>where the 300,612 numbers come from</small>');
  const cols = h('div', 'tcols', tr), st = h('div', 'stats', cols);
  for (const [b, t] of [['110.6 M', 'training structures'], ['89', 'elements'], ['6.8 h', 'on one B200 GPU, two stages'], ['23.9 meV', 'energy error per atom']]) h('div', 'stat', st, `<b>${b}</b><span>${t}</span>`);
  const dl = h('dl', 'facts', cols), dl2 = h('dl', 'facts parts', cols);
  for (const [k, x] of [
    ['data', 'OMat24 + sAlex + MPtrj: 110.6 M structures, 2.0 × 10⁹ atoms, 89 elements (DFT: PBE, PBE+U)'],
    ['stage 1', 'all data, 8 epochs, 1.93 M steps, 6.15 h on one B200'],
    ['stage 2', 'MPtrj + sAlex only, 10 epochs, 233 k steps, 0.68 h, learning rate × 0.1'],
    ['loss', 'mean absolute error of energy per atom, forces and stress'],
    ['optimiser', 'Muon for weight matrices, AdamW for the rest; warm-up, then cosine decay'],
    ['test error', '23.9 meV/atom, 66.5 meV/Å and 4.0 meV/Å³ on 208 k held-out MPtrj + sAlex structures'],
  ]) { h('dt', null, dl, k); h('dd', null, dl, x); }
  const PARTS = [['readout W, b', 235776, 'readout'], ['α, u per element', 51200, 'au'], ['FiLM network', 5776, 'film'], ['message weights w', 3360, 'w'], ['W<sub>e</sub>, W<sub>c</sub>', 2272, 'emb'], ['W<sup>G</sup>, W<sup>B</sup>', 1232, 'gram'], ['c<sup>R</sup>, c<sup>B</sup>', 896, 'crb'], ['E<sup>0</sup>', 100, 'e0']];
  for (const [k, n, key] of PARTS) {
    const dt = h('dt', null, dl2, k), dd = h('dd', null, dl2, `<span class="pbar"><i style="width:${Math.max(1, (100 * n) / PARTS[0][1]).toFixed(1)}%"></i></span><span class="pn">${n.toLocaleString('en')}</span>`);
    for (const e of [dt, dd]) { e.dataset.hl = key; hoverFocus(e, (o) => PART_IDS[key].includes(o.id)); }
  }
  let lastW = 0;
  new ResizeObserver(([en]) => { const w = Math.round(en.contentRect.width); if (w === lastW) return; lastW = w; requestAnimationFrame(() => { fit(); drawLinks(); }); }).observe(dg);
}

function fit() {
  for (const f of document.querySelectorAll('.fit')) {
    const g = f.firstElementChild;
    g.style.zoom = 1;
    const z = Math.max(0.8, Math.min(1, f.clientWidth / g.scrollWidth));
    g.style.zoom = z;
    g.dataset.z = z;
  }
}

const R0 = 10;
function path(pts) {
  let s = `M${pts[0][0]} ${pts[0][1]}`;
  for (let k = 1; k < pts.length - 1; k++) {
    const [a, b, c] = [pts[k - 1], pts[k], pts[k + 1]];
    const l1 = Math.hypot(b[0] - a[0], b[1] - a[1]), l2 = Math.hypot(c[0] - b[0], c[1] - b[1]), r = Math.min(R0, l1 / 2, l2 / 2);
    if (r < 0.5) { s += ` L${b[0]} ${b[1]}`; continue; }
    const p = [b[0] + ((a[0] - b[0]) * r) / l1, b[1] + ((a[1] - b[1]) * r) / l1], q = [b[0] + ((c[0] - b[0]) * r) / l2, b[1] + ((c[1] - b[1]) * r) / l2];
    s += ` L${p[0]} ${p[1]} Q${b[0]} ${b[1]} ${q[0]} ${q[1]}`;
  }
  return s + ` L${pts.at(-1)[0]} ${pts.at(-1)[1]}`;
}
function drawLinks() {
  for (const g of document.querySelectorAll('.flow')) {
    const z = +g.dataset.z || 1, box = g.getBoundingClientRect(), svg = g.querySelector('svg');
    const R = (el) => { const r = el.getBoundingClientRect(); return { l: (r.left - box.left) / z, r: (r.right - box.left) / z, t: (r.top - box.top) / z, b: (r.bottom - box.top) / z }; };
    svg.setAttribute('width', box.width / z); svg.setAttribute('height', box.height / z);
    let out = '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M1 1.5 L8.5 5 L1 8.5 Q3 5 1 1.5z" fill="context-stroke"/></marker></defs>';
    for (const [a, b, label, kind] of LINKS) {
      const A = NODES[a], B = NODES[b];
      if (A.card !== +g.dataset.card || B.card !== +g.dataset.card) continue;
      const ea = R(A.el), eb = R(B.el), ba = A.body ? R(A.body) : ea, bb = B.body ? R(B.body) : eb;
      const ya = (ba.t + ba.b) / 2, yb = (bb.t + bb.b) / 2, G = 5;
      const gapY = (P, Q) => {
        const inRow = (r) => Object.values(NODES).filter((o) => o.card === P.card && o.el && o.at[0] <= r && r < o.at[0] + (o.span ?? 1)).map((o) => R(o.el));
        return (Math.max(...inRow(P.at[0]).map((q) => q.b)) + Math.min(...inRow(Q.at[0]).map((q) => q.t))) / 2;
      };
      let d, lx, ly, anchor = 'middle';
      if (kind === 'v') {
        const x = Math.max(ea.l + 12, Math.min(ea.r - 12, (eb.l + eb.r) / 2));
        d = `M${x} ${ea.b + G} L${x} ${eb.t - G}`; lx = x + 8; ly = (ea.b + eb.t) / 2 + 4; anchor = 'start';
      } else if (kind === 'back') {
        const x0 = (ea.l + ea.r) / 2, x = (eb.l + eb.r) / 2, y = gapY(A, B);
        d = path([[x0, ea.b + G], [x0, y], [x, y], [x, eb.t - G]]); lx = x; ly = y - 6;
      } else if (kind === 'up') {
        const x0 = (ea.l + ea.r) / 2, x1 = (eb.l + eb.r) / 2, y = gapY(B, A) - 6;
        d = path([[x0, ea.t - G], [x0, y], [x1, y], [x1, eb.b + G]]); lx = x1 + 8; ly = (y + eb.b) / 2 + 4; anchor = 'start';
      } else if (kind === 'wrap') {
        const x0 = (ea.l + ea.r) / 2, x1 = (eb.l + eb.r) / 2, y = gapY(A, B) + 6;
        d = path([[x0, ea.b + G], [x0, y], [x1, y], [x1, eb.t - G]]); lx = x1; ly = y - 6;
      } else if (kind === 'low') {
        const xv = Math.min(eb.l, R(NODES.phi.el).l) - 16, y = yb + 12;
        d = path([[ea.r + G, ya], [xv, ya], [xv, y], [eb.l - G, y]]); lx = xv; ly = ya - 6;
      } else if (kind === 'upr') {
        const x = (eb.l + eb.r) / 2;
        d = path([[ea.r + G, ya], [x, ya], [x, eb.b + G]]); lx = x + 8; ly = (ya + eb.b) / 2 + 4; anchor = 'start';
      } else {
        const x1 = ea.r + G, x2 = eb.l - G, flat = Math.abs(ya - yb) < 8, xm = Math.max(x1 + 10, x2 - 18), ym = (ya + yb) / 2;
        d = flat ? `M${x1} ${ym} L${x2} ${ym}` : path([[x1, ya], [xm, ya], [xm, yb], [x2, yb]]);
        lx = (x1 + x2) / 2; ly = Math.min(ya, yb) - 6;
      }
      const on = S.node && (b === S.node || a === S.node) ? ' on' : S.anc?.has(a) && (S.anc.has(b) || b === S.node) ? ' anc' : '';
      out += `<path class="ln${on}" d="${d}"${on ? ' pathLength="1"' : ''} marker-end="url(#ah)"/>`;
      if (label) out += `<text x="${lx}" y="${ly}" text-anchor="${anchor}">${label}</text>`;
    }
    svg.innerHTML = out;
  }
}

function select(id, keep) {
  const o = NODES[id];
  S.node = id;
  history.replaceState(null, '', '#' + id);
  S.anc = lineage(id);
  S.redrawY = null;
  showInv(false);
  document.querySelectorAll('.node').forEach((n) => { n.classList.toggle('on', n.dataset.id === id); n.classList.toggle('anc', S.anc.has(n.dataset.id)); });
  const p = $('detail');
  p.replaceChildren();
  const kind = o.op ? (o.learned ? 'learned' : 'fixed') : 'array';
  h('div', 'dkind', p, `<span class="num sm">${o.card}</span><span class="tag ${kind}">${kind === 'array' ? 'numbers' : kind === 'learned' ? 'learned weights' : 'fixed step'}</span>${o.code ? `<a class="code" href="${CODE}${d.lines[o.code]}" target="_blank" rel="noopener" title="Open this step in the source">model.py:${d.lines[o.code]} ↗</a>` : ''}`);
  h('h3', 'dtitle', p, o.title);
  h('p', null, p, o.text());
  h('div', 'eq', p, o.eq());
  h('div', 'calc idle', p).id = 'calc';
  info.idle();
  if (o.extra) o.extra(h('div', 'extra', p));
  show(o.mode);
  drawLinks();
}

function render() {
  for (const o of Object.values(NODES).filter((q) => !q.stub)) { o.body.replaceChildren(); o.draw(o.body); }
  fit();
  select(S.node ?? ORDER[0], true);
}

function choose(k) {
  if (k < 0 || k === S.i) return;
  if (nbrs(S.i).some((e) => e.j === k)) S.j = k;
  else { S.i = k; S.j = nbrs(k)[0].j; fitBall(); }
  render();
}

$('hints').innerHTML = '<span><b>Click</b> a block</span><span><b>Hover</b> a cell</span><span><b>Click</b> an atom in the 3D view</span>';
$('legend').innerHTML = `<span class="sc" data-hl="num">−<i></i>+</span><span class="c-rad" data-hl="rad"><i></i>distance</span><span class="c-ang" data-hl="ang"><i></i>direction</span><span class="c-chem" data-hl="chem"><i></i>element</span><span class="c-ten" data-hl="ten"><i></i>combined</span><span class="c-inv" data-hl="inv"><i></i>invariant</span><span class="k" data-hl="op"><i class="k-op"></i>fixed step</span><span class="k" data-hl="learned"><i class="k-learned"></i>learned weights</span>`;
for (const e of $('legend').children) hoverFocus(e, FOCUS[e.dataset.hl]);
if (NODES[location.hash.slice(1)] && !NODES[location.hash.slice(1)].stub) S.node = location.hash.slice(1);
build();
render();
drawLinks();

try {
  viewer = createViewer($('viewer'), { controls: false });
  viewer.setFrames([{ numbers: d.atoms.symbols.map((s) => d.species[s].Z), positions: Float64Array.from(d.atoms.positions.flat()) }]);
  viewer.setStyle?.('ball-stick');
  viewer.onPick?.(choose);
  viewer.onView?.(labels);
  show();
  fitBall();
} catch {
  $('vnote').textContent = 'The 3D view needs WebGL2.';
}
