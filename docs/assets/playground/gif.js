// An animated GIF of a viewer film ({count, fps, cs(i): delay in 1/100 s, shot(i): canvas}), looping, transparent.
const tick = () => new Promise((r) => setTimeout(r));
const pixels = (c) => c.getContext('2d').getImageData(0, 0, c.width, c.height).data;

// median cut of a 6-bit-per-channel histogram into at most `most` colours
function palette(hist, most) {
  const boxes = [[...hist.keys()].filter((k) => hist[k])], ch = (k, c) => (k >> (12 - 6 * c)) & 63;
  const spread = (b) => [0, 1, 2].map((c) => { let lo = 63, hi = 0; for (const k of b) { lo = Math.min(lo, ch(k, c)); hi = Math.max(hi, ch(k, c)); } return hi - lo; });
  const rank = (b) => (b.length > 1 ? Math.max(...spread(b)) * Math.sqrt(b.reduce((n, k) => n + hist[k], 0)) : 0);
  const ranks = [rank(boxes[0])];
  while (boxes.length < most) {
    const i = ranks.indexOf(Math.max(...ranks));
    if (!ranks[i]) break;
    const b = boxes[i], s = spread(b), c = s.indexOf(Math.max(...s));
    b.sort((x, y) => ch(x, c) - ch(y, c));
    let half = b.reduce((n, k) => n + hist[k], 0) / 2, m = 0;
    while (m < b.length - 1 && half > 0) half -= hist[b[m++]];
    const rest = b.splice(Math.max(1, m));
    boxes.push(rest); ranks[i] = rank(b); ranks.push(rank(rest));
  }
  return boxes.map((b) => {
    let n = 0; const sum = [0, 0, 0];
    for (const k of b) { n += hist[k]; for (let c = 0; c < 3; c++) sum[c] += ch(k, c) * hist[k]; }
    return sum.map((v) => Math.round((v / (n || 1)) * 255 / 63));
  });
}

// GIF's LZW of 8-bit indices, in sub-blocks
function lzw(px) {
  const out = [8], dict = new Uint16Array(4096 * 256), block = [];
  let size = 9, next = 258, bits = 0, n = 0;
  const flush = () => { if (block.length) out.push(block.length, ...block); block.length = 0; };
  const emit = (code) => {
    bits |= code << n; n += size;
    for (; n >= 8; n -= 8, bits >>>= 8) { block.push(bits & 255); if (block.length === 255) flush(); }
  };
  emit(256);
  let prefix = px[0];
  for (let i = 1; i < px.length; i++) {
    const k = px[i], key = (prefix << 8) | k;
    if (dict[key]) { prefix = dict[key]; continue; }
    emit(prefix);
    if (next < 4096) { dict[key] = next++; if (next > 1 << size && size < 12) size++; }
    else { emit(256); dict.fill(0); size = 9; next = 258; }
    prefix = k;
  }
  emit(prefix); emit(257);
  if (n) block.push(bits & 255);
  flush(); out.push(0);
  return new Uint8Array(out);
}

export async function gif(film) {
  // one palette for all frames (no flicker), from a dozen of them
  const hist = new Uint32Array(1 << 18), key = (d, i) => ((d[i] >> 2) << 12) | ((d[i + 1] >> 2) << 6) | (d[i + 2] >> 2);
  let w, h;
  for (let s = 0; s < Math.min(12, film.count); s++) {
    const c = film.shot(Math.floor(s * film.count / Math.min(12, film.count))), d = pixels(c);
    w = c.width; h = c.height;
    for (let i = 0; i < d.length; i += 4) if (d[i + 3] >= 128) hist[key(d, i)]++;
    await tick();
  }
  const pal = palette(hist, 255), near = new Uint8Array(1 << 18);     // index 0 is transparent
  const index = (k) => {
    let best = 0, dist = 1e9;
    pal.forEach(([r, g, b], j) => { const e = (r - (k >> 12) * 4) ** 2 + (g - ((k >> 6) & 63) * 4) ** 2 + (b - (k & 63) * 4) ** 2; if (e < dist) { dist = e; best = j + 1; } });
    return best;
  };
  const le = (v) => [v & 255, v >> 8], table = new Uint8Array(768);
  table.set(pal.flat(), 3);
  const parts = [new Uint8Array([...'GIF89a'].map((c) => c.charCodeAt(0))), new Uint8Array([...le(w), ...le(h), 0xf7, 0, 0]), table,
    new Uint8Array([0x21, 0xff, 11, ...[...'NETSCAPE2.0'].map((c) => c.charCodeAt(0)), 3, 1, 0, 0, 0])];
  for (let f = 0; f < film.count; f++) {
    const d = pixels(film.shot(f)), px = new Uint8Array(w * h);
    for (let i = 0, p = 0; p < px.length; i += 4, p++) if (d[i + 3] >= 128) { const k = key(d, i); px[p] = near[k] || (near[k] = index(k)); }
    // disposal 2: each frame is cleared before the next, so nothing shows through the transparent pixels
    parts.push(new Uint8Array([0x21, 0xf9, 4, 0x09, ...le(film.cs(f)), 0, 0, 0x2c, 0, 0, 0, 0, ...le(w), ...le(h), 0]), lzw(px));
    await tick();
  }
  parts.push(new Uint8Array([0x3b]));
  return new Blob(parts, { type: 'image/gif' });
}
