// Volumetric fusion of splat depth maps into a watertight signed-distance grid, plus surface extraction.

export function makeGrid(lo, hi, res) {
  const ext = [0, 1, 2].map((a) => hi[a] - lo[a]), cell = Math.max(...ext) / res, dims = ext.map((e) => Math.ceil(e / cell) + 5), o = lo.map((v) => v - 2 * cell);
  const n = dims[0] * dims[1] * dims[2];
  return { dims, o, cell, d: new Float32Array(n), w: new Float32Array(n) };
}
/** Fuse one depth render { w, h, depth, trans } taken from cam. free = weight of empty-space votes from half-transparent pixels, which would otherwise punch holes in thin walls. */
export function integrate(g, cam, view, { trunc = 3, free = 1 } = {}) {
  const [nx, ny, nz] = g.dims, { R, t, f } = cam, { w, h, depth, trans } = view, tr = trunc * g.cell, c = g.cell;
  for (let k = 0; k < nz; k++) { const Z = g.o[2] + (k + 0.5) * c; for (let j = 0; j < ny; j++) {
    const Y = g.o[1] + (j + 0.5) * c, X0 = g.o[0] + 0.5 * c;
    let x = R[0] * X0 + R[1] * Y + R[2] * Z + t[0], y = R[3] * X0 + R[4] * Y + R[5] * Z + t[1], z = R[6] * X0 + R[7] * Y + R[8] * Z + t[2], q = (k * ny + j) * nx;
    for (let i = 0; i < nx; i++, q++, x += R[0] * c, y += R[3] * c, z += R[6] * c) {
      if (z < 0.02) continue; const u = (f * x / z + w / 2) | 0, v = (f * y / z + h / 2) | 0; if (u < 1 || v < 1 || u >= w - 1 || v >= h - 1) continue;
      const p = v * w + u, dp = depth[p]; let s, a = 1;
      if (dp <= 0 || trans[p] > 0.5) { s = 1; a = free + (1 - free) * Math.max(0, trans[p] * 2 - 1); } else { s = (dp - z) / tr; if (s < -1) continue; if (s > 1) s = 1; }
      const wo = g.w[q], wn = wo + a; if (wn <= 0) continue; g.d[q] = (g.d[q] * wo + s * a) / wn; g.w[q] = wn;
    }
  } }
}
/** Seal unseen space as solid, close the border, keep the large solids only. */
export function finishGrid(g, { minPart = 0.02, smooth = 1, bias = 0 } = {}) {
  const [nx, ny, nz] = g.dims, n = nx * ny * nz, sx = 1, sy = nx, sz = nx * ny;
  for (let q = 0; q < n; q++) g.d[q] = g.w[q] === 0 ? -1 : g.d[q] - bias;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (i < 2 || j < 2 || k < 2 || i >= nx - 2 || j >= ny - 2 || k >= nz - 2) g.d[(k * ny + j) * nx + i] = 1;
  for (let it = 0; it < smooth; it++) { const o = g.d.slice(); for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) { const q = (k * ny + j) * nx + i; if (Math.abs(o[q]) >= 1 && o[q - 1] === o[q] && o[q + 1] === o[q]) continue; g.d[q] = 0.4 * o[q] + 0.1 * (o[q - sx] + o[q + sx] + o[q - sy] + o[q + sy] + o[q - sz] + o[q + sz]); } }
  const label = (inside) => { // 6-connected components
    const lab = new Int32Array(n), size = [0], st = new Int32Array(n); let id = 0;
    for (let s = 0; s < n; s++) { if (lab[s] || (g.d[s] < 0) !== inside) continue; id++; let top = 0, c = 0; st[top++] = s; lab[s] = id;
      while (top) { const q = st[--top]; c++; const i = q % nx, j = ((q / nx) | 0) % ny, k = (q / sz) | 0; const go = (p) => { if (!lab[p] && (g.d[p] < 0) === inside) { lab[p] = id; st[top++] = p; } }; if (i) go(q - 1); if (i < nx - 1) go(q + 1); if (j) go(q - sy); if (j < ny - 1) go(q + sy); if (k) go(q - sz); if (k < nz - 1) go(q + sz); }
      size.push(c); }
    return { lab, size };
  };
  const A = label(true), mx = Math.max(...A.size, 1); if (mx <= 1) throw new Error('No solid surface found. The splat may be too sparse or too transparent to mesh.');
  for (let q = 0; q < n; q++) if (A.lab[q] && A.size[A.lab[q]] < mx * minPart) g.d[q] = 1;
  const B = label(false), out = B.lab[0]; for (let q = 0; q < n; q++) if (B.lab[q] && B.lab[q] !== out) g.d[q] = -1; // fill internal cavities
  return g;
}
export function sample(g, x, y, z) {
  const [nx, ny, nz] = g.dims; x = (x - g.o[0]) / g.cell - 0.5; y = (y - g.o[1]) / g.cell - 0.5; z = (z - g.o[2]) / g.cell - 0.5;
  if (!(x >= 0 && y >= 0 && z >= 0 && x < nx - 1 && y < ny - 1 && z < nz - 1)) return 1;
  const i = x | 0, j = y | 0, k = z | 0, a = x - i, b = y - j, c = z - k, d = g.d, q = (k * ny + j) * nx + i, r = q + nx * ny;
  return (1 - c) * ((1 - b) * ((1 - a) * d[q] + a * d[q + 1]) + b * ((1 - a) * d[q + nx] + a * d[q + nx + 1])) + c * ((1 - b) * ((1 - a) * d[r] + a * d[r + 1]) + b * ((1 - a) * d[r + nx] + a * d[r + nx + 1]));
}
export function gradient(g, x, y, z, h = g.cell) {
  const a = sample(g, x + h, y, z) - sample(g, x - h, y, z), b = sample(g, x, y + h, z) - sample(g, x, y - h, z), c = sample(g, x, y, z + h) - sample(g, x, y, z - h), l = Math.hypot(a, b, c);
  return l > 1e-9 ? [a / l, b / l, c / l] : [0, 0, 0];
}
/** Naive surface nets with vertices snapped to the iso-surface. Counter-clockwise triangles seen from outside. */
export function surfaceNets(g) {
  const [nx, ny, nz] = g.dims, d = g.d, vid = new Int32Array(nx * ny * nz).fill(-1), pos = [], idx = [], Y = nx, Z = nx * ny;
  const E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]], off = [0, 1, Y, Y + 1, Z, Z + 1, Z + Y, Z + Y + 1];
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const q = (k * ny + j) * nx + i; let m = 0; for (let c = 0; c < 8; c++) if (d[q + off[c]] < 0) m |= 1 << c; if (m === 0 || m === 255) continue;
    let x = 0, y = 0, z = 0, n = 0;
    for (const [a, b] of E) { if (((m >> a) & 1) === ((m >> b) & 1)) continue; const u = d[q + off[a]], v = d[q + off[b]], t = u / (u - v); x += (a & 1) + t * ((b & 1) - (a & 1)); y += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1)); z += (a >> 2) + t * ((b >> 2) - (a >> 2)); n++; }
    vid[q] = pos.length / 3; const p = [g.o[0] + (i + 0.5 + x / n) * g.cell, g.o[1] + (j + 0.5 + y / n) * g.cell, g.o[2] + (k + 0.5 + z / n) * g.cell]; pos.push(p[0], p[1], p[2]);
  }
  for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const q = (k * ny + j) * nx + i, s = d[q] < 0;
    const quad = (a, b, c, e, flip) => { const [A, B, C, D] = [vid[a], vid[b], vid[c], vid[e]]; if (A < 0 || B < 0 || C < 0 || D < 0) return; if (flip) idx.push(A, C, B, A, D, C); else idx.push(A, B, C, A, C, D); };
    if (s !== d[q + 1] < 0) quad(q - Y - Z, q - Z, q, q - Y, !s);
    if (s !== d[q + Y] < 0) quad(q - 1 - Z, q - 1, q, q - Z, !s);
    if (s !== d[q + Z] < 0) quad(q - 1 - Y, q - Y, q, q - 1, !s);
  }
  return { pos: Float32Array.from(pos), idx: Uint32Array.from(idx) };
}
