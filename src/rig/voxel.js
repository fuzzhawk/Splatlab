// Solid voxel model used by every rig mode: depth field, geodesic distances and medial paths.
export function voxelise(pos, idx, res = 96) {
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < pos.length; i++) { const a = i % 3; if (pos[i] < lo[a]) lo[a] = pos[i]; if (pos[i] > hi[a]) hi[a] = pos[i]; }
  const cell = Math.max(...hi.map((v, a) => v - lo[a])) / res, dims = hi.map((v, a) => Math.ceil((v - lo[a]) / cell) + 4), o = lo.map((v) => v - 2 * cell), [nx, ny, nz] = dims, n = nx * ny * nz, st = [1, nx, nx * ny];
  const votes = new Uint8Array(n), surf = new Uint8Array(n);
  for (let ax = 0; ax < 3; ax++) { // parity fill along each axis, then majority vote: tolerant of small holes
    const b = (ax + 1) % 3, c = (ax + 2) % 3, hits = new Map();
    for (let t = 0; t < idx.length; t += 3) {
      const A = idx[t] * 3, B = idx[t + 1] * 3, C = idx[t + 2] * 3, g = (p, k) => (pos[p + k] - o[k]) / cell - 0.5, x0 = g(A, b) + 1.37e-4, y0 = g(A, c) + 2.11e-4, x1 = g(B, b) + 1.37e-4, y1 = g(B, c) + 2.11e-4, x2 = g(C, b) + 1.37e-4, y2 = g(C, c) + 2.11e-4, z0 = g(A, ax), z1 = g(B, ax), z2 = g(C, ax);
      const D = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
      if (Math.abs(D) > 1e-12) for (let y = Math.ceil(Math.min(y0, y1, y2)); y <= Math.max(y0, y1, y2); y++) for (let x = Math.ceil(Math.min(x0, x1, x2)); x <= Math.max(x0, x1, x2); x++) {
        const u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / D, v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / D; if (u < 0 || v < 0 || u + v > 1) continue;
        const z = z0 + u * (z1 - z0) + v * (z2 - z0), k = x * st[b] + y * st[c]; let l = hits.get(k); if (!l) hits.set(k, l = []); l.push(z); const q = k + Math.round(z) * st[ax]; if (q >= 0 && q < n) surf[q] = 1;
      }
    }
    for (const [k, l] of hits) { l.sort((p, q) => p - q); for (let i = 0; i + 1 < l.length; i += 2) for (let z = Math.ceil(l[i]); z <= l[i + 1]; z++) votes[k + z * st[ax]]++; }
  }
  for (let i = 0; i < pos.length; i += 3) { const q = [0, 1, 2].map((a) => Math.floor((pos[i + a] - o[a]) / cell)); surf[q[0] + q[1] * st[1] + q[2] * st[2]] = 1; }
  const solid = new Uint8Array(n); for (let q = 0; q < n; q++) solid[q] = votes[q] >= 2 || surf[q] ? 1 : 0;
  const V = { dims, o, cell, st, solid, lo, hi }; V.depth = depthField(V); return V;
}
const NB = []; for (let z = -1; z <= 1; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) if (x || y || z) NB.push([x, y, z, Math.hypot(x, y, z)]);
function depthField(V) { // chamfer distance to empty space, in cells
  const { dims: [nx, ny, nz], solid } = V, n = solid.length, d = new Float32Array(n); for (let q = 0; q < n; q++) d[q] = solid[q] ? 1e9 : 0;
  const run = (s) => { const nb = NB.filter(([x, y, z]) => (z * 9 + y * 3 + x) * s < 0).map(([x, y, z, l]) => [x + y * nx + z * nx * ny, l]); const it = (i, j, k) => { const q = (k * ny + j) * nx + i; if (!d[q]) return; for (const [o, l] of nb) { const v = d[q + o] + l; if (v < d[q]) d[q] = v; } };
    if (s > 0) { for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) it(i, j, k); } else for (let k = nz - 2; k > 0; k--) for (let j = ny - 2; j > 0; j--) for (let i = nx - 2; i > 0; i--) it(i, j, k); };
  run(1); run(-1); for (let q = 0; q < n; q++) if (d[q] > 1e8) d[q] = 0; return d;
}
export const centreOf = (V, q) => { const [nx, ny] = V.dims; return [V.o[0] + (q % nx + 0.5) * V.cell, V.o[1] + (((q / nx) | 0) % ny + 0.5) * V.cell, V.o[2] + (((q / (nx * ny)) | 0) + 0.5) * V.cell]; };
export function voxelAt(V, p) { const c = [0, 1, 2].map((a) => Math.max(1, Math.min(V.dims[a] - 2, Math.floor((p[a] - V.o[a]) / V.cell)))); return c[0] + c[1] * V.st[1] + c[2] * V.st[2]; }
/** Nearest solid voxel to a point (searches outward in shells). */
export function nearestSolid(V, p, maxR = 40) {
  const q0 = voxelAt(V, p); if (V.solid[q0]) return q0; const [nx, ny, nz] = V.dims, i0 = q0 % nx, j0 = ((q0 / nx) | 0) % ny, k0 = (q0 / (nx * ny)) | 0;
  for (let r = 1; r < maxR; r++) { let b = -1, bd = 1e9; for (let z = -r; z <= r; z++) for (let y = -r; y <= r; y++) for (let x = -r; x <= r; x++) { if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) !== r) continue; const i = i0 + x, j = j0 + y, k = k0 + z; if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) continue; const q = i + j * nx + k * nx * ny; if (V.solid[q]) { const d = x * x + y * y + z * z; if (d < bd) { bd = d; b = q; } } } if (b >= 0) return b; }
  let b = -1, bd = 1e18; for (let q = 0; q < V.solid.length; q++) if (V.solid[q]) { const c = centreOf(V, q), d = (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2; if (d < bd) { bd = d; b = q; } } return b;
}
/** Slide a surface point inwards to the middle of the limb it touches. */
export function toCentre(V, p, reach = 1.6) {
  let q = nearestSolid(V, p); const start = centreOf(V, q); const lim = () => Math.max(3, reach * V.depth[q]) * V.cell;
  for (let it = 0; it < 80; it++) { let b = q; for (const [x, y, z] of NB) { const r = q + x + y * V.st[1] + z * V.st[2]; if (V.depth[r] > V.depth[b] + 1e-6) b = r; } if (b === q) break; const c = centreOf(V, b); if (Math.hypot(c[0] - start[0], c[1] - start[1], c[2] - start[2]) > lim()) break; q = b; }
  return centreOf(V, q);
}
/** Dijkstra through solid voxels. cost(q) multiplies the step length. */
export function flood(V, sources, { cost = null, max = Infinity, allowed = null } = {}) {
  const n = V.solid.length, dist = new Float32Array(n).fill(Infinity), prev = new Int32Array(n).fill(-1), hq = [], hd = [];
  const push = (q, d) => { let i = hq.length; hq.push(q); hd.push(d); while (i) { const p = (i - 1) >> 1; if (hd[p] <= d) break; hq[i] = hq[p]; hd[i] = hd[p]; i = p; } hq[i] = q; hd[i] = d; };
  const pop = () => { const q = hq[0], d = hd[0], lq = hq.pop(), ld = hd.pop(), m = hq.length; if (m) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= m) break; if (c + 1 < m && hd[c + 1] < hd[c]) c++; if (hd[c] >= ld) break; hq[i] = hq[c]; hd[i] = hd[c]; i = c; } hq[i] = lq; hd[i] = ld; } return [q, d]; };
  for (const q of sources) if (V.solid[q]) { dist[q] = 0; push(q, 0); }
  const nb = NB.map(([x, y, z, l]) => [x + y * V.st[1] + z * V.st[2], l * V.cell]);
  while (hq.length) { const [q, d] = pop(); if (d > dist[q] || d > max) continue; for (const [o, l] of nb) { const r = q + o; if (!V.solid[r] || (allowed && !allowed(r))) continue; const e = Math.fround(d + l * (cost ? cost(r) : 1)); if (e < dist[r]) { dist[r] = e; prev[r] = q; push(r, e); } } }
  return { dist, prev };
}
/** Cost that keeps paths in the middle of the volume. */
export const medial = (V) => (q) => 1 + 30 / (V.depth[q] ** 2);
export function trace(prev, q) { const p = [q]; while (prev[q] >= 0) { q = prev[q]; p.push(q); } return p; }
/** Smooth + arc-length parameterise a voxel path. */
export function polyline(V, path, iters = 6) {
  let P = path.map((q) => centreOf(V, q)); for (let i = 0; i < iters; i++) P = P.map((p, k) => (k && k < P.length - 1 ? p.map((v, a) => 0.25 * P[k - 1][a] + 0.5 * v + 0.25 * P[k + 1][a]) : p));
  const s = [0]; for (let i = 1; i < P.length; i++) s.push(s[i - 1] + Math.hypot(...P[i].map((v, a) => v - P[i - 1][a])));
  return { P, s, length: s[s.length - 1], at(d) { if (P.length < 2) return P[0]; d = Math.max(0, Math.min(this.length, d)); let i = 1; while (i < s.length - 1 && s[i] < d) i++; const t = (d - s[i - 1]) / (s[i] - s[i - 1] || 1); return P[i - 1].map((v, a) => v + t * (P[i][a] - v)); } };
}
