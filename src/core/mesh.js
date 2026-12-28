// Splat -> textured mesh: fuse depth, extract, decimate, unwrap, then bake colour, normals, occlusion and height.
import { MeshoptSimplifier, MeshoptTangents } from 'meshoptimizer';
import { covariances, orbitCameras, renderSplats } from './raster.js';
import { finishGrid, gradient, integrate, makeGrid, sample, surfaceNets } from './tsdf.js';
import { bilinear } from './images.js';
import { sigmoid } from './splat.js';

export function splatBounds(s, pad = 0.02) {
  const ax = [[], [], []]; for (let i = 0; i < s.n; i++) if (sigmoid(s.opacity[i]) > 0.15) for (let a = 0; a < 3; a++) ax[a].push(s.pos[3 * i + a]);
  if (ax[0].length < 20) throw new Error('Not enough solid splats to make a mesh.');
  const lo = [], hi = []; for (const v of ax) { v.sort((p, q) => p - q); lo.push(v[Math.floor(v.length * 0.001)]); hi.push(v[Math.min(v.length - 1, Math.floor(v.length * 0.999))]); }
  const m = Math.max(...hi.map((v, a) => v - lo[a])) * pad; return { lo: lo.map((v) => v - m), hi: hi.map((v) => v + m) };
}
export function vertexNormals(pos, idx) {
  const n = new Float32Array(pos.length);
  for (let t = 0; t < idx.length; t += 3) {
    const [a, b, c] = [idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3], ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const i of [a, b, c]) { n[i] += x; n[i + 1] += y; n[i + 2] += z; }
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}
/** Taubin smoothing: removes ripple without shrinking the shape. */
export function taubin(pos, idx, iters) {
  const n = pos.length / 3, cnt = new Float32Array(n), acc = new Float32Array(pos.length);
  for (let it = 0; it < iters * 2; it++) {
    cnt.fill(0); acc.fill(0);
    for (let t = 0; t < idx.length; t += 3) for (let e = 0; e < 3; e++) { const a = idx[t + e], b = idx[t + (e + 1) % 3]; cnt[a]++; cnt[b]++; for (let k = 0; k < 3; k++) { acc[3 * a + k] += pos[3 * b + k]; acc[3 * b + k] += pos[3 * a + k]; } }
    const l = it % 2 ? -0.53 : 0.5; for (let i = 0; i < n; i++) if (cnt[i]) for (let k = 0; k < 3; k++) pos[3 * i + k] += l * (acc[3 * i + k] / cnt[i] - pos[3 * i + k]);
  }
}

/** Fuse the splat into a TSDF grid. cams: [{R, t, f, w, h}] (the capture cameras) or null for a virtual orbit. */
export function fuse(s, cams, { res = 160, depthSize = 360, maxViews = 72, smooth = 1, onProgress = () => {} } = {}) {
  const { lo, hi } = splatBounds(s), c = lo.map((v, a) => (v + hi[a]) / 2), rad = Math.hypot(...hi.map((v, a) => (v - lo[a]) / 2));
  let V;
  if (cams?.length >= 8) { const st = Math.max(1, cams.length / maxViews); V = []; for (let i = 0; i < cams.length && V.length < maxViews; i += st) { const k = cams[Math.floor(i)], q = depthSize / Math.max(k.w, k.h); V.push({ R: k.R, t: k.t, f: k.f * q, w: Math.round(k.w * q), h: Math.round(k.h * q) }); } }
  else V = orbitCameras(c, rad, 64, { size: depthSize });
  // Band, vote weight and bias were chosen on a real scan: least missing silhouette for least added.
  const g = makeGrid(lo, hi, res), io = { trunc: Math.max(3, res / 40), free: 0.2 }, cov = covariances(s), views = [];
  V.forEach((cam, i) => { const v = renderSplats(s, cam, { cov }); integrate(g, cam, v, io); views.push({ cam, ...v }); onProgress('Fusing surface', (i + 1) / V.length); });
  finishGrid(g, { smooth, bias: 0.1 });
  return { grid: g, views, lo, hi };
}

let XA = null;
/** Decimate + unwrap. Returns { pos, nrm, uv, tan, idx }. */
export async function unwrap(pos, idx, { faces = 15000, texSize = 2048, xatlasOptions, onProgress = () => {} } = {}) {
  await MeshoptSimplifier.ready; await MeshoptTangents.ready;
  if (idx.length / 3 > faces) { onProgress('Reducing polygons', 0); [idx] = MeshoptSimplifier.simplify(idx, pos, 3, faces * 3, 1, []); }
  const [remap, n] = MeshoptSimplifier.compactMesh(idx), p = new Float32Array(n * 3); // compactMesh rewrites idx in place
  for (let i = 0; i < remap.length; i++) if (remap[i] < n) p.set(pos.subarray(3 * i, 3 * i + 3), 3 * remap[i]);
  const nrm0 = vertexNormals(p, idx);
  onProgress('Unwrapping UVs', 0);
  if (!XA) { const { default: create } = await import('xatlas-wasm'); XA = await create(xatlasOptions); }
  // Charting cost grows much faster than triangle count, so chart spatial chunks and pack them together.
  const at = XA.createAtlas(), chunks = splitMesh(p, idx, 4000); for (const c of chunks) { const take = (q) => { const o = new Float32Array(c.ids.length * 3); c.ids.forEach((v, i) => { o[3 * i] = q[3 * v]; o[3 * i + 1] = q[3 * v + 1]; o[3 * i + 2] = q[3 * v + 2]; }); return o; }, err = at.addMesh({ positions: take(p), normals: take(nrm0), indices: c.idx }); if (err) throw new Error('Unwrap failed: ' + XA.addMeshErrorString(err)); }
  at.generate({ maxCost: 4, maxIterations: 2 }, { resolution: texSize, padding: Math.max(2, texSize >> 9), bilinear: true, blockAlign: true, bruteForce: false });
  const ms = chunks.map((_, i) => at.getMesh(i)), S = Math.max(at.width, at.height), nv = ms.reduce((n, m) => n + m.vertices.length, 0), o = { pos: new Float32Array(nv * 3), nrm: new Float32Array(nv * 3), uv: new Float32Array(nv * 2), idx: new Uint32Array(ms.reduce((n, m) => n + m.indices.length, 0)), src: new Uint32Array(nv) }; let i = 0, e = 0;
  ms.forEach((m, k) => { for (let t = 0; t < m.indices.length; t++) o.idx[e++] = m.indices[t] + i; for (const v of m.vertices) { const q = chunks[k].ids[v.xref]; o.src[i] = q; o.pos.set(p.subarray(3 * q, 3 * q + 3), 3 * i); o.nrm.set(nrm0.subarray(3 * q, 3 * q + 3), 3 * i); o.uv[2 * i] = v.uv[0] / S; o.uv[2 * i + 1] = v.uv[1] / S; i++; } });
  at.destroy();
  makeTangents(o);
  return o;
}
/** Cut a mesh into compact pieces of at most n triangles. ids = original vertex numbers. */
function splitMesh(pos, idx, n) {
  const nt = idx.length / 3, c = new Float32Array(nt * 3); for (let t = 0; t < nt; t++) for (let a = 0; a < 3; a++) c[3 * t + a] = pos[3 * idx[3 * t] + a] + pos[3 * idx[3 * t + 1] + a] + pos[3 * idx[3 * t + 2] + a];
  const out = [], go = (ts) => {
    if (ts.length > n) { let ax = 0, w = -1; for (let a = 0; a < 3; a++) { let l = Infinity, h = -Infinity; for (const t of ts) { const v = c[3 * t + a]; if (v < l) l = v; if (v > h) h = v; } if (h - l > w) { w = h - l; ax = a; } } ts.sort((x, y) => c[3 * x + ax] - c[3 * y + ax]); const m = ts.length >> 1; go(ts.slice(0, m)); go(ts.slice(m)); return; }
    const at = new Map(), ids = [], tri = new Uint32Array(ts.length * 3); ts.forEach((t, k) => { for (let a = 0; a < 3; a++) { const v = idx[3 * t + a]; let q = at.get(v); if (q === undefined) { q = ids.length; at.set(v, q); ids.push(v); } tri[3 * k + a] = q; } }); out.push({ ids, idx: tri });
  }; go(Uint32Array.from({ length: nt }, (_, t) => t)); return out;
}
/** Per-vertex tangents in glTF convention (xyz + handedness), averaged from triangle UV gradients. */
export function makeTangents(o) {
  const nv = o.pos.length / 3, T = new Float32Array(nv * 3), B = new Float32Array(nv * 3), { pos, uv, idx, nrm } = o;
  for (let t = 0; t < idx.length; t += 3) {
    const [a, b, c] = [idx[t], idx[t + 1], idx[t + 2]], u1 = uv[2 * b] - uv[2 * a], v1 = uv[2 * b + 1] - uv[2 * a + 1], u2 = uv[2 * c] - uv[2 * a], v2 = uv[2 * c + 1] - uv[2 * a + 1], det = u1 * v2 - u2 * v1; if (Math.abs(det) < 1e-16) continue; const s = Math.sign(det);
    for (let k = 0; k < 3; k++) { const e1 = pos[3 * b + k] - pos[3 * a + k], e2 = pos[3 * c + k] - pos[3 * a + k], tx = s * (e1 * v2 - e2 * v1), bx = s * (e2 * u1 - e1 * u2); for (const i of [a, b, c]) { T[3 * i + k] += tx; B[3 * i + k] += bx; } }
  }
  o.tan = new Float32Array(nv * 4);
  for (let i = 0; i < nv; i++) {
    const n = nrm.subarray(3 * i, 3 * i + 3); let t = [T[3 * i], T[3 * i + 1], T[3 * i + 2]]; const d = t[0] * n[0] + t[1] * n[1] + t[2] * n[2]; t = t.map((v, k) => v - d * n[k]); let l = Math.hypot(...t);
    if (l < 1e-12) { t = Math.abs(n[0]) < 0.9 ? [0, n[2], -n[1]] : [-n[2], 0, n[0]]; l = Math.hypot(...t) || 1; } t = t.map((v) => v / l);
    const c = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]], h = c[0] * B[3 * i] + c[1] * B[3 * i + 1] + c[2] * B[3 * i + 2];
    // glTF: bitangent = cross(n, t) * w and points towards +V of the *image*, i.e. -v in our top-left UVs
    o.tan.set([...t, h < 0 ? 1 : -1], 4 * i);
  }
}

/**
 * Bake maps. photos: [{ R, t, f, img }] full-resolution undistorted photos (may be empty -> splat colours).
 * Returns { size, color, normal, ao, height } as RGBA Uint8Arrays, image origin top-left.
 */
export function bake(mesh, grid, views, photos, s, { size = 2048, micro = 0.25, maxPhotos = 60, onProgress = () => {} } = {}) {
  const { pos, nrm, uv, tan, idx } = mesh, N = size * size, nt = idx.length / 3, tri = new Int32Array(N).fill(-1), bu = new Float32Array(N), bv = new Float32Array(N), c = grid.cell;
  // 1. rasterise triangles into the atlas (slightly expanded so chart borders are covered)
  for (let t = 0; t < nt; t++) {
    const [a, b, d] = [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]], x0 = uv[2 * a] * size, y0 = uv[2 * a + 1] * size, x1 = uv[2 * b] * size, y1 = uv[2 * b + 1] * size, x2 = uv[2 * d] * size, y2 = uv[2 * d + 1] * size;
    const D = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0); if (Math.abs(D) < 1e-9) continue;
    const mx = Math.min(size - 1, Math.ceil(Math.max(x0, x1, x2))), my = Math.min(size - 1, Math.ceil(Math.max(y0, y1, y2))), e = 1e-4;
    for (let y = Math.max(0, Math.floor(Math.min(y0, y1, y2)) - 1); y <= my; y++) for (let x = Math.max(0, Math.floor(Math.min(x0, x1, x2)) - 1); x <= mx; x++) {
      const px = x + 0.5, py = y + 0.5, u = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / D, v = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / D; if (u < -e || v < -e || u + v > 1 + e) continue;
      const q = y * size + x; tri[q] = t; bu[q] = u; bv[q] = v;
    }
  }
  // 2. choose the best few photos for every triangle
  let src = photos?.length ? photos : views.map((v) => { const r = renderSplats(s, v.cam, { colour: true }), d = new Uint8Array(v.w * v.h * 4); for (let i = 0; i < v.w * v.h; i++) { const a = Math.max(0.05, 1 - r.trans[i]); for (let k = 0; k < 3; k++) d[4 * i + k] = Math.max(0, Math.min(255, 255 * r.rgb[3 * i + k] / a)); d[4 * i + 3] = 255; } return { ...v.cam, img: { width: v.w, height: v.h, data: d }, view: v }; });
  if (src.length > maxPhotos) { const st = src.length / maxPhotos; src = Array.from({ length: maxPhotos }, (_, i) => src[Math.floor(i * st)]); }
  const cov = covariances(s), Pv = src.map((p, i) => { onProgress('Checking visibility', i / src.length); if (p.view) return { ...p, v: p.view }; const q = 480 / Math.max(p.img.width, p.img.height), cam = { R: p.R, t: p.t, f: p.f * q, w: Math.round(p.img.width * q), h: Math.round(p.img.height * q) }; return { ...p, v: { cam, ...renderSplats(s, cam, { cov }) } }; });
  const camC = Pv.map(({ R, t }) => [0, 1, 2].map((k) => -(R[k] * t[0] + R[3 + k] * t[1] + R[6 + k] * t[2])));
  const seen = (P, X, Y, Z) => { // returns pixel position if visible, else null
    const { R, t } = P, z = R[6] * X + R[7] * Y + R[8] * Z + t[2]; if (z < 0.02) return null; const u = (R[0] * X + R[1] * Y + R[2] * Z + t[0]) / z, v = (R[3] * X + R[4] * Y + R[5] * Z + t[1]) / z, w = P.v.cam, i = Math.floor(w.f * u + w.w / 2), j = Math.floor(w.f * v + w.h / 2);
    if (i < 2 || j < 2 || i >= w.w - 2 || j >= w.h - 2) return null; const d = P.v.depth[j * w.w + i]; if (d > 0 && d < z - 2.5 * c) return null; return [P.f * u + P.img.width / 2, P.f * v + P.img.height / 2, z];
  };
  const K = 6, best = new Int16Array(nt * K).fill(-1), bw = new Float32Array(nt * K);
  for (let t = 0; t < nt; t++) {
    const a = idx[3 * t] * 3, b = idx[3 * t + 1] * 3, d = idx[3 * t + 2] * 3, p = [0, 1, 2].map((k) => (pos[a + k] + pos[b + k] + pos[d + k]) / 3), n = [0, 1, 2].map((k) => (nrm[a + k] + nrm[b + k] + nrm[d + k]) / 3);
    for (let i = 0; i < Pv.length; i++) {
      const e = camC[i], x = e[0] - p[0], y = e[1] - p[1], z = e[2] - p[2], l = Math.hypot(x, y, z), cs = (x * n[0] + y * n[1] + z * n[2]) / l; if (cs < 0.12) continue;
      let w = cs * cs * (Pv[i].f / l) ** 0.5; if (!seen(Pv[i], p[0] + n[0] * c, p[1] + n[1] * c, p[2] + n[2] * c)) w *= 0.02;
      if (w <= bw[t * K + K - 1]) continue; let q = K - 1; while (q > 0 && bw[t * K + q - 1] < w) { bw[t * K + q] = bw[t * K + q - 1]; best[t * K + q] = best[t * K + q - 1]; q--; } bw[t * K + q] = w; best[t * K + q] = i;
    }
  }
  // 3. per-texel bake
  const color = new Uint8Array(N * 4), normal = new Uint8Array(N * 4), ao = new Uint8Array(N * 4), height = new Uint8Array(N * 4), lum = micro > 0 ? new Float32Array(N) : null, Nf = new Float32Array(N * 3), have = new Uint8Array(N), rgb = [0, 0, 0], occ = occlusionField(grid);
  for (let y = 0; y < size; y++) { if (y % 128 === 0) onProgress('Baking textures', y / size); for (let x = 0; x < size; x++) {
    const q = y * size + x, t = tri[q]; if (t < 0) continue; const [a, b, d] = [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]], u = bu[q], v = bv[q], w = 1 - u - v, L = (A, st, k) => w * A[st * a + k] + u * A[st * b + k] + v * A[st * d + k];
    let p = [L(pos, 3, 0), L(pos, 3, 1), L(pos, 3, 2)], n = [L(nrm, 3, 0), L(nrm, 3, 1), L(nrm, 3, 2)]; const nl = Math.hypot(...n) || 1; n = n.map((z) => z / nl);
    // march to the detailed surface along the smooth normal
    let h = 0, f0 = sample(grid, p[0], p[1], p[2]); const dir = f0 < 0 ? 1 : -1; let prev = f0, ok = false;
    for (let i = 1; i <= 8; i++) { const r = dir * i * 0.4 * c, f = sample(grid, p[0] + n[0] * r, p[1] + n[1] * r, p[2] + n[2] * r); if ((f < 0) !== (f0 < 0)) { h = dir * (i - 1 + prev / (prev - f)) * 0.4 * c; ok = true; break; } prev = f; }
    if (!ok) h = 0; const P = p.map((z, k) => z + n[k] * h); let gn = gradient(grid, P[0], P[1], P[2], c * 0.75); if (gn[0] * n[0] + gn[1] * n[1] + gn[2] * n[2] < 0.2) gn = n;
    Nf.set(gn, 3 * q); have[q] = 1;
    let W = 0; const col = [0, 0, 0];
    for (let pass = 0; pass < 2 && W === 0; pass++) for (let k = 0; k < K; k++) {
      const i = best[t * K + k]; if (i < 0) break; const e = camC[i], X = e[0] - P[0], Y = e[1] - P[1], Z = e[2] - P[2], l = Math.hypot(X, Y, Z), cs = (X * n[0] + Y * n[1] + Z * n[2]) / l; if (cs < 0.05) continue;
      const s2 = pass ? null : seen(Pv[i], P[0] + gn[0] * c, P[1] + gn[1] * c, P[2] + gn[2] * c); if (!s2) continue;
      const m = Pv[i].img, ed = Math.min(s2[0], s2[1], m.width - s2[0], m.height - s2[1]) / m.width; if (ed <= 0) continue;
      const wt = (cs * cs * (Pv[i].f / l) ** 0.5) ** 4 * Math.min(1, ed * 20) + 1e-12; bilinear(m, s2[0], s2[1], rgb); for (let z = 0; z < 3; z++) col[z] += wt * rgb[z]; W += wt;
    }
    if (W > 0) { for (let z = 0; z < 3; z++) color[4 * q + z] = col[z] / W; color[4 * q + 3] = 255; if (lum) lum[q] = (0.3 * col[0] + 0.59 * col[1] + 0.11 * col[2]) / W / 255; }
    const o = 255 * Math.max(0.15, Math.min(1, 1.12 - 1.6 * Math.max(0, occ(P[0] + n[0] * c, P[1] + n[1] * c, P[2] + n[2] * c) - 0.42))); ao[4 * q] = o; ao[4 * q + 1] = 230; ao[4 * q + 2] = 0; ao[4 * q + 3] = 255; // glTF ORM: occlusion, roughness, metalness
    const hv = Math.max(0, Math.min(255, 127.5 + h / (3.2 * c) * 127.5)); height[4 * q] = height[4 * q + 1] = height[4 * q + 2] = hv; height[4 * q + 3] = 255;
  } }
  fillUnseen(color, have, size, mesh, tri, s, bu, bv);
  // 4. fine relief from photo shading, then encode in tangent space
  const rel = lum ? relief(lum, have, color, size) : null;
  for (let q = 0; q < N; q++) {
    if (!have[q]) continue; const t = tri[q], [a, b, d] = [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]], u = bu[q], v = bv[q], w = 1 - u - v, L = (A, st, k) => w * A[st * a + k] + u * A[st * b + k] + v * A[st * d + k];
    let n = [L(nrm, 3, 0), L(nrm, 3, 1), L(nrm, 3, 2)]; const nl = Math.hypot(...n) || 1; n = n.map((z) => z / nl); const T = [L(tan, 4, 0), L(tan, 4, 1), L(tan, 4, 2)], hs = tan[4 * a + 3], B = [(n[1] * T[2] - n[2] * T[1]) * hs, (n[2] * T[0] - n[0] * T[2]) * hs, (n[0] * T[1] - n[1] * T[0]) * hs];
    const g = [Nf[3 * q], Nf[3 * q + 1], Nf[3 * q + 2]]; let X = g[0] * T[0] + g[1] * T[1] + g[2] * T[2], Y = g[0] * B[0] + g[1] * B[1] + g[2] * B[2], Z = Math.max(0.05, g[0] * n[0] + g[1] * n[1] + g[2] * n[2]);
    if (rel) { const x = q % size, r = (i) => (i >= 0 && i < N && have[i] ? rel[i] : rel[q]); X -= micro * 6 * (r(x < size - 1 ? q + 1 : q) - r(x ? q - 1 : q)); Y += micro * 6 * (r(q + size) - r(q - size)); }
    const l = Math.hypot(X, Y, Z); normal[4 * q] = 127.5 + 127.5 * X / l; normal[4 * q + 1] = 127.5 + 127.5 * Y / l; normal[4 * q + 2] = 127.5 + 127.5 * Z / l; normal[4 * q + 3] = 255;
  }
  for (const m of [color, normal, ao, height]) dilate(m, have, size, Math.max(4, size >> 8));
  for (let q = 0; q < N; q++) { if (!normal[4 * q + 3]) { normal[4 * q] = normal[4 * q + 1] = 128; normal[4 * q + 2] = 255; } if (!ao[4 * q + 3]) { ao[4 * q] = 255; ao[4 * q + 1] = 230; } if (!height[4 * q + 3]) height[4 * q] = height[4 * q + 1] = height[4 * q + 2] = 128; for (const m of [color, normal, ao, height]) m[4 * q + 3] = 255; }
  return { size, color, normal, ao, height };
}
/** Fraction of solid space around a point: 0.5 on flat ground, higher in crevices. */
function occlusionField(g) {
  const [nx, ny, nz] = g.dims, q = 2, X = Math.ceil(nx / q), Y = Math.ceil(ny / q), Z = Math.ceil(nz / q); let a = new Float32Array(X * Y * Z);
  for (let k = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++) a[(k * Y + j) * X + i] = g.d[(Math.min(nz - 1, k * q) * ny + Math.min(ny - 1, j * q)) * nx + Math.min(nx - 1, i * q)] < 0 ? 1 : 0;
  const r = 3; for (const [st, n] of [[1, X], [X, Y], [X * Y, Z]]) { const o = new Float32Array(a.length); for (let p = 0; p < a.length; p++) { const c = Math.floor(p / st) % n; let s = 0; for (let d = -r; d <= r; d++) if (c + d >= 0 && c + d < n) s += a[p + d * st]; o[p] = s / (2 * r + 1); } a = o; }
  return (x, y, z) => { const i = Math.floor((x - g.o[0]) / g.cell / q), j = Math.floor((y - g.o[1]) / g.cell / q), k = Math.floor((z - g.o[2]) / g.cell / q); return i < 0 || j < 0 || k < 0 || i >= X || j >= Y || k >= Z ? 0 : a[(k * Y + j) * X + i]; };
}
/** Texels no photo saw take the colour of the nearest solid splat. */
function fillUnseen(color, have, size, mesh, tri, s, bu, bv) {
  const { lo, hi } = splatBounds(s), cell = Math.max(...hi.map((v, a) => v - lo[a])) / 40, map = new Map(), key = (a, b, c) => a + b * 1024 + c * 1048576, I = (v, a) => Math.floor((v - lo[a]) / cell) + 100;
  for (let i = 0; i < s.n; i++) { if (sigmoid(s.opacity[i]) < 0.3) continue; const k = key(I(s.pos[3 * i], 0), I(s.pos[3 * i + 1], 1), I(s.pos[3 * i + 2], 2)); let l = map.get(k); if (!l) map.set(k, l = []); l.push(i); }
  const { pos, idx } = mesh, cache = new Map();
  for (let q = 0; q < have.length; q++) {
    if (!have[q] || color[4 * q + 3]) continue; const t = tri[q], u = bu[q], v = bv[q], w = 1 - u - v, p = [0, 1, 2].map((k) => w * pos[3 * idx[3 * t] + k] + u * pos[3 * idx[3 * t + 1] + k] + v * pos[3 * idx[3 * t + 2] + k]), ck = t * 16 + ((u * 3.99) | 0) * 4 + ((v * 3.99) | 0); let c = cache.get(ck);
    if (!c) { let b = -1, bd = Infinity; const e = p.map((z, a) => I(z, a)); for (let r = 0; r < 8 && b < 0; r++) for (let x = -r; x <= r; x++) for (let y = -r; y <= r; y++) for (let z = -r; z <= r; z++) { if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) !== r) continue; const l = map.get(key(e[0] + x, e[1] + y, e[2] + z)); if (l) for (const i of l) { const d = (s.pos[3 * i] - p[0]) ** 2 + (s.pos[3 * i + 1] - p[1]) ** 2 + (s.pos[3 * i + 2] - p[2]) ** 2; if (d < bd) { bd = d; b = i; } } } c = b < 0 ? [128, 128, 128] : [0, 1, 2].map((k) => Math.max(0, Math.min(255, 255 * s.color[3 * b + k]))); cache.set(ck, c); }
    color.set(c, 4 * q); color[4 * q + 3] = 255;
  }
}
/** High-pass of albedo luminance, chart aware: a stand-in for relief finer than the volume can hold. */
function relief(lum, have, color, size) {
  const r = Math.max(2, size >> 9), N = size * size; for (let q = 0; q < N; q++) if (have[q] && !lum[q]) lum[q] = (0.3 * color[4 * q] + 0.59 * color[4 * q + 1] + 0.11 * color[4 * q + 2]) / 255;
  let a = lum, w = Float32Array.from(have); for (const st of [1, size]) { const A = new Float32Array(N), W = new Float32Array(N); for (let l = 0; l < size; l++) { const o = st === 1 ? l * size : l; let s = 0, c = 0; for (let i = -r; i < size; i++) { const p = i + r, m = i - r - 1; if (p < size) { s += a[o + p * st] * (st === 1 ? have[o + p * st] : 1); c += w[o + p * st]; } if (m >= 0) { s -= a[o + m * st] * (st === 1 ? have[o + m * st] : 1); c -= w[o + m * st]; } if (i >= 0) { A[o + i * st] = s; W[o + i * st] = c; } } } a = A; w = W; }
  const o = new Float32Array(N); for (let q = 0; q < N; q++) if (have[q] && w[q] > 0.5) o[q] = Math.max(-0.12, Math.min(0.12, lum[q] - a[q] / w[q])); return o;
}
function dilate(m, have, size, it) {
  let cur = Uint8Array.from(have); const N = size * size; let front = []; for (let q = 0; q < N; q++) if (cur[q]) { const x = q % size; if ((x && !cur[q - 1]) || (x < size - 1 && !cur[q + 1]) || (q >= size && !cur[q - size]) || (q < N - size && !cur[q + size])) front.push(q); }
  for (let i = 0; i < it; i++) { const nx = []; for (const q of front) { const x = q % size; for (const p of [x ? q - 1 : -1, x < size - 1 ? q + 1 : -1, q - size, q + size]) if (p >= 0 && p < N && !cur[p]) { cur[p] = 1; m[4 * p] = m[4 * q]; m[4 * p + 1] = m[4 * q + 1]; m[4 * p + 2] = m[4 * q + 2]; m[4 * p + 3] = 255; nx.push(p); } } front = nx; }
}

/** Whole pipeline. photos: [{R, t, f, img}] or []. Returns { mesh, maps, grid, stats }. */
export async function buildMesh(s, cams, photos, o = {}) {
  const { res = 160, faces = 15000, texSize = 2048, smooth = 1, onProgress = () => {} } = o, F = fuse(s, cams, { res, smooth: Math.ceil(smooth), depthSize: Math.min(640, Math.max(320, Math.round(res * 2.2))), onProgress });
  onProgress('Extracting mesh', 0); const hi = surfaceNets(F.grid); taubin(hi.pos, hi.idx, Math.round(smooth * 3)); const hiTris = hi.idx.length / 3;
  const mesh = await unwrap(hi.pos, hi.idx, { faces, texSize, xatlasOptions: o.xatlasOptions, onProgress });
  const maps = bake(mesh, F.grid, F.views, photos, s, { size: texSize, micro: o.micro ?? 0.25, onProgress });
  return { mesh, maps, grid: F.grid, stats: { highTris: hiTris, tris: mesh.idx.length / 3, verts: mesh.pos.length / 3, res } };
}
