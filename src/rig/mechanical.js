// Mechanical auto-rig: split a solid into rigid parts at its narrow necks and put a motion joint on each contact.
import { add, cross, dist, dot, len, norm, pca, scale, sub } from '../core/math.js';
import { centreOf, nearestSolid } from './voxel.js';

/** Flood the depth field from its peaks (or from user pointers). Returns { label, parts }. */
export function segment(V, { seeds = null, sensitivity = 0.5 } = {}) {
  const { solid, depth, st, dims: [nx, ny] } = V, n = solid.length, label = new Int32Array(n).fill(-1), order = []; for (let q = 0; q < n; q++) if (solid[q]) order.push(q);
  const nb = []; for (let z = -1; z <= 1; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) if (x || y || z) nb.push(x + y * st[1] + z * st[2]);
  order.sort((a, b) => depth[b] - depth[a]);
  if (seeds?.length) { // natural basins first, then join them across the widest necks, never joining two tapped parts
    let nBasin = 0; const saddles = [], seen = new Set(); for (const q of order) { const vote = new Map(); for (const o of nb) { const r = q + o; if (label[r] >= 0) vote.set(label[r], (vote.get(label[r]) || 0) + depth[r] ** 2); } if (!vote.size) { label[q] = nBasin++; continue; } const L = [...vote].sort((x, y) => y[1] - x[1]).map((x) => x[0]); label[q] = L[0]; for (let i = 1; i < L.length; i++) { const k = Math.min(L[0], L[i]) * 1e6 + Math.max(L[0], L[i]); if (!seen.has(k)) { seen.add(k); saddles.push([L[0], L[i]]); } } }
    const par = Array.from({ length: nBasin }, (_, i) => i), own = Array.from({ length: nBasin }, () => []), find = (i) => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; }; seeds.forEach((p, i) => own[label[nearestSolid(V, p)]].push(i));
    for (const [x, y] of saddles) { const a = find(x), b = find(y); if (a !== b && !(own[a].length && own[b].length)) { const [k, d] = own[b].length ? [b, a] : [a, b]; par[d] = k; } }
    for (const q of order) { const o = own[find(label[q])]; if (o.length < 2) label[q] = o.length ? o[0] : 0; else { const c = centreOf(V, q); label[q] = o.reduce((m, i) => (dist(seeds[i], c) < dist(seeds[m], c) ? i : m), o[0]); } } // several taps on one lump: cut half way between them
    return { label, count: seeds.length };
  }
  const peak = [], par = [], size = []; const find = (i) => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; };
  const ratio = 0.35 + 0.5 * sensitivity; // a neck narrower than ratio * the smaller part's radius separates parts
  for (const q of order) {
    const L = new Set(), vote = new Map(); for (const o of nb) { const r = q + o; if (label[r] >= 0) { const k = find(label[r]); L.add(k); vote.set(k, (vote.get(k) || 0) + depth[r] ** 2); } }
    if (!L.size) { label[q] = par.length; par.push(par.length); peak.push(depth[q]); size.push(1); continue; }
    const a = [...L].sort((x, y) => peak[y] - peak[x]), own = a.reduce((m, k) => (vote.get(k) > vote.get(m) ? k : m), a[0]); label[q] = own; size[own]++; // follow the deepest neighbours, not the biggest part
    for (let i = 1; i < a.length; i++) if (depth[q] > ratio * peak[a[i]] || size[a[i]] < 12 || peak[a[i]] < 1.5) { par[a[i]] = a[0]; size[a[0]] += size[a[i]]; }
  }
  const map = new Map(); for (const q of order) { const r = find(label[q]); if (!map.has(r)) map.set(r, map.size); label[q] = map.get(r); }
  // fold crumbs into their largest neighbour
  let cnt = new Array(map.size).fill(0); for (const q of order) cnt[label[q]]++; const min = order.length * 0.004;
  for (let pass = 0; pass < 4; pass++) { const touch = new Map(); for (const q of order) if (cnt[label[q]] < min) for (const o of nb) { const r = label[q + o]; if (r >= 0 && r !== label[q]) { const k = label[q]; if (!touch.has(k)) touch.set(k, new Map()); const t = touch.get(k); t.set(r, (t.get(r) || 0) + 1); } } if (!touch.size) break; const to = new Map([...touch].map(([k, t]) => [k, [...t].sort((a, b) => cnt[b[0]] - cnt[a[0]] || b[1] - a[1])[0][0]])); for (const q of order) { let l = label[q], g = 0; while (to.has(l) && g++ < 8 && cnt[l] <= cnt[to.get(l)]) l = to.get(l); label[q] = l; } cnt = cnt.map(() => 0); for (const q of order) cnt[label[q]]++; }
  const re = new Map(); for (const q of order) { if (!re.has(label[q])) re.set(label[q], re.size); label[q] = re.get(label[q]); }
  return { label, count: re.size };
}

/** seeds: tapped points, one per moving part; the first is the fixed base. */
export function autoMechanical(V, opts = {}) {
  const { label, count } = segment(V, opts), { solid, st, cell, lo, hi } = V, notes = [], P = Array.from({ length: count }, () => ({ n: 0, c: [0, 0, 0], low: 1e9, s: [] })), H = hi[1] - lo[1];
  const contact = new Map();
  for (let q = 0; q < solid.length; q++) { const a = label[q]; if (a < 0) continue; const c = centreOf(V, q), p = P[a]; p.n++; p.c = add(p.c, c); p.low = Math.min(p.low, c[1]); if (p.n % 7 === 0) p.s.push(c); for (const o of st) { const b = label[q + o]; if (b >= 0 && b !== a) { const k = a < b ? a * 4096 + b : b * 4096 + a; if (!contact.has(k)) contact.set(k, []); contact.get(k).push(scale(add(c, centreOf(V, q + o)), 0.5)); } } }
  P.forEach((p) => { p.c = scale(p.c, 1 / Math.max(1, p.n)); });
  let root = 0; if (!opts.seeds?.length) P.forEach((p, i) => { const s = (q) => q.n * (q.low < lo[1] + 0.06 * H ? 3 : 1); if (s(p) > s(P[root])) root = i; });
  const J = [{ name: 'Base', parent: -1, pos: [P[root].c[0], Math.min(P[root].c[1], P[root].low + 0.02 * H), P[root].c[2]], tail: P[root].c, motion: { type: 'fixed', axis: [0, 1, 0], min: 0, max: 0 } }], id = new Map([[root, 0]]), todo = [...contact].map(([k, pts]) => ({ a: Math.floor(k / 4096), b: k % 4096, pts }));
  for (;;) { // widest contact first, like Prim's algorithm
    let b = null; for (const e of todo) if (id.has(e.a) !== id.has(e.b) && (!b || e.pts.length > b.pts.length)) b = e; if (!b) break;
    const from = id.has(b.a) ? b.a : b.b, to = from === b.a ? b.b : b.a, part = P[to], e = pca(b.pts); let nrm = e.axes[0]; if (b.pts.length < 4) nrm = norm(sub(part.c, e.center)); if (dot(nrm, sub(part.c, e.center)) < 0) nrm = scale(nrm, -1);
    const shape = part.s.length > 10 ? pca(part.s) : null, disc = shape && shape.values[0] < 0.22 * shape.values[1] && shape.values[1] > 0.7 * shape.values[2];
    const long = shape && shape.values[2] > 3 * shape.values[1]; // boom, lever or arm
    let motion, pos = e.center, name;
    if (disc) { motion = { type: 'spin', axis: shape.axes[0], min: -180, max: 180 }; pos = part.c; name = 'Wheel'; }
    else if (Math.abs(nrm[1]) > 0.8 && !long) { motion = { type: 'spin', axis: [0, 1, 0], min: -180, max: 180 }; name = 'Turret'; }
    else { let ax = cross(nrm, Math.abs(nrm[1]) > 0.8 ? [0, 0, 1] : [0, 1, 0]); ax = len(ax) < 0.05 ? [1, 0, 0] : norm(ax); if (e.values[2] > 4 * e.values[1] && Math.abs(dot(e.axes[2], nrm)) < 0.3) ax = e.axes[2]; motion = { type: 'hinge', axis: ax, min: -60, max: 60 }; name = long ? 'Arm' : 'Part'; }
    let k = 1; while (J.some((j) => j.name === name + k)) k++; let tail = part.c; if (disc) tail = add(part.c, scale(motion.axis, 0.08 * H)); else if (dist(tail, pos) < 0.02 * H) tail = add(pos, scale(nrm, 0.08 * H));
    J.push({ name: name + k, parent: id.get(from), pos, tail, motion }); id.set(to, J.length - 1);
  }
  if (id.size < count) { notes.push(`${count - id.size} loose piece(s) were joined to the base.`); }
  if (count === 1) notes.push('Only one solid part was found. Raise part sensitivity, or tap one pointer on each moving part.');
  const lab = new Int32Array(label.length).fill(-1); for (let q = 0; q < label.length; q++) if (label[q] >= 0) lab[q] = id.get(label[q]) ?? 0;
  return { rig: { type: 'mechanical', height: H, joints: J }, label: lab, notes };
}

/** Rigid binding: one bone per triangle. Vertices on part borders are duplicated so parts separate cleanly. */
export function rigidBind(mesh, V, label) {
  const nv = mesh.pos.length / 3, vl = new Int32Array(nv); for (let i = 0; i < nv; i++) { const n = mesh.nrm, c = V.cell; vl[i] = Math.max(0, label[nearestSolid(V, [mesh.pos[3 * i] - n[3 * i] * c, mesh.pos[3 * i + 1] - n[3 * i + 1] * c, mesh.pos[3 * i + 2] - n[3 * i + 2] * c])]); }
  return splitByLabel(mesh, (t) => { const [a, b, c] = [vl[mesh.idx[t]], vl[mesh.idx[t + 1]], vl[mesh.idx[t + 2]]]; return b === c ? b : a; });
}
export function splitByLabel(mesh, triLabel) {
  const map = new Map(), src = [], lab = [], idx = new Uint32Array(mesh.idx.length); for (let t = 0; t < mesh.idx.length; t += 3) { const l = triLabel(t); for (let k = 0; k < 3; k++) { const v = mesh.idx[t + k], key = v * 1024 + l; let i = map.get(key); if (i === undefined) { i = src.length; map.set(key, i); src.push(v); lab.push(l); } idx[t + k] = i; } }
  const pick = (A, s) => { if (!A) return A; const o = new A.constructor(src.length * s); src.forEach((v, i) => o.set(A.subarray(v * s, v * s + s), i * s)); return o; }, n = src.length, w = new Float32Array(4 * n), j = new Uint16Array(4 * n); for (let i = 0; i < n; i++) { w[4 * i] = 1; j[4 * i] = lab[i]; }
  return { mesh: { ...mesh, pos: pick(mesh.pos, 3), nrm: pick(mesh.nrm, 3), uv: pick(mesh.uv, 2), tan: pick(mesh.tan, 4), src: pick(mesh.src, 1), idx }, weights: { j, w } };
}
