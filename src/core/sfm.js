// Incremental structure-from-motion tuned for a phone orbiting an object.
import { match } from './sift.js';
import { ransacEssential, poseFromE, triangulate, ransacPnP } from './geometry.js';
import { bundleAdjust, unproject } from './ba.js';
import { rng, sub, norm, dot, cross, mv3, mtv3, mul3, T3, scale, add, pca, len } from './math.js';

const centre = ({ R, t }) => scale(mtv3(R, t), -1);

/** Pick which image pairs to match: temporal neighbours plus the best look-alikes (closes the orbit loop). */
export function choosePairs(feats, { window = 4, similar = 8 } = {}) {
  const n = feats.length, pairs = new Set(), key = (a, b) => (a < b ? a * 65536 + b : b * 65536 + a);
  for (let i = 0; i < n; i++) for (let d = 1; d <= window; d++) if (i + d < n) pairs.add(key(i, i + d));
  // Coarse similarity: match only each image's largest-scale features.
  const top = feats.map((f) => {
    const id = [...Array(f.n).keys()].sort((a, b) => f.scale[b] - f.scale[a]).slice(0, 160);
    const desc = new Float32Array(id.length * 128); id.forEach((i, k) => desc.set(f.desc.subarray(i * 128, i * 128 + 128), k * 128));
    return { n: id.length, desc };
  });
  const S = Array.from({ length: n }, () => new Float32Array(n));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) S[i][j] = S[j][i] = match(top[i], top[j], 0.85).length / 2;
  for (let i = 0; i < n; i++) [...Array(n).keys()].filter((j) => j !== i && S[i][j] >= 6).sort((a, b) => S[i][b] - S[i][a]).slice(0, similar).forEach((j) => pairs.add(key(i, j)));
  return [...pairs].map((k) => [Math.floor(k / 65536), k % 65536]);
}

/**
 * @param feats  per-image { n, xy, desc, scale }
 * @param size   { w, h } common image size
 * @param opts   { focal (pixels, initial guess), pairMatches?: [{i, j, m}], gravity?: per-image down vector in camera frame, onProgress }
 */
export function sfm(feats, { w, h }, opts = {}) {
  const log = opts.onProgress || (() => {}), rand = rng(3);
  const K = { f: opts.focal || 0.85 * Math.max(w, h), k1: 0, k2: 0 }, thrPx = opts.threshold || Math.max(1.5, Math.max(w, h) / 500);
  const N = feats.length;
  let pm = opts.pairMatches;
  if (!pm) { const pairs = choosePairs(feats); pm = pairs.map(([i, j], k) => { if (k % 20 === 0) log('match', k / pairs.length); return { i, j, m: match(feats[i], feats[j]) }; }); }

  const nrm = () => feats.map((f) => { const o = new Float64Array(f.n * 2); for (let i = 0; i < f.n; i++) { const p = unproject(K, f.xy[2 * i], f.xy[2 * i + 1], w, h); o[2 * i] = p[0]; o[2 * i + 1] = p[1]; } return o; });
  let nx = nrm();
  const edges = [];
  pm.forEach(({ i, j, m }, k) => {
    if (k % 20 === 0) log('verify', k / pm.length);
    const c = m.length / 2; if (c < 20) return;
    const a = new Float64Array(2 * c), b = new Float64Array(2 * c);
    for (let q = 0; q < c; q++) { a[2 * q] = nx[i][2 * m[2 * q]]; a[2 * q + 1] = nx[i][2 * m[2 * q] + 1]; b[2 * q] = nx[j][2 * m[2 * q + 1]]; b[2 * q + 1] = nx[j][2 * m[2 * q + 1] + 1]; }
    const r = ransacEssential(a, b, thrPx * 1.2 / K.f, rand, { maxIter: 200 });
    if (!r || r.inliers.length < 18 || r.inliers.length < 0.25 * c) return;
    const pose = poseFromE(r.E, a, b, r.inliers.filter((_, q) => q % Math.ceil(r.inliers.length / 80) === 0));
    edges.push({ i, j, m, inl: r.inliers, pose });
  });
  if (!edges.length) throw new Error('No overlapping photos found. Move slower and keep the object in view.');

  // ---- tracks (union-find over features) ----
  const off = [0]; feats.forEach((f) => off.push(off[off.length - 1] + f.n));
  const par = new Int32Array(off[N]).map((_, i) => i), find = (x) => { while (par[x] !== x) x = par[x] = par[par[x]]; return x; };
  for (const e of edges) for (const q of e.inl) { const a = find(off[e.i] + e.m[2 * q]), b = find(off[e.j] + e.m[2 * q + 1]); if (a !== b) par[a] = b; }
  const groups = new Map();
  for (let i = 0; i < N; i++) for (let k = 0; k < feats[i].n; k++) { const r = find(off[i] + k); if (!groups.has(r)) groups.set(r, []); groups.get(r).push([i, k]); }
  const tracks = [];
  for (const g of groups.values()) {
    if (g.length < 2) continue;
    const seen = new Map(); for (const [i] of g) seen.set(i, (seen.get(i) || 0) + 1);
    const o = g.filter(([i]) => seen.get(i) === 1); if (o.length >= 2 && o.length >= 0.6 * g.length) tracks.push({ obs: o, X: null });
  }
  const byImg = Array.from({ length: N }, () => []); tracks.forEach((t, k) => t.obs.forEach(([i, f]) => byImg[i].push([k, f])));

  const cams = new Array(N).fill(null);
  const minAng = 1.5 * Math.PI / 180;
  const reproj = (c, X, i, f) => {
    const p = add(mv3(c.R, X), c.t); if (p[2] <= 1e-6) return 1e9;
    const x = p[0] / p[2], y = p[1] / p[2], r2 = x * x + y * y, d = K.f * (1 + K.k1 * r2 + K.k2 * r2 * r2);
    return Math.hypot(d * x - (feats[i].xy[2 * f] - w / 2), d * y - (feats[i].xy[2 * f + 1] - h / 2));
  };
  const triTrack = (t) => {
    let v = t.obs.filter(([i]) => cams[i]); if (v.length < 2) return;
    for (let pass = 0; pass < 2; pass++) {
      const X = triangulate(v.map(([i, f]) => ({ ...cams[i], x: nx[i][2 * f], y: nx[i][2 * f + 1] }))); if (!X) return;
      const good = v.filter(([i, f]) => reproj(cams[i], X, i, f) < thrPx * 2);
      if (good.length === v.length || pass) {
        if (good.length < 2 || good.length < v.length * 0.6) return;
        const d = good.map(([i]) => norm(sub(X, centre(cams[i])))); let mn = 1;
        for (let a = 0; a < d.length; a++) for (let b = a + 1; b < d.length; b++) mn = Math.min(mn, dot(d[a], d[b]));
        if (Math.acos(Math.min(1, mn)) < minAng) return;
        t.X = X; return;
      }
      if (good.length < 2) return; v = good;
    }
  };
  const triAll = () => { for (const t of tracks) if (!t.X) triTrack(t); };
  const runBA = (iters, intr, thr = thrPx) => {
    const ci = [], map = new Map(); cams.forEach((c, i) => { if (c) { map.set(i, ci.length); ci.push(i); } });
    const act = tracks.filter((t) => t.X), oc = [], op = [], oxy = [];
    act.forEach((t, p) => t.obs.forEach(([i, f]) => { if (cams[i] && reproj(cams[i], t.X, i, f) < thrPx * 8) { oc.push(map.get(i)); op.push(p); oxy.push(feats[i].xy[2 * f] - w / 2, feats[i].xy[2 * f + 1] - h / 2); } }));
    const pts = Float64Array.from(act.flatMap((t) => t.X)), cs = ci.map((i) => cams[i]);
    bundleAdjust(cs, pts, { cam: Int32Array.from(oc), pt: Int32Array.from(op), xy: Float64Array.from(oxy) }, K, { iters, thr, intrinsics: intr });
    act.forEach((t, p) => { t.X = [pts[3 * p], pts[3 * p + 1], pts[3 * p + 2]]; });
    if (intr) nx = nrm();
    for (const t of act) { // drop points that no longer agree with at least two views
      const g = t.obs.filter(([i, f]) => cams[i] && reproj(cams[i], t.X, i, f) < thrPx * 2);
      if (g.length < 2) { t.X = null; continue; }
      const d = g.map(([i]) => norm(sub(t.X, centre(cams[i])))); let mn = 1; for (let a = 1; a < d.length; a++) mn = Math.min(mn, dot(d[0], d[a]));
      if (g.length < 3 && Math.acos(Math.min(1, mn)) < minAng) t.X = null;
    }
  };

  // ---- grow from the best seed; retry with other seeds if reconstruction stalls ----
  const seeds = edges.filter((e) => e.pose && e.pose.good > 15).map((e) => ({ e, s: e.inl.length * Math.min(1, e.pose.angle / 0.14) })).sort((a, b) => b.s - a.s);
  let best = null;
  const usedSeed = new Set();
  for (let attempt = 0; attempt < Math.min(4, seeds.length); attempt++) {
    const sd = seeds.find(({ e }) => !usedSeed.has(e.i) && !usedSeed.has(e.j)); if (!sd) break;
    const e = sd.e; for (let d = -3; d <= 3; d++) { usedSeed.add(e.i + d); usedSeed.add(e.j + d); }
    cams.fill(null); tracks.forEach((t) => { t.X = null; }); Object.assign(K, { f: opts.focal || 0.85 * Math.max(w, h), k1: 0, k2: 0 }); nx = nrm();
    cams[e.i] = { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] }; cams[e.j] = { R: e.pose.R, t: e.pose.t };
    triAll(); runBA(10, false); triAll();
    let count = 2, lastBA = 2; const failed = new Map();
    for (;;) {
      let bi = -1, bs = 0;
      for (let i = 0; i < N; i++) if (!cams[i]) { let s = 0; for (const [k] of byImg[i]) if (tracks[k].X) s++; if (s > bs && s > (failed.get(i) || 0) * 1.3) { bs = s; bi = i; } }
      if (bi < 0 || bs < 12) break;
      const vis = byImg[bi].filter(([k]) => tracks[k].X), xy = new Float64Array(vis.length * 2);
      vis.forEach(([, f], q) => { xy[2 * q] = nx[bi][2 * f]; xy[2 * q + 1] = nx[bi][2 * f + 1]; });
      const r = ransacPnP(xy, vis.map(([k]) => tracks[k].X), thrPx * 2 / K.f, rand);
      if (!r || r.inliers.length < 12 || r.inliers.length < 0.25 * vis.length) { failed.set(bi, bs); continue; }
      cams[bi] = { R: r.R, t: r.t }; count++; log('pose', count / N);
      for (const [k] of byImg[bi]) if (!tracks[k].X) triTrack(tracks[k]);
      if (count - lastBA >= Math.max(1, Math.min(6, Math.floor(count * 0.12)))) { runBA(count < 8 ? 10 : 5, count >= 5); triAll(); lastBA = count; }
    }
    runBA(10, true); triAll(); runBA(15, true, thrPx * 0.7); triAll();
    const res = { count, cams: cams.map((c) => c && { R: c.R, t: c.t }), K: { ...K }, X: tracks.map((t) => t.X) };
    if (!best || res.count > best.count) best = res;
    if (count >= 0.8 * N) break;
  }
  if (!best || best.count < 3) throw new Error('Could not work out camera positions. Try more photos with more overlap, or send the scan to the cloud solver.');
  best.cams.forEach((c, i) => { cams[i] = c; }); Object.assign(K, best.K); tracks.forEach((t, i) => { t.X = best.X[i]; });

  const points = [], errs = [];
  for (const t of tracks) if (t.X) {
    const v = t.obs.filter(([i, f]) => cams[i] && reproj(cams[i], t.X, i, f) < thrPx * 2); if (v.length < 2) continue;
    v.forEach(([i, f]) => errs.push(reproj(cams[i], t.X, i, f)));
    points.push({ p: t.X, views: v });
  }
  errs.sort((a, b) => a - b);
  return { K, cams: cams.map((c) => c && { R: c.R, t: c.t }), points, w, h, medianError: errs[errs.length >> 1], registered: best.count };
}

/** Re-frame a reconstruction: +Y up, subject at the origin, median camera distance = 3 units. */
export function normaliseScene(rec, gravity = null) {
  const cs = rec.cams.filter(Boolean), C = cs.map(centre), Z = cs.map((c) => [c.R[6], c.R[7], c.R[8]]);
  let up = [0, 0, 0], n = 0;
  if (gravity) rec.cams.forEach((c, i) => { if (c && gravity[i]) { up = add(up, scale(mtv3(c.R, gravity[i]), -1)); n++; } });
  if (n < 3) { // no gravity sensor: average camera "up", then snap to the orbit plane normal when it agrees
    up = [0, 0, 0]; cs.forEach((c) => { up = add(up, scale([c.R[3], c.R[4], c.R[5]], -1)); });
    up = norm(up); const e = pca(C); let nn = e.axes[0]; if (dot(nn, up) < 0) nn = scale(nn, -1);
    if (C.length >= 12 && e.values[1] > 0.15 * e.values[2] && e.values[0] < 0.1 * e.values[1] && dot(nn, up) > 0.85) up = nn;
  }
  up = norm(up);
  // Point closest to every optical axis = what the user was orbiting.
  const o = triangulate(cs.map((c) => ({ ...c, x: 0, y: 0 }))) || rec.points.reduce((a, p) => add(a, scale(p.p, 1 / rec.points.length)), [0, 0, 0]);
  const d = C.map((c) => len(sub(c, o))).sort((a, b) => a - b), s = 3 / d[d.length >> 1];
  let fwd = sub(Z[0], scale(up, dot(Z[0], up))); fwd = len(fwd) < 1e-3 ? [1, 0, 0] : norm(fwd);
  const zc = scale(fwd, -1), x = norm(cross(up, zc)), z = cross(x, up), A = [...x, ...up, ...z]; // new = s A (X - o)
  return { ...rec,
    cams: rec.cams.map((c) => c && { R: mul3(c.R, T3(A)), t: scale(add(c.t, mv3(c.R, o)), s) }),
    points: rec.points.map((p) => ({ ...p, p: scale(mv3(A, sub(p.p, o)), s) })) };
}
