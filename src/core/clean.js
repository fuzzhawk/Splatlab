// Automatic splat clean-up. Every function returns a Uint8Array mask (1 = remove) so the UI can preview before deleting.
import { sigmoid, meanNeighbourDistance, transformSplats, transformCamera } from './splat.js';
import { rng, sub, cross, norm, dot, len, pca, q2m, qbetween } from './math.js';

const P = (s, i) => [s.pos[3 * i], s.pos[3 * i + 1], s.pos[3 * i + 2]];
export const alive = (s, dead) => { const o = []; for (let i = 0; i < s.n; i++) if (!dead || !dead[i]) o.push(i); return o; };

/** Haze, needles, giants and loners. strength 0..1 */
export function findFloaters(s, dead = null, strength = 0.5) {
  const ids = alive(s, dead), m = new Uint8Array(s.n); if (ids.length < 10) return m;
  const pos = new Float32Array(ids.length * 3); ids.forEach((i, k) => pos.set(P(s, i), 3 * k));
  const nd = meanNeighbourDistance(pos, ids.length, 6), sd = Float32Array.from(nd).sort(), med = sd[sd.length >> 1];
  const size = ids.map((i) => Math.exp(Math.max(s.scale[3 * i], s.scale[3 * i + 1], s.scale[3 * i + 2]))), ss = Float32Array.from(size).sort(), big = ss[Math.floor(ss.length * 0.9)];
  const kd = 8 - 5 * strength, ks = 8 - 5 * strength, op = 0.03 + 0.17 * strength;
  ids.forEach((i, k) => { if (nd[k] > med * kd || size[k] > big * ks || sigmoid(s.opacity[i]) < op) m[i] = 1; });
  return m;
}

/** RANSAC the support surface under the subject. Returns { n, d } with n.p = d and n pointing up, or null. */
export function findGround(s, dead = null, { up = [0, 1, 0], maxTilt = 0.35, radius = Infinity } = {}) {
  const ids = alive(s, dead).filter((i) => sigmoid(s.opacity[i]) > 0.3 && Math.hypot(...P(s, i)) < radius); if (ids.length < 50) return null;
  const r = rng(11), pts = []; for (let k = 0; k < 4000; k++) pts.push(P(s, ids[r.int(ids.length)]));
  const e = pca(pts), tol = 0.012 * Math.sqrt(e.values[2]) * 2, c = Math.cos(maxTilt); let best = null;
  for (let it = 0; it < 600; it++) {
    const [a, b, q] = [pts[r.int(4000)], pts[r.int(4000)], pts[r.int(4000)]]; let n = cross(sub(b, a), sub(q, a)); if (len(n) < 1e-9) continue;
    n = norm(n); if (dot(n, up) < 0) n = n.map((v) => -v); if (dot(n, up) < c) continue;
    const d = dot(n, a); let sc = 0, below = 0; for (let k = 0; k < pts.length; k += 2) { const h = dot(n, pts[k]) - d; if (Math.abs(h) < tol) sc++; else if (h < -3 * tol) below++; }
    sc -= below * 0.5; if (!best || sc > best.sc) best = { n, d, sc };
  }
  if (!best || best.sc < pts.length / 2 * 0.06) return null;
  const inl = pts.filter((p) => Math.abs(dot(best.n, p) - best.d) < tol * 1.5); if (inl.length > 20) { const q = pca(inl); let n = q.axes[0]; if (dot(n, up) < 0) n = n.map((v) => -v); if (dot(n, up) > c) { best.n = n; best.d = dot(n, q.center); } }
  return { n: best.n, d: best.d, tol };
}
export function belowPlane(s, plane, margin = 0) { const m = new Uint8Array(s.n); for (let i = 0; i < s.n; i++) if (dot(plane.n, P(s, i)) < plane.d + margin) m[i] = 1; return m; }

/** Keep only the connected blob the camera was orbiting (or the biggest one). */
export function keepSubject(s, dead = null, { res = 64, seed = [0, 0, 0], radius = null } = {}) {
  const ids = alive(s, dead).filter((i) => sigmoid(s.opacity[i]) > 0.1), m = new Uint8Array(s.n); if (!ids.length) return m;
  const R = radius || (() => { const d = ids.map((i) => len(sub(P(s, i), seed))).sort((a, b) => a - b); return d[Math.floor(d.length * 0.6)]; })();
  const cell = 2 * R / res, key = (p) => { const c = p.map((v, a) => Math.floor((v - seed[a]) / cell) + 512); return c.some((v) => v < 1 || v > 1022) ? -1 : c[0] + c[1] * 1024 + c[2] * 1048576; };
  const cnt = new Map(); for (const i of ids) { const k = key(P(s, i)); if (k >= 0) cnt.set(k, (cnt.get(k) || 0) + 1); }
  const lab = new Map(), comps = [], nb = []; for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) if (x || y || z) nb.push(x + y * 1024 + z * 1048576);
  for (const k0 of cnt.keys()) {
    if (lab.has(k0)) continue; const id = comps.length, st = [k0]; lab.set(k0, id); let n = 0, near = Infinity, sc = 0;
    while (st.length) { const k = st.pop(); n += cnt.get(k); const d = Math.hypot((k % 1024) - 512, (Math.floor(k / 1024) % 1024) - 512, Math.floor(k / 1048576) - 512) * cell; near = Math.min(near, d); sc += cnt.get(k) / (1 + (3 * d / R) ** 2); for (const q of nb) { const j = k + q; if (cnt.has(j) && !lab.has(j)) { lab.set(j, id); st.push(j); } } }
    comps.push({ n, near, sc });
  }
  let b = 0; comps.forEach((c, i) => { if (c.sc > comps[b].sc) b = i; });
  // stay generous: keep other sizeable pieces that touch the subject's neighbourhood
  for (let i = 0; i < s.n; i++) { const k = key(P(s, i)); if (k < 0) { m[i] = 1; continue; } const l = lab.get(k); if (l !== b) m[i] = 1; }
  return m;
}

/** One-tap isolate: crop to the orbit, drop the table, keep the subject, remove floaters. */
export function autoIsolate(s, dead = null, { radius = null, strength = 0.5 } = {}) {
  const m = dead ? dead.slice() : new Uint8Array(s.n), or = (x) => { for (let i = 0; i < s.n; i++) if (x[i]) m[i] = 1; };
  const R = radius || 1.6;
  for (let i = 0; i < s.n; i++) if (len(P(s, i)) > R) m[i] = 1;
  or(findFloaters(s, m, strength * 0.6));
  const g = findGround(s, m, { radius: R }); if (g) or(belowPlane(s, g, g.tol * 1.2));
  or(keepSubject(s, m, { radius: R * 0.7 })); or(findFloaters(s, m, strength));
  return { mask: m, ground: g };
}

/** Rotate a solved scene (splats, cameras, points; optional scale-free move t). Returns new objects. */
export function moveScene(splats, rec, X) {
  const s = { ...splats, pos: splats.pos.slice(), scale: splats.scale.slice(), quat: splats.quat.slice() }; transformSplats(s, X); const mp = (p) => [0, 1, 2].map((i) => X.R[i * 3] * p[0] + X.R[i * 3 + 1] * p[1] + X.R[i * 3 + 2] * p[2] + X.t[i]);
  return { splats: s, rec: rec && { ...rec, cams: rec.cams.map((c) => c && transformCamera(c, X)), points: rec.points?.map((q) => ({ ...q, p: mp(q.p) })) } };
}
/** Turn the scene so the surface under the object is level and sits at height 0. Returns null if there is no clear surface. */
export function levelScene(splats, rec) { const g = findGround(splats, null, { radius: 2.4, maxTilt: 0.8 }); return g && { ...moveScene(splats, rec, { R: q2m(qbetween(g.n, [0, 1, 0])), t: [0, -g.d, 0] }), tilt: Math.acos(Math.min(1, g.n[1])) * 180 / Math.PI }; }
