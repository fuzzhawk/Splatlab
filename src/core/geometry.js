// Minimal solvers for two-view and absolute camera pose. Cameras are OpenCV style: x_cam = R X + t, +z forward, +y down.
import { cross, sub, dot, norm, scale, len, mul3, T3, mv3, det3, svd3, eigSym, cholSolve, rotvec } from './math.js';

// ---- polynomial scaffolding for the 5-point solver (variables x, y, z; monomial order after Nistér 2004) ----
const M3 = ['300', '030', '210', '120', '201', '200', '021', '020', '111', '110', '102', '101', '100', '012', '011', '010', '003', '002', '001', '000'];
const M2 = ['200', '020', '002', '110', '101', '011', '100', '010', '001', '000'];
const M1 = ['100', '010', '001', '000'];
const add3 = (a, b) => [0, 1, 2].map((i) => +a[i] + +b[i]).join('');
const T11 = M1.map((a) => M1.map((b) => M2.indexOf(add3(a, b))));
const T21 = M2.map((a) => M1.map((b) => M3.indexOf(add3(a, b))));
const mul11 = (a, b, o, s = 1) => { for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) o[T11[i][j]] += s * a[i] * b[j]; return o; };
const mul21 = (a, b, o, s = 1) => { for (let i = 0; i < 10; i++) { const v = a[i] * s; if (v) for (let j = 0; j < 4; j++) o[T21[i][j]] += v * b[j]; } return o; };
const pmul = (a, b) => { const o = new Float64Array(a.length + b.length - 1); for (let i = 0; i < a.length; i++) for (let j = 0; j < b.length; j++) o[i + j] += a[i] * b[j]; return o; };

/** Real roots of a polynomial, coefficients ascending (Durand-Kerner + Newton polish). */
export function realRoots(c) {
  let n = c.length - 1;
  const mx = Math.max(...c.map(Math.abs));
  while (n > 0 && Math.abs(c[n]) < 1e-14 * mx) n--;
  if (n < 1) return [];
  const a = Array.from({ length: n + 1 }, (_, i) => c[i] / c[n]);
  let R = 0; for (let i = 0; i < n; i++) R = Math.max(R, Math.abs(a[i]) ** (1 / (n - i)));
  R = Math.max(R, 1e-6);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < n; i++) { const t = 2 * Math.PI * i / n + 0.4; re[i] = R * Math.cos(t); im[i] = R * Math.sin(t); }
  for (let it = 0; it < 80; it++) {
    let delta = 0;
    for (let i = 0; i < n; i++) {
      let pr = 1, pi = 0;
      for (let k = n - 1; k >= 0; k--) { const t = pr * re[i] - pi * im[i] + a[k]; pi = pr * im[i] + pi * re[i]; pr = t; }
      let dr = 1, di = 0;
      for (let j = 0; j < n; j++) if (j !== i) { const x = re[i] - re[j], y = im[i] - im[j], t = dr * x - di * y; di = dr * y + di * x; dr = t; }
      const m = dr * dr + di * di; if (!(m > 1e-300)) continue;
      const qr = (pr * dr + pi * di) / m, qi = (pi * dr - pr * di) / m;
      re[i] -= qr; im[i] -= qi; delta = Math.max(delta, Math.abs(qr) + Math.abs(qi));
    }
    if (delta < 1e-9 * R) break;
  }
  const out = [];
  for (let i = 0; i < n; i++) if (Math.abs(im[i]) < 1e-4 * (1 + Math.abs(re[i]))) {
    let x = re[i];
    for (let k = 0; k < 4; k++) { let p = 1, d = 0; for (let j = n - 1; j >= 0; j--) { d = d * x + p; p = p * x + a[j]; } if (d) x -= p / d; }
    if (Number.isFinite(x)) out.push(x);
  }
  return out;
}

/** Five-point relative pose. a, b: arrays of 5 normalised [x, y]. Returns candidate essential matrices (x2' E x1 = 0). */
export function fivePoint(a, b) {
  const Q = new Float64Array(81); // Q^T Q of the 5x9 epipolar constraints
  for (let i = 0; i < a.length; i++) {
    const [x, y] = a[i], [u, v] = b[i], r = [u * x, u * y, u, v * x, v * y, v, x, y, 1];
    for (let j = 0; j < 9; j++) for (let k = 0; k < 9; k++) Q[j * 9 + k] += r[j] * r[k];
  }
  const B = eigSym(Q, 9).vectors.slice(0, 4);
  const E = Array.from({ length: 9 }, (_, i) => [B[0][i], B[1][i], B[2][i], B[3][i]]);
  const A = [];
  const d = new Float64Array(20); // det(E) = 0
  for (const [i, j, k, s] of [[0, 4, 8, 1], [0, 5, 7, -1], [1, 5, 6, 1], [1, 3, 8, -1], [2, 3, 7, 1], [2, 4, 6, -1]]) mul21(mul11(E[i], E[j], new Float64Array(10)), E[k], d, s);
  A.push(d);
  const L = []; // E E^T - 1/2 tr(E E^T) I
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { const o = new Float64Array(10); for (let k = 0; k < 3; k++) mul11(E[i * 3 + k], E[j * 3 + k], o); L.push(o); }
  const tr = new Float64Array(10); for (let k = 0; k < 10; k++) tr[k] = 0.5 * (L[0][k] + L[4][k] + L[8][k]);
  for (const i of [0, 4, 8]) for (let k = 0; k < 10; k++) L[i][k] -= tr[k];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { const o = new Float64Array(20); for (let k = 0; k < 3; k++) mul21(L[i * 3 + k], E[k * 3 + j], o); A.push(o); }
  for (let c = 0; c < 10; c++) { // Gauss-Jordan
    let p = c; for (let r = c + 1; r < 10; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    if (Math.abs(A[p][c]) < 1e-14) return [];
    [A[c], A[p]] = [A[p], A[c]];
    const iv = 1 / A[c][c]; for (let k = c; k < 20; k++) A[c][k] *= iv;
    for (let r = 0; r < 10; r++) if (r !== c) { const f = A[r][c]; if (f) for (let k = c; k < 20; k++) A[r][k] -= f * A[c][k]; }
  }
  const row = (e, f) => { // row(e) - z * row(f): polynomials (ascending in z) multiplying x, y, 1
    const g = (i, n) => { const o = new Float64Array(n + 2); for (let k = 0; k <= n; k++) { o[n - k] += A[e][i + k]; o[n - k + 1] -= A[f][i + k]; } return o; };
    return [g(10, 2), g(13, 2), g(16, 3)];
  };
  const k = row(4, 5), l = row(6, 7), m = row(8, 9);
  const sb = (p, q) => p.map((v, i) => v - q[i]);
  const c0 = sb(pmul(k[1], l[2]), pmul(k[2], l[1])), c1 = sb(pmul(k[2], l[0]), pmul(k[0], l[2])), c2 = sb(pmul(k[0], l[1]), pmul(k[1], l[0]));
  const t0 = pmul(c0, m[0]), t1 = pmul(c1, m[1]), t2 = pmul(c2, m[2]);
  const P = Array.from({ length: 11 }, (_, i) => t0[i] + t1[i] + t2[i]);
  const ev = (p, z) => { let v = 0; for (let i = p.length - 1; i >= 0; i--) v = v * z + p[i]; return v; };
  return realRoots(P).map((z) => {
    const w = ev(c2, z), x = ev(c0, z) / w, y = ev(c1, z) / w;
    return E.map((e) => e[0] * x + e[1] * y + e[2] * z + e[3]);
  }).filter((e) => e.every(Number.isFinite));
}

/** Squared Sampson error of a normalised correspondence. */
export function sampson(E, x, y, u, v) {
  const a = E[0] * x + E[1] * y + E[2], b = E[3] * x + E[4] * y + E[5], c = E[6] * x + E[7] * y + E[8];
  const p = E[0] * u + E[3] * v + E[6], q = E[1] * u + E[4] * v + E[7];
  const r = u * a + v * b + c;
  return r * r / (a * a + b * b + p * p + q * q);
}

/** RANSAC essential matrix. pa/pb: flat normalised coords. thr: Sampson threshold in normalised units. */
export function ransacEssential(pa, pb, thr, rand, { maxIter = 300, conf = 0.999 } = {}) {
  const n = pa.length / 2, t2 = thr * thr;
  let best = null, bestS = 0, bestN = 0, need = maxIter;
  if (n < 8) return null;
  for (let it = 0; it < need; it++) {
    const id = new Set(); while (id.size < 5) id.add(rand.int(n));
    const s = [...id];
    for (const E of fivePoint(s.map((i) => [pa[2 * i], pa[2 * i + 1]]), s.map((i) => [pb[2 * i], pb[2 * i + 1]]))) {
      let sc = 0, c = 0;
      for (let i = 0; i < n; i++) { const e = sampson(E, pa[2 * i], pa[2 * i + 1], pb[2 * i], pb[2 * i + 1]); if (e < t2) { sc += 1 - e / t2; c++; } }
      if (sc > bestS) { bestS = sc; bestN = c; best = E; const w = c / n; need = Math.min(maxIter, Math.ceil(Math.log(1 - conf) / Math.log(1 - Math.min(0.9999, w ** 5))) + 5); }
    }
  }
  if (!best) return null;
  const inl = [];
  for (let i = 0; i < n; i++) if (sampson(best, pa[2 * i], pa[2 * i + 1], pb[2 * i], pb[2 * i + 1]) < t2) inl.push(i);
  return { E: best, inliers: inl, count: bestN };
}

/** Midpoint-free linear triangulation from any number of views {R, t, x, y}. */
export function triangulate(views) {
  let a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
  for (const { R, t, x, y } of views) {
    // Ray through camera centre c with unit direction d: sum (I - d d^T)(X - c) = 0
    const c = scale([R[0] * t[0] + R[3] * t[1] + R[6] * t[2], R[1] * t[0] + R[4] * t[1] + R[7] * t[2], R[2] * t[0] + R[5] * t[1] + R[8] * t[2]], -1);
    const d = norm([R[0] * x + R[3] * y + R[6], R[1] * x + R[4] * y + R[7], R[2] * x + R[5] * y + R[8]]);
    const m00 = 1 - d[0] * d[0], m01 = -d[0] * d[1], m02 = -d[0] * d[2], m11 = 1 - d[1] * d[1], m12 = -d[1] * d[2], m22 = 1 - d[2] * d[2];
    a00 += m00; a01 += m01; a02 += m02; a11 += m11; a12 += m12; a22 += m22;
    b0 += m00 * c[0] + m01 * c[1] + m02 * c[2]; b1 += m01 * c[0] + m11 * c[1] + m12 * c[2]; b2 += m02 * c[0] + m12 * c[1] + m22 * c[2];
  }
  const c0 = a11 * a22 - a12 * a12, c1 = a02 * a12 - a01 * a22, c2 = a01 * a12 - a02 * a11, det = a00 * c0 + a01 * c1 + a02 * c2;
  if (Math.abs(det) < 1e-12) return null;
  return [(c0 * b0 + c1 * b1 + c2 * b2) / det,
    (c1 * b0 + (a00 * a22 - a02 * a02) * b1 + (a01 * a02 - a00 * a12) * b2) / det,
    (c2 * b0 + (a01 * a02 - a00 * a12) * b1 + (a00 * a11 - a01 * a01) * b2) / det];
}

/** Decompose E and pick the (R, t) with most points in front of both cameras. */
export function poseFromE(E, pa, pb, idx) {
  const { U, V } = svd3(E), W = [0, -1, 0, 1, 0, 0, 0, 0, 1], t = [U[2], U[5], U[8]];
  let best = null;
  for (const w of [W, T3(W)]) {
    let R = mul3(mul3(U, w), T3(V)); if (det3(R) < 0) R = R.map((v) => -v);
    for (const s of [1, -1]) {
      const tt = scale(t, s); let good = 0; const ang = [];
      for (const i of idx) {
        const X = triangulate([{ R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], x: pa[2 * i], y: pa[2 * i + 1] }, { R, t: tt, x: pb[2 * i], y: pb[2 * i + 1] }]);
        if (!X || X[2] <= 0) continue;
        const Y = mv3(R, X); if (Y[2] + tt[2] <= 0) continue;
        good++;
        const c2 = [-(R[0] * tt[0] + R[3] * tt[1] + R[6] * tt[2]), -(R[1] * tt[0] + R[4] * tt[1] + R[7] * tt[2]), -(R[2] * tt[0] + R[5] * tt[1] + R[8] * tt[2])];
        const r1 = norm(X), r2 = norm(sub(X, c2)); ang.push(Math.acos(Math.min(1, dot(r1, r2))));
      }
      if (!best || good > best.good) { ang.sort((p, q) => p - q); best = { R, t: tt, good, angle: ang[ang.length >> 1] || 0 }; }
    }
  }
  return best;
}

/** Grunert P3P. f: 3 unit bearings, P: 3 world points. Returns [{R, t}]. */
export function p3p(f, P) {
  const a2 = len(sub(P[1], P[2])) ** 2, b2 = len(sub(P[0], P[2])) ** 2, c2 = len(sub(P[0], P[1])) ** 2;
  if (Math.min(a2, b2, c2) < 1e-14) return [];
  const ca = dot(f[1], f[2]), cb = dot(f[0], f[2]), cg = dot(f[0], f[1]);
  const p = (a2 - c2) / b2, q = (a2 + c2) / b2, cc = c2 / b2, aa = a2 / b2;
  const A4 = (p - 1) ** 2 - 4 * cc * ca * ca;
  const A3 = 4 * (p * (1 - p) * cb - (1 - q) * ca * cg + 2 * cc * ca * ca * cb);
  const A2 = 2 * (p * p - 1 + 2 * p * p * cb * cb + 2 * (1 - cc) * ca * ca - 4 * q * ca * cb * cg + 2 * (1 - aa) * cg * cg);
  const A1 = 4 * (-p * (1 + p) * cb + 2 * aa * cg * cg * cb - (1 - q) * ca * cg);
  const A0 = (1 + p) ** 2 - 4 * aa * cg * cg;
  const out = [];
  for (const v of realRoots([A0, A1, A2, A3, A4])) {
    if (v <= 0) continue;
    const den = 2 * (cg - v * ca); if (Math.abs(den) < 1e-9) continue;
    const u = ((-1 + p) * v * v - 2 * p * cb * v + 1 + p) / den; if (u <= 0) continue;
    const s1 = Math.sqrt(b2 / (1 + v * v - 2 * v * cb));
    const Q = [scale(f[0], s1), scale(f[1], u * s1), scale(f[2], v * s1)];
    const frame = (A) => { const x = norm(sub(A[1], A[0])), z = norm(cross(x, sub(A[2], A[0]))), y = cross(z, x); return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]; };
    const R = mul3(frame(Q), T3(frame(P)));
    if (R.every(Number.isFinite)) out.push({ R, t: sub(Q[0], mv3(R, P[0])) });
  }
  return out;
}

/** Robust pose refinement (6-DoF Gauss-Newton) on normalised observations. */
export function refinePose(pose, xy, X, idx, thr, iters = 10) {
  let { R, t } = pose;
  for (let it = 0; it < iters; it++) {
    const H = new Float64Array(36), g = new Float64Array(6);
    for (const i of idx) {
      const p = mv3(R, X[i]), x = p[0] + t[0], y = p[1] + t[1], z = p[2] + t[2]; if (z <= 1e-6) continue;
      const iz = 1 / z, ex = x * iz - xy[2 * i], ey = y * iz - xy[2 * i + 1], e2 = ex * ex + ey * ey, w = 1 / (1 + e2 / (thr * thr));
      const J = [[iz, 0, -x * iz * iz], [0, iz, -y * iz * iz]];
      for (let r = 0; r < 2; r++) {
        const j = J[r], e = r ? ey : ex, row = [p[1] * j[2] - p[2] * j[1], p[2] * j[0] - p[0] * j[2], p[0] * j[1] - p[1] * j[0], j[0], j[1], j[2]];
        for (let a = 0; a < 6; a++) { g[a] -= w * row[a] * e; for (let b = 0; b < 6; b++) H[a * 6 + b] += w * row[a] * row[b]; }
      }
    }
    for (let a = 0; a < 6; a++) H[a * 7] *= 1 + 1e-6;
    const d = cholSolve(H, g, 6); if (!d) break;
    R = mul3(rotvec([d[0], d[1], d[2]]), R); t = [t[0] + d[3], t[1] + d[4], t[2] + d[5]];
    if (Math.hypot(...d) < 1e-10) break;
  }
  return { R, t };
}

/** RANSAC absolute pose. xy: flat normalised observations; X: array of world points. */
export function ransacPnP(xy, X, thr, rand, { maxIter = 500, guess = null } = {}) {
  const n = X.length, t2 = thr * thr; if (n < 6) return null;
  const f = X.map((_, i) => norm([xy[2 * i], xy[2 * i + 1], 1]));
  const score = ({ R, t }) => {
    let s = 0, c = 0;
    for (let i = 0; i < n; i++) {
      const P = X[i], z = R[6] * P[0] + R[7] * P[1] + R[8] * P[2] + t[2]; if (z <= 0) continue;
      const ex = (R[0] * P[0] + R[1] * P[1] + R[2] * P[2] + t[0]) / z - xy[2 * i], ey = (R[3] * P[0] + R[4] * P[1] + R[5] * P[2] + t[1]) / z - xy[2 * i + 1], e = ex * ex + ey * ey;
      if (e < t2) { s += 1 - e / t2; c++; }
    }
    return [s, c];
  };
  let best = guess, [bs, bc] = guess ? score(guess) : [0, 0], need = maxIter;
  for (let it = 0; it < need; it++) {
    const s = new Set(); while (s.size < 3) s.add(rand.int(n));
    const id = [...s];
    for (const p of p3p(id.map((i) => f[i]), id.map((i) => X[i]))) {
      const [sc, c] = score(p);
      if (sc > bs) { bs = sc; bc = c; best = p; need = Math.min(maxIter, Math.ceil(Math.log(1e-4) / Math.log(1 - Math.min(0.9999, (c / n) ** 3))) + 5); }
    }
  }
  if (!best || bc < 6) return null;
  const inl = () => X.map((_, i) => i).filter((i) => {
    const q = mv3(best.R, X[i]), z = q[2] + best.t[2]; if (z <= 0) return false;
    return ((q[0] + best.t[0]) / z - xy[2 * i]) ** 2 + ((q[1] + best.t[1]) / z - xy[2 * i + 1]) ** 2 < t2;
  });
  let I = inl();
  for (let k = 0; k < 3; k++) { best = refinePose(best, xy, X, I, thr); const J = inl(); if (J.length < I.length) break; I = J; }
  return { ...best, inliers: I };
}
