import test from 'node:test';
import assert from 'node:assert/strict';
import { rng, rotvec, mv3, add, sub, norm, cross, dot, mul3, T3, scale, svd3, len } from '../src/core/math.js';
import { fivePoint, sampson, p3p, ransacPnP, ransacEssential, poseFromE } from '../src/core/geometry.js';
import { bundleAdjust } from '../src/core/ba.js';

const r = rng(5), rv = (s) => [r.normal() * s, r.normal() * s, r.normal() * s];
const angle = (A, B) => { const M = mul3(A, T3(B)); return Math.acos(Math.min(1, (M[0] + M[4] + M[8] - 1) / 2)); };

test('svd3 reconstructs', () => {
  const A = Array.from({ length: 9 }, () => r.normal()), { U, S, V } = svd3(A);
  const B = mul3(U.map((v, i) => v * S[i % 3]), T3(V)); A.forEach((a, i) => assert.ok(Math.abs(a - B[i]) < 1e-6));
});
test('five-point recovers the essential matrix, including for planar scenes', () => {
  let ok = 0;
  for (let k = 0; k < 50; k++) {
    const R = rotvec(rv(0.2)), t = norm(rv(1)), planar = k % 2, a = [], b = [];
    for (let i = 0; i < 12; i++) { const X = [r() * 2 - 1, r() * 2 - 1, planar ? 4 : 3 + r() * 2], Y = add(mv3(R, X), t); a.push([X[0] / X[2], X[1] / X[2]]); b.push([Y[0] / Y[2], Y[1] / Y[2]]); }
    const Es = fivePoint(a.slice(0, 5), b.slice(0, 5));
    if (Es.some((E) => a.every((p, i) => sampson(E, ...p, ...b[i]) < 1e-12))) ok++;
  }
  assert.ok(ok >= 47, `${ok}/50`);
});
test('essential RANSAC + decomposition with outliers', () => {
  const R = rotvec([0.1, 0.3, -0.05]), t = norm([1, 0.1, 0.2]), a = [], b = [];
  for (let i = 0; i < 200; i++) { const X = [r() * 2 - 1, r() * 2 - 1, 3 + r() * 2], Y = add(mv3(R, X), t); a.push(X[0] / X[2], X[1] / X[2]); if (i % 4) b.push(Y[0] / Y[2] + r.normal() * 5e-4, Y[1] / Y[2] + r.normal() * 5e-4); else b.push(r() - 0.5, r() - 0.5); }
  const e = ransacEssential(a, b, 2e-3, r), p = poseFromE(e.E, a, b, e.inliers);
  assert.ok(e.inliers.length > 135); assert.ok(angle(p.R, R) < 0.02); assert.ok(dot(p.t, t) > 0.99);
});
test('P3P and robust PnP', () => {
  let ok = 0;
  for (let k = 0; k < 50; k++) {
    const R = rotvec(rv(1)), t = add(rv(0.3), [0, 0, 5]), P = [rv(1), rv(1), rv(1)], f = P.map((X) => norm(add(mv3(R, X), t)));
    if (p3p(f, P).some((s) => angle(s.R, R) < 1e-4 && len(sub(s.t, t)) < 1e-3)) ok++;
  }
  assert.ok(ok >= 47, `${ok}/50`);
  const R = rotvec([0.3, 1, 0.1]), t = [0.1, 0.2, 5], X = [], xy = [];
  for (let i = 0; i < 100; i++) { const p = rv(1), q = add(mv3(R, p), t); X.push(p); if (i % 3) xy.push(q[0] / q[2], q[1] / q[2]); else xy.push(r() - 0.5, r() - 0.5); }
  const s = ransacPnP(xy, X, 2e-3, r); assert.ok(angle(s.R, R) < 1e-3);
});
test('bundle adjustment recovers focal length, distortion and structure', () => {
  const K0 = { f: 700, k1: 0.05, k2: -0.02 }, cams = [], P = [];
  for (let i = 0; i < 300; i++) P.push(rv(0.7));
  for (let i = 0; i < 12; i++) { const a = i / 12 * 6.28, c = [4 * Math.sin(a), 1 + (i % 3), 4 * Math.cos(a)], z = norm(scale(c, -1)), x = norm(cross(z, [0, -1, 0].map((v) => -v))).map((v) => -v), y = cross(z, x); const R = [...x, ...y, ...z]; cams.push({ R, t: scale(mv3(R, c), -1) }); }
  const cam = [], pt = [], xy = [];
  cams.forEach((c, i) => P.forEach((X, j) => { if ((i + j) % 3 === 0) return; const p = add(mv3(c.R, X), c.t), x = p[0] / p[2], y = p[1] / p[2], q = x * x + y * y, d = K0.f * (1 + K0.k1 * q + K0.k2 * q * q); cam.push(i); pt.push(j); xy.push(d * x + r.normal() * 0.3, d * y + r.normal() * 0.3); }));
  const est = cams.map((c, i) => (i ? { R: mul3(rotvec(rv(0.02)), c.R), t: add(c.t, rv(0.05)) } : { ...c })), pts = Float64Array.from(P.flatMap((p) => add(p, rv(0.05)))), K = { f: 620, k1: 0, k2: 0 };
  const res = bundleAdjust(est, pts, { cam: Int32Array.from(cam), pt: Int32Array.from(pt), xy: Float64Array.from(xy) }, K, { iters: 40, tol: 1e-7 });
  assert.ok(Math.abs(K.f - 700) < 5, `f=${K.f}`); assert.ok(Math.abs(K.k1 - 0.05) < 0.02);
  assert.ok(Math.sqrt(res.cost / cam.length) < 0.5);
});
