// Sparse bundle adjustment: LM with point Schur complement, shared intrinsics (f, k1, k2), Cauchy loss.
import { cholSolve, mul3, rotvec } from './math.js';

/** Undistort pixel -> normalised coordinates for the shared radial model. */
export function unproject(K, px, py, W, H) {
  const xd = (px - W / 2) / K.f, yd = (py - H / 2) / K.f;
  let x = xd, y = yd;
  for (let i = 0; i < 6; i++) { const r2 = x * x + y * y, d = 1 + K.k1 * r2 + K.k2 * r2 * r2; x = xd / d; y = yd / d; }
  return [x, y];
}

/**
 * @param cams  [{R, t}] world->camera (updated in place)
 * @param pts   Float64Array 3*P (updated in place)
 * @param obs   { cam: Int32Array, pt: Int32Array, xy: Float64Array } xy = pixels relative to the principal point
 * @param K     { f, k1, k2 } (updated in place)
 */
export function bundleAdjust(cams, pts, obs, K, { iters = 10, thr = 2, fixed = new Set([0]), intrinsics = true, tol = 1e-4 } = {}) {
  const nc = cams.length, np = pts.length / 3, no = obs.cam.length;
  const slot = new Int32Array(nc).fill(-1); let nv = 0;
  for (let c = 0; c < nc; c++) if (!fixed.has(c)) slot[c] = nv++;
  const N = nv * 6 + 3, kOff = nv * 6, t2 = thr * thr;
  const start = new Int32Array(np + 1); for (let i = 0; i < no; i++) start[obs.pt[i] + 1]++;
  for (let i = 0; i < np; i++) start[i + 1] += start[i];
  const order = new Int32Array(no), fill = start.slice(); for (let i = 0; i < no; i++) order[fill[obs.pt[i]]++] = i;

  const cost = () => {
    let s = 0;
    for (let i = 0; i < no; i++) {
      const { R, t } = cams[obs.cam[i]], p = obs.pt[i] * 3, X = pts[p], Y = pts[p + 1], Z = pts[p + 2];
      const z = R[6] * X + R[7] * Y + R[8] * Z + t[2];
      if (z < 1e-4) { s += t2 * 5; continue; }
      const x = (R[0] * X + R[1] * Y + R[2] * Z + t[0]) / z, y = (R[3] * X + R[4] * Y + R[5] * Z + t[1]) / z, r2 = x * x + y * y, d = K.f * (1 + K.k1 * r2 + K.k2 * r2 * r2);
      s += t2 * Math.log1p(((d * x - obs.xy[2 * i]) ** 2 + (d * y - obs.xy[2 * i + 1]) ** 2) / t2);
    }
    return s;
  };

  const Jc = new Float64Array(no * 12), Jp = new Float64Array(no * 6), Jk = new Float64Array(no * 6), rs = new Float64Array(no * 2);
  let lam = 1e-3, cur = cost(); const first = cur;
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < no; i++) {
      const { R, t } = cams[obs.cam[i]], p = obs.pt[i] * 3, X = pts[p], Y = pts[p + 1], Z = pts[p + 2];
      const a = R[0] * X + R[1] * Y + R[2] * Z, b = R[3] * X + R[4] * Y + R[5] * Z, c = R[6] * X + R[7] * Y + R[8] * Z, z = c + t[2];
      if (z < 1e-4) { Jc.fill(0, i * 12, i * 12 + 12); Jp.fill(0, i * 6, i * 6 + 6); Jk.fill(0, i * 6, i * 6 + 6); rs[2 * i] = rs[2 * i + 1] = 0; continue; }
      const iz = 1 / z, x = (a + t[0]) * iz, y = (b + t[1]) * iz, r2 = x * x + y * y, d = 1 + K.k1 * r2 + K.k2 * r2 * r2, dd = 2 * (K.k1 + 2 * K.k2 * r2);
      const e0 = K.f * d * x - obs.xy[2 * i], e1 = K.f * d * y - obs.xy[2 * i + 1], w = Math.sqrt(1 / (1 + (e0 * e0 + e1 * e1) / t2)), f = K.f * w;
      rs[2 * i] = w * e0; rs[2 * i + 1] = w * e1;
      const xx = f * (d + x * x * dd), xy = f * x * y * dd, yy = f * (d + y * y * dd); // d(pixel)/d(x,y)
      for (let r = 0; r < 2; r++) {
        const u = r ? xy : xx, v = r ? yy : xy, g0 = u * iz, g1 = v * iz, g2 = -(u * x + v * y) * iz, q = i * 12 + r * 6, s = i * 6 + r * 3;
        Jc[q] = b * g2 - c * g1; Jc[q + 1] = c * g0 - a * g2; Jc[q + 2] = a * g1 - b * g0; Jc[q + 3] = g0; Jc[q + 4] = g1; Jc[q + 5] = g2;
        Jp[s] = g0 * R[0] + g1 * R[3] + g2 * R[6]; Jp[s + 1] = g0 * R[1] + g1 * R[4] + g2 * R[7]; Jp[s + 2] = g0 * R[2] + g1 * R[5] + g2 * R[8];
        const o = r ? y : x; Jk[s] = w * d * o * K.f; Jk[s + 1] = f * o * r2; Jk[s + 2] = f * o * r2 * r2; // f is optimised as log f
      }
    }
    let improved = false;
    for (let tries = 0; tries < 6; tries++) {
      const S = new Float64Array(N * N), g = new Float64Array(N), Vi = new Float64Array(np * 6), gp = new Float64Array(np * 3);
      for (let i = 0; i < no; i++) {
        const s = slot[obs.cam[i]] * 6;
        for (let r = 0; r < 2; r++) {
          const e = rs[2 * i + r], q = i * 12 + r * 6, k = i * 6 + r * 3;
          if (s >= 0) for (let a = 0; a < 6; a++) {
            const j = Jc[q + a]; g[s + a] -= j * e;
            for (let b = 0; b <= a; b++) S[(s + a) * N + s + b] += j * Jc[q + b];
            if (intrinsics) for (let b = 0; b < 3; b++) S[(kOff + b) * N + s + a] += Jk[k + b] * j;
          }
          if (intrinsics) for (let a = 0; a < 3; a++) { g[kOff + a] -= Jk[k + a] * e; for (let b = 0; b <= a; b++) S[(kOff + a) * N + kOff + b] += Jk[k + a] * Jk[k + b]; }
        }
      }
      for (let a = 0; a < N; a++) S[a * N + a] = S[a * N + a] * (1 + lam) + (a >= kOff ? (intrinsics ? 1 : 1) : 1e-9);
      const W = [];
      for (let p = 0; p < np; p++) {
        const n = start[p + 1] - start[p]; if (!n) continue;
        let v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, b0 = 0, b1 = 0, b2 = 0;
        for (let k = start[p]; k < start[p + 1]; k++) for (let r = 0; r < 2; r++) {
          const i = order[k], s = i * 6 + r * 3, x = Jp[s], y = Jp[s + 1], z = Jp[s + 2], e = rs[2 * i + r];
          v0 += x * x; v1 += x * y; v2 += x * z; v3 += y * y; v4 += y * z; v5 += z * z; b0 -= x * e; b1 -= y * e; b2 -= z * e;
        }
        const m = 1 + lam; v0 = v0 * m + 1e-9; v3 = v3 * m + 1e-9; v5 = v5 * m + 1e-9;
        const c0 = v3 * v5 - v4 * v4, c1 = v2 * v4 - v1 * v5, c2 = v1 * v4 - v2 * v3, id = 1 / (v0 * c0 + v1 * c1 + v2 * c2);
        const i0 = c0 * id, i1 = c1 * id, i2 = c2 * id, i3 = (v0 * v5 - v2 * v2) * id, i4 = (v1 * v2 - v0 * v4) * id, i5 = (v0 * v3 - v1 * v1) * id;
        Vi.set([i0, i1, i2, i3, i4, i5], p * 6); gp[3 * p] = b0; gp[3 * p + 1] = b1; gp[3 * p + 2] = b2;
        W.length = 0; let wk = null;
        if (intrinsics) { wk = new Float64Array(9); W.push([kOff, 3, wk]); }
        for (let k = start[p]; k < start[p + 1]; k++) {
          const i = order[k], s = slot[obs.cam[i]];
          if (s >= 0) { const w = new Float64Array(18); for (let a = 0; a < 6; a++) for (let b = 0; b < 3; b++) w[a * 3 + b] = Jc[i * 12 + a] * Jp[i * 6 + b] + Jc[i * 12 + 6 + a] * Jp[i * 6 + 3 + b]; W.push([s * 6, 6, w]); }
          if (wk) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) wk[a * 3 + b] += Jk[i * 6 + a] * Jp[i * 6 + b] + Jk[i * 6 + 3 + a] * Jp[i * 6 + 3 + b];
        }
        for (const [oa, na, wa] of W) for (let a = 0; a < na; a++) {
          const x = wa[a * 3], y = wa[a * 3 + 1], z = wa[a * 3 + 2];
          const p0 = x * i0 + y * i1 + z * i2, p1 = x * i1 + y * i3 + z * i4, p2 = x * i2 + y * i4 + z * i5;
          g[oa + a] -= p0 * b0 + p1 * b1 + p2 * b2;
          const row = (oa + a) * N;
          for (const [ob, nb, wb] of W) { if (ob > oa) continue; for (let b = 0; b < nb; b++) S[row + ob + b] -= p0 * wb[b * 3] + p1 * wb[b * 3 + 1] + p2 * wb[b * 3 + 2]; }
        }
      }
      const dx = cholSolve(S, g, N);
      if (!dx) { lam *= 10; continue; }
      const oldC = cams.map((c) => ({ R: c.R, t: c.t })), oldP = pts.slice(), oldK = { ...K };
      const dp = gp.slice();
      for (let i = 0; i < no; i++) {
        const s = slot[obs.cam[i]] * 6, p = obs.pt[i] * 3;
        for (let r = 0; r < 2; r++) {
          let v = 0; if (s >= 0) for (let a = 0; a < 6; a++) v += Jc[i * 12 + r * 6 + a] * dx[s + a];
          if (intrinsics) for (let a = 0; a < 3; a++) v += Jk[i * 6 + r * 3 + a] * dx[kOff + a];
          for (let b = 0; b < 3; b++) dp[p + b] -= Jp[i * 6 + r * 3 + b] * v;
        }
      }
      for (let p = 0; p < np; p++) {
        const v = p * 6, q = p * 3, x = dp[q], y = dp[q + 1], z = dp[q + 2];
        pts[q] += Vi[v] * x + Vi[v + 1] * y + Vi[v + 2] * z; pts[q + 1] += Vi[v + 1] * x + Vi[v + 3] * y + Vi[v + 4] * z; pts[q + 2] += Vi[v + 2] * x + Vi[v + 4] * y + Vi[v + 5] * z;
      }
      for (let c = 0; c < nc; c++) if (slot[c] >= 0) { const s = slot[c] * 6; cams[c].R = mul3(rotvec([dx[s], dx[s + 1], dx[s + 2]]), cams[c].R); cams[c].t = [cams[c].t[0] + dx[s + 3], cams[c].t[1] + dx[s + 4], cams[c].t[2] + dx[s + 5]]; }
      if (intrinsics) { K.f *= Math.exp(Math.max(-0.2, Math.min(0.2, dx[kOff]))); K.k1 += dx[kOff + 1]; K.k2 += dx[kOff + 2]; }
      const next = cost();
      if (next < cur) { improved = (cur - next) > tol * cur; cur = next; lam = Math.max(1e-7, lam * 0.2); break; }
      cams.forEach((c, i) => { c.R = oldC[i].R; c.t = oldC[i].t; }); pts.set(oldP); Object.assign(K, oldK); lam *= 6;
    }
    if (!improved) break;
  }
  return { cost: cur, initial: first };
}
