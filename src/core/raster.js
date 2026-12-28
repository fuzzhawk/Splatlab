// CPU splat rasteriser: median depth, coverage and colour for one camera. Used for meshing and thumbnails.
import { covariance, sigmoid } from './splat.js';

/** cam: { R, t, f, w, h } with the principal point at the centre. depth = 0 where nothing solid is hit. */
export function renderSplats(s, cam, { colour = false, cov = null } = {}) {
  const { R, t, f, w, h } = cam, n = s.n, N = w * h;
  const T = new Float32Array(N).fill(1), depth = new Float32Array(N), rgb = colour ? new Float32Array(N * 3) : null;
  const zs = new Float32Array(n), id = new Uint32Array(n); let m = 0;
  for (let i = 0; i < n; i++) { const z = R[6] * s.pos[3 * i] + R[7] * s.pos[3 * i + 1] + R[8] * s.pos[3 * i + 2] + t[2]; zs[i] = z; if (z > 0.02) id[m++] = i; }
  const order = id.subarray(0, m).sort((a, b) => zs[a] - zs[b]);
  const C = new Float64Array(6);
  for (let q = 0; q < m; q++) {
    const i = order[q], X = s.pos[3 * i], Y = s.pos[3 * i + 1], Z = s.pos[3 * i + 2], z = zs[i], op = sigmoid(s.opacity[i]); if (op < 0.02) continue;
    const x = R[0] * X + R[1] * Y + R[2] * Z + t[0], y = R[3] * X + R[4] * Y + R[5] * Z + t[1], iz = 1 / z, u = f * x * iz + w / 2, v = f * y * iz + h / 2;
    if (u < -w || v < -h || u > 2 * w || v > 2 * h) continue;
    if (cov) for (let k = 0; k < 6; k++) C[k] = cov[6 * i + k]; else covariance(s, i, C);
    // camera-space rows: k0 = d(u)/dX, k1 = d(v)/dX, k2 = d(z)/dX
    const a = f * iz, b = -f * x * iz * iz, c = -f * y * iz * iz;
    const p0 = a * R[0] + b * R[6], p1 = a * R[1] + b * R[7], p2 = a * R[2] + b * R[8], q0 = a * R[3] + c * R[6], q1 = a * R[4] + c * R[7], q2 = a * R[5] + c * R[8];
    const e0 = C[0] * p0 + C[1] * p1 + C[2] * p2, e1 = C[1] * p0 + C[3] * p1 + C[4] * p2, e2 = C[2] * p0 + C[4] * p1 + C[5] * p2;
    const g0 = C[0] * q0 + C[1] * q1 + C[2] * q2, g1 = C[1] * q0 + C[3] * q1 + C[4] * q2, g2 = C[2] * q0 + C[4] * q1 + C[5] * q2;
    const s00 = p0 * e0 + p1 * e1 + p2 * e2 + 0.3, s01 = q0 * e0 + q1 * e1 + q2 * e2, s11 = q0 * g0 + q1 * g1 + q2 * g2 + 0.3, det = s00 * s11 - s01 * s01;
    if (!(det > 1e-12)) continue;
    const i00 = s11 / det, i01 = -s01 / det, i11 = s00 / det, rx = 3 * Math.sqrt(s00), ry = 3 * Math.sqrt(s11);
    const x0 = Math.max(0, Math.floor(u - rx)), x1 = Math.min(w - 1, Math.ceil(u + rx)), y0 = Math.max(0, Math.floor(v - ry)), y1 = Math.min(h - 1, Math.ceil(v + ry));
    if (x0 > x1 || y0 > y1 || rx > 2 * w) continue;
    // slope of depth across the footprint (conditional mean of z given pixel), so big flat splats read as planes
    const zu = R[6] * e0 + R[7] * e1 + R[8] * e2, zv = R[6] * g0 + R[7] * g1 + R[8] * g2, su = zu * i00 + zv * i01, sv = zu * i01 + zv * i11;
    const cr = s.color[3 * i], cg = s.color[3 * i + 1], cb = s.color[3 * i + 2];
    for (let yy = y0; yy <= y1; yy++) { const dy = yy + 0.5 - v;
      for (let xx = x0; xx <= x1; xx++) {
        const k = yy * w + xx, tr = T[k]; if (tr < 0.01) continue;
        const dx = xx + 0.5 - u, e = 0.5 * (i00 * dx * dx + 2 * i01 * dx * dy + i11 * dy * dy); if (e > 4.5) continue;
        const al = op * Math.exp(-e), nt = tr * (1 - al);
        if (rgb) { const wt = tr * al; rgb[3 * k] += wt * cr; rgb[3 * k + 1] += wt * cg; rgb[3 * k + 2] += wt * cb; }
        if (tr >= 0.5 && nt < 0.5) depth[k] = z + su * dx + sv * dy;
        T[k] = nt;
      } }
  }
  return { w, h, depth, trans: T, rgb };
}

export function covariances(s) { const o = new Float32Array(s.n * 6), c = new Float64Array(6); for (let i = 0; i < s.n; i++) { covariance(s, i, c); o.set(c, 6 * i); } return o; }

/** Evenly spread look-at cameras on a sphere (Fibonacci), for splats that arrive without photos. */
export function orbitCameras(centre, radius, n, { size = 384, fov = 0.7, minY = -0.95 } = {}) {
  const out = [], f = size / 2 / Math.tan(fov / 2), d = radius / Math.sin(fov / 2) * 1.05;
  for (let i = 0; i < n; i++) {
    const y = 1 - (1 - minY) * (i + 0.5) / n, r = Math.sqrt(1 - y * y), a = i * 2.399963, c = [r * Math.cos(a), y, r * Math.sin(a)];
    const z = [-c[0], -c[1], -c[2]], up = Math.abs(y) > 0.98 ? [0, 0, 1] : [0, 1, 0];
    let x = [z[1] * up[2] - z[2] * up[1], z[2] * up[0] - z[0] * up[2], z[0] * up[1] - z[1] * up[0]]; const l = Math.hypot(...x); x = x.map((v) => v / l);
    const yy = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]], R = [...x, ...yy, ...z], p = c.map((v, k) => centre[k] + v * d);
    out.push({ R, t: [0, 1, 2].map((k) => -(R[k * 3] * p[0] + R[k * 3 + 1] * p[1] + R[k * 3 + 2] * p[2])), f, w: size, h: size });
  }
  return out;
}
