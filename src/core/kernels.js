// CPU versions of the training passes, written over plain typed arrays so several threads can share them.
// Same maths as src/gpu/shaders.js; test/kernels.test.js checks the gradients.
const LUT = new Float32Array(2050); for (let i = 0; i < 2050; i++) LUT[i] = Math.exp(-(i + 0.5) * 4.5 / 2048);
export const EXP_K = 2048 / 4.5;
/** proj 12 f32: mu.xy rad.xy inv.xyz alpha rgb z   (rad.x < 0 = culled) */
export function project(P, proj, v, a, b) {
  const { R, t, f, w, h } = v;
  for (let i = a; i < b; i++) {
    const o = i * 16, p = i * 12, X = P[o], Y = P[o + 1], Z = P[o + 2], x = R[0] * X + R[1] * Y + R[2] * Z + t[0], y = R[3] * X + R[4] * Y + R[5] * Z + t[1], z = R[6] * X + R[7] * Y + R[8] * Z + t[2]; proj[p + 11] = z; proj[p + 2] = -1; if (z < 0.05) continue;
    const iz = 1 / z, fx = f * iz, gx = -f * x * iz * iz, gy = -f * y * iz * iz, k0 = fx * R[0] + gx * R[6], k1 = fx * R[1] + gx * R[7], k2 = fx * R[2] + gx * R[8], l0 = fx * R[3] + gy * R[6], l1 = fx * R[4] + gy * R[7], l2 = fx * R[5] + gy * R[8];
    const qx = P[o + 8], qy = P[o + 9], qz = P[o + 10], qw = P[o + 11], d0 = Math.exp(P[o + 4]), d1 = Math.exp(P[o + 5]), d2 = Math.exp(P[o + 6]);
    const r00 = 1 - 2 * (qy * qy + qz * qz), r10 = 2 * (qx * qy + qw * qz), r20 = 2 * (qx * qz - qw * qy), r01 = 2 * (qx * qy - qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r21 = 2 * (qy * qz + qw * qx), r02 = 2 * (qx * qz + qw * qy), r12 = 2 * (qy * qz - qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
    const a0 = (k0 * r00 + k1 * r10 + k2 * r20) * d0, a1 = (k0 * r01 + k1 * r11 + k2 * r21) * d1, a2 = (k0 * r02 + k1 * r12 + k2 * r22) * d2, b0 = (l0 * r00 + l1 * r10 + l2 * r20) * d0, b1 = (l0 * r01 + l1 * r11 + l2 * r21) * d1, b2 = (l0 * r02 + l1 * r12 + l2 * r22) * d2;
    const s00 = a0 * a0 + a1 * a1 + a2 * a2 + 0.3, s01 = a0 * b0 + a1 * b1 + a2 * b2, s11 = b0 * b0 + b1 * b1 + b2 * b2 + 0.3, det = s00 * s11 - s01 * s01, mx = f * x * iz + w / 2, my = f * y * iz + h / 2, rx = 3 * Math.sqrt(s00), ry = 3 * Math.sqrt(s11);
    if (!(det > 0) || mx + rx < 0 || my + ry < 0 || mx - rx > w || my - ry > h || Math.max(rx, ry) > 4 * Math.max(w, h)) continue;
    proj[p] = mx; proj[p + 1] = my; proj[p + 2] = rx; proj[p + 3] = ry; proj[p + 4] = s11 / det; proj[p + 5] = -s01 / det; proj[p + 6] = s00 / det; proj[p + 7] = 1 / (1 + Math.exp(-P[o + 3])); proj[p + 8] = P[o + 12]; proj[p + 9] = P[o + 13]; proj[p + 10] = P[o + 14];
  }
}
/** Forward + backward for the rows y % W === k. Returns summed abs error over those rows. */
export function raster(proj, order, n, target, w, h, bg, grad, k, W, buf, image = null) {
  const rows = Math.ceil((h - k) / W), N = rows * w; if (!buf.T || buf.T.length < N) { buf.T = new Float32Array(N); buf.C = new Float32Array(N * 3); buf.A = new Float32Array(N * 3); buf.G = new Float32Array(N * 3); }
  const { T, C, A, G } = buf; T.fill(1, 0, N); C.fill(0, 0, N * 3);
  for (let pass = 0; pass < 2; pass++) {
    for (let q = 0; q < n; q++) {
      const i = order[q], p = i * 12, rx = proj[p + 2]; if (rx < 0) continue;
      const mx = proj[p], my = proj[p + 1], ry = proj[p + 3], i00 = proj[p + 4], i01 = proj[p + 5], i11 = proj[p + 6], al = proj[p + 7], cr = proj[p + 8], cg = proj[p + 9], cb = proj[p + 10];
      const y0 = Math.max(0, Math.ceil(my - ry - 0.5)), y1 = Math.min(h - 1, Math.floor(my + ry - 0.5)); let g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
      for (let y = y0 + ((k - y0 % W + W) % W); y <= y1; y += W) {
        // exact span of the ellipse on this row, so no pixel outside it is visited
        const dy = y + 0.5 - my, B = i01 * dy, disc = B * B - i00 * (i11 * dy * dy - 9); if (disc <= 0) continue; const sq = Math.sqrt(disc), x0 = Math.max(0, Math.ceil(mx + (-B - sq) / i00 - 0.5)), x1 = Math.min(w - 1, Math.floor(mx + (-B + sq) / i00 - 0.5)), ro = ((y - k) / W) * w;
        for (let x = x0; x <= x1; x++) {
          const j = ro + x, t = T[j]; if (t < 0.002) continue; const dx = x + 0.5 - mx, vx = i00 * dx + B, vy = i01 * dx + i11 * dy, raw = al * LUT[(0.5 * (vx * dx + vy * dy) * EXP_K) | 0], a = raw > 0.995 ? 0.995 : raw, ta = t * a, j3 = j * 3;
          if (pass === 0) { C[j3] += ta * cr; C[j3 + 1] += ta * cg; C[j3 + 2] += ta * cb; T[j] = t * (1 - a); continue; }
          const u0 = (A[j3] += ta * cr), u1 = (A[j3 + 1] += ta * cg), u2 = (A[j3 + 2] += ta * cb), e0 = G[j3], e1 = G[j3 + 1], e2 = G[j3 + 2], om = 1 - a; T[j] = t * om;
          g6 += ta * e0; g7 += ta * e1; g8 += ta * e2; if (raw > 0.995) continue;
          const ga = a * (t * (e0 * cr + e1 * cg + e2 * cb) - (e0 * (C[j3] - u0) + e1 * (C[j3 + 1] - u1) + e2 * (C[j3 + 2] - u2)) / om), gx = ga * vx, gy = ga * vy; g0 += gx; g1 += gy; g2 += gx * vx; g3 += gx * vy; g4 += gy * vy; g5 += ga;
        }
      }
      if (pass) { const o = i * 9; grad[o] = g0; grad[o + 1] = g1; grad[o + 2] = 0.5 * g2; grad[o + 3] = 0.5 * g3; grad[o + 4] = 0.5 * g4; grad[o + 5] = g5; grad[o + 6] = g6; grad[o + 7] = g7; grad[o + 8] = g8; }
    }
    if (pass === 0) {
      let err = 0; for (let r = 0; r < rows; r++) for (let x = 0; x < w; x++) { const j = r * w + x, j3 = j * 3, s = ((r * W + k) * w + x) * 4, m = target[s + 3] ? 1 : 0; for (let c = 0; c < 3; c++) { const v = (C[j3 + c] += T[j] * bg[c]), e = (v - target[s + c] / 255) * m; G[j3 + c] = e / Math.sqrt(e * e + 1e-4); err += Math.abs(e); if (image) image[((r * W + k) * w + x) * 3 + c] = v; } }
      if (!grad) return err; buf.err = err; T.fill(1, 0, N); A.fill(0, 0, N * 3);
    }
  }
  return buf.err;
}
/** Chain rule + Adam for splats [a, b). grads: one array per raster thread. */
export function update(P, M, S, proj, grads, v, a, b, lr, step, { opacReg = 0, flatReg = 0, maxLog = 9 } = {}) {
  const { R, t, f } = v, c1 = 1 / (1 - 0.9 ** step), c2 = 1 / (1 - 0.999 ** step), g = new Float64Array(9), D = new Float64Array(16), L = [lr.pos, lr.pos, lr.pos, lr.opac, lr.scale, lr.scale, lr.scale, 0, lr.quat, lr.quat, lr.quat, lr.quat, lr.color, lr.color, lr.color, 0];
  for (let i = a; i < b; i++) {
    const p = i * 12; if (proj[p + 2] < 0) continue; g.fill(0); for (const G of grads) for (let k = 0; k < 9; k++) g[k] += G[i * 9 + k]; if (g[5] === 0 && g[6] === 0 && g[0] === 0) continue;
    const o = i * 16, X = P[o], Y = P[o + 1], Z = P[o + 2], x = R[0] * X + R[1] * Y + R[2] * Z + t[0], y = R[3] * X + R[4] * Y + R[5] * Z + t[1], iz = 1 / proj[p + 11], iz2 = iz * iz, fx = f * iz, gx = -f * x * iz2, gy = -f * y * iz2;
    const k = [fx * R[0] + gx * R[6], fx * R[1] + gx * R[7], fx * R[2] + gx * R[8]], l = [fx * R[3] + gy * R[6], fx * R[4] + gy * R[7], fx * R[5] + gy * R[8]], qx = P[o + 8], qy = P[o + 9], qz = P[o + 10], qw = P[o + 11], d = [Math.exp(P[o + 4]), Math.exp(P[o + 5]), Math.exp(P[o + 6])];
    const Q = [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy), 2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx), 2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)], GR = new Float64Array(9);
    let J00 = 0, J02 = 0, J11 = 0, J12 = 0;
    for (let c = 0; c < 3; c++) {
      const A0 = (k[0] * Q[c] + k[1] * Q[3 + c] + k[2] * Q[6 + c]) * d[c], A1 = (l[0] * Q[c] + l[1] * Q[3 + c] + l[2] * Q[6 + c]) * d[c], D0 = 2 * (g[2] * A0 + g[3] * A1), D1 = 2 * (g[3] * A0 + g[4] * A1); D[4 + c] = D0 * A0 + D1 * A1; for (let r = 0; r < 3; r++) GR[r * 3 + c] = (k[r] * D0 + l[r] * D1) * d[c];
      const B0 = (R[0] * Q[c] + R[1] * Q[3 + c] + R[2] * Q[6 + c]) * d[c], B1 = (R[3] * Q[c] + R[4] * Q[3 + c] + R[5] * Q[6 + c]) * d[c], B2 = (R[6] * Q[c] + R[7] * Q[3 + c] + R[8] * Q[6 + c]) * d[c]; J00 += D0 * B0; J02 += D0 * B2; J11 += D1 * B1; J12 += D1 * B2;
    }
    const px = fx * g[0] - f * iz2 * J02, py = fx * g[1] - f * iz2 * J12, pz = gx * g[0] + gy * g[1] - f * iz2 * (J00 + J11) + 2 * f * iz2 * iz * (x * J02 + y * J12); for (let c = 0; c < 3; c++) D[c] = R[c] * px + R[3 + c] * py + R[6 + c] * pz;
    const al = proj[p + 7]; D[3] = g[5] * (1 - al) + opacReg * al * (1 - al); if (flatReg) { let m = 4; if (P[o + 5] < P[o + m]) m = 5; if (P[o + 6] < P[o + m]) m = 6; D[m] += flatReg * Math.exp(P[o + m]); }
    const G0 = 2 * (qy * (GR[1] + GR[3]) + qz * (GR[2] + GR[6]) - 2 * qx * (GR[4] + GR[8]) + qw * (GR[7] - GR[5])), G1 = 2 * (qx * (GR[1] + GR[3]) + qz * (GR[5] + GR[7]) - 2 * qy * (GR[0] + GR[8]) + qw * (GR[2] - GR[6])), G2 = 2 * (qx * (GR[2] + GR[6]) + qy * (GR[5] + GR[7]) - 2 * qz * (GR[0] + GR[4]) + qw * (GR[3] - GR[1])), G3 = 2 * (qz * (GR[3] - GR[1]) + qy * (GR[2] - GR[6]) + qx * (GR[7] - GR[5])), dt = G0 * qx + G1 * qy + G2 * qz + G3 * qw;
    D[8] = G0 - qx * dt; D[9] = G1 - qy * dt; D[10] = G2 - qz * dt; D[11] = G3 - qw * dt; D[12] = g[6]; D[13] = g[7]; D[14] = g[8];
    const m = i * 32; for (let c = 0; c < 16; c++) { if (!L[c] && c === 7) continue; const e = D[c], mm = (M[m + c] = 0.9 * M[m + c] + 0.1 * e), vv = (M[m + 16 + c] = 0.999 * M[m + 16 + c] + 0.001 * e * e); P[o + c] -= L[c] * mm * c1 / (Math.sqrt(vv * c2) + 1e-6); }
    for (let c = 4; c < 7; c++) P[o + c] = Math.min(maxLog, Math.max(-12, P[o + c])); P[o + 3] = Math.min(9, Math.max(-9, P[o + 3])); const ql = 1 / Math.hypot(P[o + 8], P[o + 9], P[o + 10], P[o + 11]); for (let c = 8; c < 12; c++) P[o + c] *= ql;
    S[4 * i] += Math.hypot(g[0], g[1]); S[4 * i + 1]++; S[4 * i + 2] = Math.max(S[4 * i + 2], Math.max(proj[p + 2], proj[p + 3]) / 3);
  }
}
