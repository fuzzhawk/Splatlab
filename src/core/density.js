// Budgeted density control shared by the GPU and CPU trainers. Packed layouts:
// params 16 f32: pos.xyz opacity | logscale.xyz - | quat.xyzw | rgb -     adam 32 f32: m[16] v[16]     stats 4 f32: gradSum count maxRadius -
import { logit, sigmoid } from './splat.js'; import { q2m, qnorm } from './math.js';
export function densify(f, adam, st, { t, extent, maxSplats, until, r, budgetScale = 1 }) {
  const n = f.length / 16, keep = [];
  for (let i = 0; i < n; i++) {
    const o = i * 16, big = Math.max(f[o + 4], f[o + 5], f[o + 6]), far = Math.hypot(f[o], f[o + 1], f[o + 2]) > extent * 3;
    if (sigmoid(f[o + 3]) < 0.02 || !Number.isFinite(f[o]) || (!far && Math.exp(big) > extent * 0.7)) continue;
    keep.push(i);
  }
  const goal = Math.round(Math.min(maxSplats, Math.max(n, maxSplats * Math.min(1, 0.15 + t / (until * 0.85))))), room = t < until ? Math.min(goal - keep.length, Math.ceil(keep.length * 0.35 * budgetScale)) : 0; let pick = new Set();
  if (room > 0) { const sc = new Float32Array(n); for (let i = 0; i < n; i++) sc[i] = st[4 * i + 1] > 0 ? st[4 * i] / st[4 * i + 1] : 0; pick = new Set(keep.filter((i) => sc[i] > 0).sort((a, b) => sc[b] - sc[a]).slice(0, room)); }
  const m = keep.length + pick.size, F = new Float32Array(m * 16), A = new Float32Array(m * 32); let k = 0;
  for (const i of keep) {
    const src = f.subarray(i * 16, i * 16 + 16); F.set(src, k * 16); A.set(adam.subarray(i * 32, i * 32 + 32), k * 32); const a = k++; if (!pick.has(i)) continue;
    F.set(src, k * 16); const b = k++, split = st[4 * i + 2] > 2.5, R = q2m(qnorm(src.subarray(8, 12))); // maxRadius = on-screen sigma in pixels
    for (const q of [a, b]) {
      const o = q * 16, z = [0, 1, 2].map((j) => Math.exp(src[4 + j]) * r.normal() * (split ? 0.9 : 0.4));
      if (split || q === b) for (let j = 0; j < 3; j++) F[o + j] += R[j * 3] * z[0] + R[j * 3 + 1] * z[1] + R[j * 3 + 2] * z[2];
      if (split) for (let j = 0; j < 3; j++) F[o + 4 + j] -= Math.log(1.6); else F[o + 3] = logit(Math.min(0.99, Math.max(0.01, 1 - Math.sqrt(1 - sigmoid(src[3])))));
      A.fill(0, q * 32, q * 32 + 32);
    }
  }
  return { params: F, adam: A, n: m };
}
export const learningRates = (t, extent, k = 1) => ({ pos: k * extent * 3.2e-4 * 0.02 ** t, scale: 0.007 * k, quat: 0.002 * k, opac: 0.04 * k, color: 0.008 * k });
