import { allocSplats, logit, meanNeighbourDistance } from './splat.js';
import { rng, mtv3 } from './math.js';

/** Build the starting cloud from SfM points plus a coarse far shell that soaks up the background. */
export function initSplats(points, cams, { extra = 1, shell = 1500, seed = 1 } = {}) {
  const r = rng(seed), np = points.length, m = np * (1 + extra), n = m + shell, s = allocSplats(n);
  const p0 = new Float32Array(np * 3); points.forEach((p, i) => p0.set(p.p, 3 * i));
  const nd = meanNeighbourDistance(p0, np), med = Float32Array.from(nd).sort()[np >> 1] || 0.05;
  let k = 0;
  for (let c = 0; c <= extra; c++) for (let i = 0; i < np; i++, k++) {
    const d = Math.min(nd[i], med * 8);
    for (let a = 0; a < 3; a++) { s.pos[3 * k + a] = p0[3 * i + a] + (c ? r.normal() * d * 0.6 : 0); s.color[3 * k + a] = points[i].c ? points[i].c[a] : 0.5; s.scale[3 * k + a] = Math.log(Math.max(1e-5, d * 0.6)); }
    s.quat[4 * k + 3] = 1; s.opacity[k] = logit(c ? 0.1 : 0.2);
  }
  let R = 0; for (const c of cams) if (c) R = Math.max(R, Math.hypot(...mtv3(c.R, c.t))); R = R * 4 + 1;
  for (let i = 0; i < shell; i++, k++) {
    const y = 1 - 2 * (i + 0.5) / shell, q = Math.sqrt(1 - y * y), t = i * 2.399963;
    s.pos.set([R * q * Math.cos(t), R * y, R * q * Math.sin(t)], 3 * k); s.color.fill(0.5, 3 * k, 3 * k + 3); s.scale.fill(Math.log(R * 1.8 / Math.sqrt(shell)), 3 * k, 3 * k + 3); s.quat[4 * k + 3] = 1; s.opacity[k] = logit(0.3);
  }
  return s;
}
