// Smooth skin weights by geodesic voxel binding (Dionne & de Lasa 2013): distance is measured through the
// solid, so a hand resting near a hip never sticks to it, and scan holes don't matter.
import { flood, nearestSolid, centreOf } from './voxel.js';
import { tailOf } from './skeleton.js';

export function smoothBind(mesh, V, rig, { falloff = 0.25, smooth = 3, onProgress = () => {} } = {}) {
  const nv = mesh.pos.length / 3, size = Math.max(...V.hi.map((v, a) => v - V.lo[a])), vox = new Int32Array(nv), off = new Float32Array(nv), nb = rig.joints.length;
  for (let i = 0; i < nv; i++) { const p = [mesh.pos[3 * i], mesh.pos[3 * i + 1], mesh.pos[3 * i + 2]], q = nearestSolid(V, p), c = centreOf(V, q); vox[i] = q; off[i] = Math.hypot(c[0] - p[0], c[1] - p[1], c[2] - p[2]); }
  const J = new Uint16Array(nv * 4), W = new Float32Array(nv * 4), end = (j) => /_End$/.test(rig.joints[j].name);
  const segs = rig.joints.map((j, i) => { const kids = rig.joints.filter((k) => k.parent === i), T = kids.length > 1 && !j.main ? kids.map((k) => k.pos.map((v, a) => j.pos[a] + 0.35 * (v - j.pos[a]))) : [tailOf(rig, i)]; return T.map((t) => [j.pos, t]); });
  const D = new Float32Array(nv), acc = rig.joints.map(() => null);
  for (let b = 0; b < nb; b++) {
    onProgress('Skinning', b / nb); if (end(b)) continue; const src = new Set(); for (const [a, t] of segs[b]) { const L = Math.hypot(...a.map((v, k) => v - t[k])), n = Math.max(1, Math.ceil(L / V.cell)); for (let k = 0; k <= n; k++) { if (k === n && n > 2) break; src.add(nearestSolid(V, a.map((v, q) => v + (t[q] - v) * k / n))); } }
    const { dist } = flood(V, [...src]); acc[b] = new Float32Array(nv); for (let i = 0; i < nv; i++) { const d = (dist[vox[i]] + off[i]) / size; acc[b][i] = d < Infinity ? 1 / ((1 - falloff) * d * 0.6 + falloff * d * d + 2e-3) ** 4 : 0; }
  }
  // normalise, then relax over the surface so creases bend smoothly
  const S = new Float32Array(nv); for (const a of acc) if (a) for (let i = 0; i < nv; i++) S[i] += a[i];
  for (let i = 0; i < nv; i++) if (!(S[i] > 0)) { let b = 0, bd = Infinity; rig.joints.forEach((j, k) => { if (end(k)) return; const d = Math.hypot(j.pos[0] - mesh.pos[3 * i], j.pos[1] - mesh.pos[3 * i + 1], j.pos[2] - mesh.pos[3 * i + 2]); if (d < bd) { bd = d; b = k; } }); acc[b][i] = 1; S[i] = 1; }
  for (const a of acc) if (a) for (let i = 0; i < nv; i++) a[i] /= S[i];
  const weld = new Map(), id = new Int32Array(nv); for (let i = 0; i < nv; i++) { const k = `${mesh.pos[3 * i].toFixed(6)},${mesh.pos[3 * i + 1].toFixed(6)},${mesh.pos[3 * i + 2].toFixed(6)}`; if (!weld.has(k)) weld.set(k, weld.size); id[i] = weld.get(k); }
  const m = weld.size, rep = new Int32Array(m); for (let i = 0; i < nv; i++) rep[id[i]] = i;
  for (const a of acc) { if (!a) continue; let c = new Float32Array(m); for (let i = 0; i < m; i++) c[i] = a[rep[i]]; for (let it = 0; it < smooth; it++) { const s = new Float32Array(m), n = new Float32Array(m); for (let t = 0; t < mesh.idx.length; t += 3) for (let e = 0; e < 3; e++) { const x = id[mesh.idx[t + e]], y = id[mesh.idx[t + (e + 1) % 3]]; s[x] += c[y]; s[y] += c[x]; n[x]++; n[y]++; } for (let i = 0; i < m; i++) if (n[i]) c[i] = 0.5 * c[i] + 0.5 * s[i] / n[i]; } for (let i = 0; i < nv; i++) a[i] = c[id[i]]; }
  for (let i = 0; i < nv; i++) { const b = [0, 0, 0, 0], w = [0, 0, 0, 0]; for (let k = 0; k < nb; k++) { if (!acc[k]) continue; const v = acc[k][i]; if (v <= w[3]) continue; let q = 3; while (q && w[q - 1] < v) { w[q] = w[q - 1]; b[q] = b[q - 1]; q--; } w[q] = v; b[q] = k; } for (let k = 1; k < 4; k++) if (w[k] < 0.02) w[k] = 0; const s = w[0] + w[1] + w[2] + w[3] || 1; for (let k = 0; k < 4; k++) { J[4 * i + k] = w[k] ? b[k] : 0; W[4 * i + k] = w[k] / s; } if (!w[0]) W[4 * i] = 1; }
  return { j: J, w: W, D: D && undefined };
}
/** Weight brush: pull vertices inside a sphere towards one bone (amount > 0) or away from it. */
export function paintWeights(mesh, weights, bone, centre, radius, amount) {
  const nv = mesh.pos.length / 3; for (let i = 0; i < nv; i++) { const d = Math.hypot(mesh.pos[3 * i] - centre[0], mesh.pos[3 * i + 1] - centre[1], mesh.pos[3 * i + 2] - centre[2]) / radius; if (d >= 1) continue; const f = amount * (1 - d * d) ** 2, o = 4 * i; let s = -1; for (let k = 0; k < 4; k++) if (weights.j[o + k] === bone && weights.w[o + k] > 0) s = k;
    if (s < 0) { if (f <= 0) continue; s = 0; for (let k = 1; k < 4; k++) if (weights.w[o + k] < weights.w[o + s]) s = k; weights.j[o + s] = bone; weights.w[o + s] = 0; } const old = weights.w[o + s], nw = Math.max(0, Math.min(1, old + f)), rest = 1 - old; if (rest < 1e-6 && f < 0) continue; weights.w[o + s] = nw; for (let k = 0; k < 4; k++) if (k !== s) weights.w[o + k] *= rest > 1e-6 ? (1 - nw) / rest : 0; const sum = weights.w[o] + weights.w[o + 1] + weights.w[o + 2] + weights.w[o + 3] || 1; for (let k = 0; k < 4; k++) weights.w[o + k] /= sum; }
}
