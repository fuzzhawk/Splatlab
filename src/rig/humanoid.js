// Humanoid auto-rig: read body landmarks off the voxel model, then build a Mixamo-style skeleton from them.
import { add, sub, scale, norm, dot, len, lerp3, qaxis, qrot } from '../core/math.js';
import { centreOf, flood, medial, nearestSolid, polyline, toCentre, trace, voxelise } from './voxel.js';

export const MARKERS = ['headTop', 'chin', 'groin', 'shoulderL', 'elbowL', 'wristL', 'handL', 'shoulderR', 'elbowR', 'wristR', 'handR', 'kneeL', 'ankleL', 'toeL', 'kneeR', 'ankleR', 'toeR'];

/** Yaw (radians about +Y) that turns the figure to face +Z with its arms along X. */
export function findFacing(V) {
  const { solid, dims: [nx, ny, nz], lo, hi } = V, H = hi[1] - lo[1]; let sx = 0, sz = 0, sxx = 0, sxz = 0, szz = 0, n = 0;
  for (let q = 0; q < solid.length; q++) if (solid[q]) { const p = centreOf(V, q); if (p[1] < lo[1] + 0.45 * H) continue; sx += p[0]; sz += p[2]; sxx += p[0] * p[0]; sxz += p[0] * p[2]; szz += p[2] * p[2]; n++; }
  sx /= n; sz /= n; const a = sxx / n - sx * sx, b = sxz / n - sx * sz, c = szz / n - sz * sz, th = 0.5 * Math.atan2(2 * b, a - c); // direction of widest spread
  const lat = [Math.cos(th), 0, Math.sin(th)], f = [-lat[2], 0, lat[0]]; let foot = 0, fn = 0, leg = 0, ln = 0;
  for (let q = 0; q < solid.length; q++) if (solid[q]) { const p = centreOf(V, q), h = (p[1] - lo[1]) / H, d = dot(p, f); if (h < 0.045) { foot += d; fn++; } else if (h > 0.09 && h < 0.16) { leg += d; ln++; } }
  const s = foot / Math.max(1, fn) - leg / Math.max(1, ln), fw = s >= 0 ? f : scale(f, -1);
  return { yaw: Math.atan2(-fw[0], fw[2]), sure: Math.abs(s) > 0.012 * H }; // rotating by yaw about +Y takes fw to +Z
}

/** Landmarks for an upright figure facing +Z (character's left = +X). Accepts T-, A- and relaxed poses. */
export function findLandmarks(V) {
  const { solid, dims: [nx, ny, nz], lo, hi, cell, st, depth } = V, H = hi[1] - lo[1], y0 = lo[1], M = {}, notes = [];
  const J = (h) => Math.max(1, Math.min(ny - 2, Math.floor((y0 + h * H - V.o[1]) / cell)));
  const slice = (j) => { const lab = new Int32Array(nx * nz), out = []; for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) { if (lab[k * nx + i] || !solid[i + j * st[1] + k * st[2]]) continue; const id = out.length + 1, s = [k * nx + i]; lab[s[0]] = id; const c = { n: 0, x: 0, z: 0, x0: 1e9, x1: -1e9, z0: 1e9, z1: -1e9, q: [] }; while (s.length) { const p = s.pop(), a = p % nx, b = (p / nx) | 0, X = V.o[0] + (a + 0.5) * cell, Z = V.o[2] + (b + 0.5) * cell; c.n++; c.x += X; c.z += Z; c.x0 = Math.min(c.x0, X); c.x1 = Math.max(c.x1, X); c.z0 = Math.min(c.z0, Z); c.z1 = Math.max(c.z1, Z); c.q.push(a + j * st[1] + b * st[2]); for (const [d, e] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const u = a + d, w = b + e, r = w * nx + u; if (u >= 0 && w >= 0 && u < nx && w < nz && !lab[r] && solid[u + j * st[1] + w * st[2]]) { lab[r] = id; s.push(r); } } } c.x /= c.n; c.z /= c.n; out.push(c); } return out; };
  const Y = (j) => V.o[1] + (j + 0.5) * cell;
  // body midline from the torso
  const torso = slice(J(0.6)).sort((a, b) => b.n - a.n)[0]; const mid = torso ? torso.x : (lo[0] + hi[0]) / 2;
  // --- legs: follow the two columns upwards until they merge ---
  let start = null; for (const h of [0.12, 0.16, 0.2, 0.08]) { const c = slice(J(h)).filter((s) => s.n > 3), L = c.filter((s) => s.x > mid).sort((a, b) => b.n - a.n)[0], R = c.filter((s) => s.x <= mid).sort((a, b) => b.n - a.n)[0]; if (L && R) { start = [J(h), L, R]; break; } }
  const legs = new Uint8Array(solid.length), track = { L: [], R: [] }; let crotch = null;
  if (start) {
    let [j, L, R] = start; for (let k = j; k > 0; k--) { for (const s of slice(k)) for (const q of s.q) legs[q] = 1; }
    for (; j < J(0.62); j++) { const c = slice(j), pick = (p) => c.reduce((b, s) => { const g = Math.max(0, s.x0 - p.x, p.x - s.x1) + Math.max(0, s.z0 - p.z, p.z - s.z1) + 0.2 * Math.hypot(s.x - p.x, s.z - p.z); return !b || g < b.g ? { s, g } : b; }, null)?.s, l = pick(L), r = pick(R); if (!l || !r) break; if (l === r) { crotch = Y(j); break; } track.L.push([Y(j), l]); track.R.push([Y(j), r]); for (const q of [...l.q, ...r.q]) legs[q] = 1; L = l; R = r; }
  }
  if (!crotch || crotch < y0 + 0.2 * H) { crotch = y0 + 0.47 * H; notes.push('Legs look joined, so the groin and knees are estimated.'); }
  const at = (T, y, side) => { let b = null; for (const [yy, s] of T) if (!b || Math.abs(yy - y) < Math.abs(b[0] - y)) b = [yy, s]; return b && Math.abs(b[0] - y) < 0.06 * H ? [b[1].x, y, b[1].z] : [mid + side * 0.06 * H, y, torso ? torso.z : 0]; };
  M.groin = [mid, crotch, torso ? torso.z : 0];
  const hipY = crotch + 0.06 * H, ankY = y0 + Math.min(0.055 * H, 0.12 * (crotch - y0));
  for (const [s, side] of [['L', 1], ['R', -1]]) {
    M['knee' + s] = at(track[s], ankY + 0.5 * (hipY - ankY), side); const an = at(track[s], y0 + 0.12 * H, side); M['ankle' + s] = [an[0], ankY, an[2]];
    let toe = null; for (let j = 1; j <= J(0.05); j++) for (const c of slice(j)) for (const q of c.q) { const p = centreOf(V, q); if ((p[0] - mid) * side > 0 && Math.abs(p[0] - an[0]) < 0.12 * H && (!toe || p[2] > toe[2])) toe = p; }
    M['toe' + s] = toe && toe[2] > an[2] + 0.03 * H ? [toe[0], y0 + 0.02 * H, toe[2]] : [an[0], y0 + 0.02 * H, an[2] + 0.12 * H];
  }
  // --- head & neck: narrowest central slice above the shoulders ---
  M.headTop = [mid, hi[1], torso ? torso.z : 0]; const top = slice(J(0.95)).sort((a, b) => Math.abs(a.x - mid) - Math.abs(b.x - mid))[0]; if (top) M.headTop = [top.x, hi[1], top.z];
  let neck = null; for (let j = J(0.74); j <= J(0.93); j++) { const c = slice(j).filter((s) => s.x0 <= mid + 0.03 * H && s.x1 >= mid - 0.03 * H).sort((a, b) => b.n - a.n)[0]; if (c && (!neck || c.n < neck.c.n)) neck = { c, y: Y(j) }; }
  if (!neck || neck.y > y0 + 0.92 * H) { neck = { y: y0 + 0.84 * H, c: { x: mid, z: torso ? torso.z : 0 } }; notes.push('No clear neck, so the chin is estimated.'); }
  M.chin = [neck.c.x, neck.y + 0.015 * H, neck.c.z];
  // --- arms: farthest reach from the chest on each side, ignoring legs and head ---
  const chestY = crotch + 0.62 * (neck.y - crotch), chest = nearestSolid(V, [mid, chestY, torso ? torso.z : 0]), ok = (q) => !legs[q], g = flood(V, [chest], { allowed: ok }), m = flood(V, [chest], { cost: medial(V), allowed: ok });
  for (const [s, side] of [['L', 1], ['R', -1]]) {
    let tip = -1; for (let q = 0; q < solid.length; q++) if (g.dist[q] < Infinity) { const p = centreOf(V, q); if ((p[0] - mid) * side < 0.03 * H || p[1] > neck.y || p[1] < y0 + 0.2 * H) continue; if (tip < 0 || g.dist[q] > g.dist[tip]) tip = q; }
    const reach = tip < 0 ? 0 : Math.hypot(...sub(centreOf(V, tip), centreOf(V, chest)));
    if (tip < 0 || reach < 0.2 * H) { notes.push(`${side > 0 ? 'Left' : 'Right'} arm is not separate from the body. Drag its markers into place.`); const sh = [mid + side * 0.1 * H, neck.y - 0.03 * H, M.groin[2]]; M['shoulder' + s] = sh; M['elbow' + s] = add(sh, [side * 0.03 * H, -0.17 * H, 0]); M['wrist' + s] = add(sh, [side * 0.05 * H, -0.31 * H, 0]); M['hand' + s] = add(sh, [side * 0.05 * H, -0.41 * H, 0]); continue; }
    const pl = polyline(V, trace(m.prev, tip), 8), rad = pl.P.map((p) => depth[nearestSolid(V, p)] * cell), half = rad.slice(Math.floor(rad.length * 0.15), Math.floor(rad.length * 0.5)).sort((a, b) => a - b), ra = Math.max(cell, half[half.length >> 1] || cell);
    // the arm ends where the path sinks into the much thicker torso
    let e = pl.P.length - 1; for (let i = Math.floor(pl.P.length * 0.35); i < pl.P.length; i++) if (rad[i] > 1.75 * ra + 0.5 * cell || (pl.P[i][0] - mid) * side < 0.075 * H) { e = i; break; }
    const L = pl.s[e]; M['hand' + s] = pl.P[0]; { const a = pl.at(L * 0.58), b = pl.at(L * 0.82); M['shoulder' + s] = lerp3(pl.at(L), add(a, scale(sub(b, a), 0.42 / 0.24)), 0.8); } // extend the upper-arm line: the raw path sags towards the chest
    M['elbow' + s] = pl.at(L * 0.575); M['wrist' + s] = pl.at(L * 0.26);
  }
  if (Math.abs(M.handL[1] - M.handR[1]) > 0.2 * H) notes.push('Arms are at different heights. Check the wrist and elbow markers.');
  return { markers: M, notes };
}

/** Joint layout from landmarks. Pure function: dragging a marker just calls this again. */
export function humanoidFromMarkers(M) {
  const up = sub(M.chin, M.groin), torso = len(up), u = norm(up), H = M.headTop[1] - Math.min(M.ankleL[1], M.ankleR[1]), J = [], j = (name, parent, pos, o = {}) => { J.push({ name, parent: J.findIndex((k) => k.name === parent), pos, ...o }); };
  const hips = add(M.groin, scale(u, 0.25 * torso)), nb = lerp3(M.groin, M.chin, 0.93);
  const z = (p, c, t) => [p[0], p[1], p[2] + (c[2] - p[2]) * t];
  j('Hips', '', hips, { main: 'Spine' }); j('Spine', 'Hips', lerp3(hips, nb, 0.17)); j('Spine1', 'Spine', lerp3(hips, nb, 0.4)); j('Spine2', 'Spine1', lerp3(hips, nb, 0.64), { main: 'Neck' }); j('Neck', 'Spine2', nb); const head = add(M.chin, scale(sub(M.headTop, M.chin), 0.08)); j('Head', 'Neck', head, { tail: M.headTop }); j('HeadTop_End', 'Head', M.headTop);
  for (const [n, s] of [['Left', 'L'], ['Right', 'R']]) {
    const sh = M['shoulder' + s], c = lerp3(hips, nb, 0.9); j(n + 'Shoulder', 'Spine2', lerp3([c[0], sh[1] * 0.5 + c[1] * 0.5, c[2]], sh, 0.28)); j(n + 'Arm', n + 'Shoulder', sh); j(n + 'ForeArm', n + 'Arm', M['elbow' + s]); j(n + 'Hand', n + 'ForeArm', M['wrist' + s], { tail: M['hand' + s] });
  }
  for (const [n, s] of [['Left', 'L'], ['Right', 'R']]) {
    const k = M['knee' + s], a = M['ankle' + s], t = M['toe' + s], hx = M.groin[0] + (k[0] - M.groin[0]) * 0.85; j(n + 'UpLeg', 'Hips', [hx, hips[1] - 0.033 * H, z(hips, k, 0.35)[2]]); j(n + 'Leg', n + 'UpLeg', k); j(n + 'Foot', n + 'Leg', a); j(n + 'ToeBase', n + 'Foot', lerp3([a[0], t[1], a[2]], t, 0.68), { tail: t });
  }
  return { type: 'humanoid', joints: J, markers: M };
}

/** Full auto: returns the rig in model space plus the yaw needed to face +Z (apply with transformMesh/transformRig). */
export function autoHumanoid(pos, idx, { res = 110 } = {}) {
  const V0 = voxelise(pos, idx, 64), { yaw, sure } = findFacing(V0), q = qaxis([0, 1, 0], yaw), p = new Float32Array(pos.length); for (let i = 0; i < pos.length; i += 3) p.set(qrot(q, pos.subarray(i, i + 3)), i);
  const V = voxelise(p, idx, res), { markers, notes } = findLandmarks(V); if (!sure) notes.push('Front and back look alike. If the model faces backwards, tap Flip facing.');
  return { rig: humanoidFromMarkers(markers), q, V, notes };
}
export { toCentre };
