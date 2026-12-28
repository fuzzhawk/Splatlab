// Non-human auto-rig: grows a bone tree through the middle of any solid shape.
// Works fully automatically, or steered by pointers the user taps on the model.
import { add, dist, scale, sub, lerp3 } from '../core/math.js';
import { centreOf, flood, medial, nearestSolid, polyline, toCentre, trace } from './voxel.js';

/**
 * pointers: { root?: point, tips?: [point], joints?: [point] } in model space (surface taps are fine).
 * detail 0..1 controls how small a limb still gets its own chain; segments fixes bones per limb (0 = automatic).
 */
export function autoPuppet(V, { pointers = {}, detail = 0.5, segments = 0 } = {}) {
  const { solid, depth, cell, hi, lo } = V, size = Math.max(...hi.map((v, a) => v - lo[a])), notes = [], C = medial(V);
  let root;
  if (pointers.root) root = nearestSolid(V, toCentre(V, pointers.root)); else { let c = [0, 0, 0], n = 0, b = -1; for (let q = 0; q < solid.length; q++) if (solid[q]) { const p = centreOf(V, q), w = depth[q] ** 2; for (let a = 0; a < 3; a++) c[a] += w * p[a]; n += w; } c = c.map((v) => v / n); for (let q = 0; q < solid.length; q++) if (solid[q]) { const s = depth[q] * cell - 0.25 * dist(centreOf(V, q), c); if (b < 0 || s > b) { b = s; root = q; } } }
  const M = flood(V, [root], { cost: C }), used = new Map([[root, 0]]), nodes = [{ q: root, parent: -1, path: null }];
  const limbs = [];
  const attach = (tip) => { const path = trace(M.prev, tip); let k = path.findIndex((q) => used.has(q)); if (k < 0) k = path.length - 1; const own = path.slice(0, k + 1); own.forEach((q) => { if (!used.has(q)) used.set(q, limbs.length + 1); }); limbs.push({ tip, path: own.reverse() }); };
  const tipsIn = (pointers.tips || []).map((p) => { const q = nearestSolid(V, p); return M.dist[q] < Infinity ? q : null; }).filter((q) => q !== null);
  if (tipsIn.length < (pointers.tips || []).length) notes.push('Some pointers sit on a detached piece and were skipped.');
  tipsIn.sort((a, b) => M.dist[b] - M.dist[a]).forEach(attach);
  if (!tipsIn.length) { // repeatedly take the point farthest from the bones so far; stop when it is just body thickness
    for (let k = 0; k < 24; k++) {
      const g = flood(V, [...used.keys()]); let t = -1; for (let q = 0; q < solid.length; q++) if (g.dist[q] < Infinity && (t < 0 || g.dist[q] > g.dist[t])) t = q; if (t < 0) break;
      const p = trace(g.prev, t), base = p[p.length - 1], thick = depth[base] * cell, reach = g.dist[t] - thick; if (reach < size * (0.16 - 0.12 * detail) || g.dist[t] < thick * (2.1 - 0.7 * detail)) { if (g.dist[t] < size * 0.05) break; if (k > 0 || limbs.length) break; }
      attach(t);
    }
  }
  if (!limbs.length) { notes.push('No limbs stood out. Add limb-tip pointers and run again.'); }
  // --- turn paths into joints ---
  const J = [{ name: 'Root', parent: -1, pos: centreOf(V, root) }], at = new Map([[root, 0]]), pins = (pointers.joints || []).map((p) => toCentre(V, p)), pinned = new Set(), pathJoint = [];
  const mid = J[0].pos, cnt = {};
  limbs.forEach((l, li) => {
    const pl = polyline(V, l.path, 5), L = pl.length, startQ = l.path[0];
    // parent = nearest joint already placed along the owning limb, inserting one at the junction when needed
    let par = at.get(startQ); if (par === undefined) { const own = used.get(startQ), pj = pathJoint[own - 1]; if (pj) { const p0 = centreOf(V, startQ); let b = pj[0], bi = 0; pj.forEach((j, k) => { if (dist(J[j].pos, p0) < dist(J[b].pos, p0)) { b = j; bi = k; } }); if (dist(J[b].pos, p0) > Math.max(0.05 * size, depth[startQ] * cell * 0.8)) { const s0 = pj.s, d = pj.pl.P.reduce((m, p, k) => (dist(p, p0) < dist(pj.pl.P[m], p0) ? k : m), 0), sd = pj.pl.s[d]; let k = 0; while (k < s0.length - 1 && s0[k + 1] < sd) k++; const nj = { name: '', parent: pj[k], pos: pj.pl.at(sd) }; J.push(nj); const id = J.length - 1; if (pj[k + 1] !== undefined) J[pj[k + 1]].parent = id; pj.splice(k + 1, 0, id); s0.splice(k + 1, 0, sd); nj.limb = own - 1; b = id; } par = b; } else par = 0; }
    const skip = Math.min(L * 0.35, depth[startQ] * cell * 0.9); // first joint sits where the limb leaves the body
    const mine = pins.map((p, i) => { let b = 0; pl.P.forEach((x, k) => { if (dist(x, p) < dist(pl.P[b], p)) b = k; }); return { i, s: pl.s[b], d: dist(pl.P[b], p) }; }).filter((x) => x.d < Math.max(0.05 * size, depth[nearestSolid(V, pins[x.i])] * cell * 1.2) && x.s > L * 0.03 && x.s < L * 0.98);
    let S;
    if (mine.length) { S = mine.map((x) => { pinned.add(x.i); return x.s; }).sort((a, b) => a - b); if (S[0] > skip + 0.12 * L && li >= 0) S.unshift(skip); }
    else {
      const n = segments || Math.max(1, Math.min(6, Math.round((L - skip) / (0.17 * size)))); S = [skip];
      for (let k = 1; k < n; k++) S.push(skip + (L - skip) * k / n);
      for (let k = 1; k < S.length; k++) { // slide each joint to the sharpest bend nearby (knees, hocks, elbows)
        const w = (L - skip) / n * 0.4; let b = S[k], bv = 0.12; for (let s = S[k] - w; s <= S[k] + w; s += cell) { const e = 0.11 * size, a = sub(pl.at(s), pl.at(s - e)), c = sub(pl.at(s + e), pl.at(s)), la = Math.hypot(...a), lc = Math.hypot(...c); if (la < e * 0.3 || lc < e * 0.3) continue; const t = 1 - (a[0] * c[0] + a[1] * c[1] + a[2] * c[2]) / la / lc; if (t > bv) { bv = t; b = s; } } S[k] = b; }
    }
    const tip = pl.P[pl.P.length - 1], d = sub(tip, mid), ad = d.map(Math.abs), low = tip[1] < lo[1] + 0.12 * (hi[1] - lo[1]) && pl.P[0][1] - tip[1] > 0.25 * L;
    const side = Math.abs(d[0]) > 0.04 * size ? (d[0] > 0 ? '.L' : '.R') : '', kind = low ? 'Leg' : ad[1] > Math.max(ad[0], ad[2]) ? (d[1] > 0 ? 'Top' : 'Under') : ad[2] >= ad[0] ? (d[2] > 0 ? 'Front' : 'Tail') : 'Limb', fb = low || kind === 'Limb' ? (d[2] > 0.12 * size ? 'Front' : d[2] < -0.12 * size ? 'Back' : '') : ''; let base = kind + fb; const key = base + side; cnt[key] = (cnt[key] || 0) + 1; if (cnt[key] > 1) base += String.fromCharCode(64 + cnt[key]);
    const ids = []; S.forEach((s, k) => { J.push({ name: `${base}${k + 1}${side}`, parent: k ? ids[k - 1] : par, pos: pl.at(s), limb: li }); ids.push(J.length - 1); at.set(l.path[pl.s.reduce((m, v, i) => (Math.abs(v - s) < Math.abs(pl.s[m] - s) ? i : m), 0)], J.length - 1); });
    J[ids[ids.length - 1]].tail = tip; ids.s = [...S]; ids.pl = pl; pathJoint.push(ids);
  });
  J.forEach((j) => { if (!j.name) { let k = 1; while (J.some((q) => q.name === `Spine${k}`)) k++; j.name = `Spine${k}`; } delete j.limb; });
  pins.forEach((p, i) => { if (pinned.has(i)) return; let b = 0; J.forEach((j, k) => { if (dist(j.pos, p) < dist(J[b].pos, p)) b = k; }); J.push({ name: `Point${i + 1}`, parent: b, pos: p }); });
  const rig = { type: 'puppet', joints: J }; // parents may follow children after junction inserts
  const seen = [], go = (i) => { seen.push(i); J.forEach((j, k) => { if (j.parent === i) go(k); }); }; go(0); const m = new Map(seen.map((v, i) => [v, i])); rig.joints = seen.map((i) => ({ ...J[i], parent: J[i].parent < 0 ? -1 : m.get(J[i].parent) }));
  if (!rig.joints[0].tail) { const r = rig.joints[0].pos; rig.joints[0].tail = add(r, [0, 0.12 * size, 0]); }
  return { rig, notes };
}
export { lerp3, scale };
