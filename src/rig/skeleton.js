// Skeleton data model + editing operations. A rig is { type, joints: [{ name, parent, pos, tail, motion? }] }, parents before children.
// motion (mechanical): { type: 'fixed'|'hinge'|'spin'|'slide'|'ball', axis: [x,y,z], min, max } in degrees or model units.
import { add, sub, scale, norm, cross, dot, len, lerp3, qnorm, qmul, qinv, qrot, qbetween, m2q, qaxis } from '../core/math.js';

export const PRESETS = {
  mixamo: { label: 'Mixamo / Rokoko', map: (n) => 'mixamorig:' + n },
  humanik: { label: 'MotionBuilder (HumanIK)', map: (n) => ({ Spine1: 'Spine1', HeadTop_End: 'HeadEnd' }[n] || n) },
  unreal: { label: 'Unreal mannequin', map: (n) => ({ Hips: 'pelvis', Spine: 'spine_01', Spine1: 'spine_02', Spine2: 'spine_03', Neck: 'neck_01', Head: 'head', LeftShoulder: 'clavicle_l', LeftArm: 'upperarm_l', LeftForeArm: 'lowerarm_l', LeftHand: 'hand_l', RightShoulder: 'clavicle_r', RightArm: 'upperarm_r', RightForeArm: 'lowerarm_r', RightHand: 'hand_r', LeftUpLeg: 'thigh_l', LeftLeg: 'calf_l', LeftFoot: 'foot_l', LeftToeBase: 'ball_l', RightUpLeg: 'thigh_r', RightLeg: 'calf_r', RightFoot: 'foot_r', RightToeBase: 'ball_r' }[n] || n) },
  blender: { label: 'Blender (.L / .R)', map: (n) => { const m = /^(Left|Right)(.+)$/.exec(n); return m ? `${m[2]}.${m[1][0]}` : n; } },
};
export const exportName = (n, preset) => (PRESETS[preset] ? PRESETS[preset].map(n) : n);
export const childrenOf = (rig, i) => rig.joints.map((_, k) => k).filter((k) => rig.joints[k].parent === i);
export const cloneRig = (r) => JSON.parse(JSON.stringify(r));

/** End point of a bone for drawing, weighting and export. */
export function tailOf(rig, i) {
  const j = rig.joints[i], c = childrenOf(rig, i); if (j.main != null) { const k = rig.joints.findIndex((q) => q.name === j.main && q.parent === i); if (k >= 0) return rig.joints[k].pos; }
  if (c.length === 1) return rig.joints[c[0]].pos; if (j.tail) return j.tail; if (c.length) return scale(c.reduce((a, k) => add(a, rig.joints[k].pos), [0, 0, 0]), 1 / c.length);
  const p = j.parent >= 0 ? rig.joints[j.parent].pos : add(j.pos, [0, -1, 0]); return add(j.pos, scale(sub(j.pos, p), 0.5));
}
/** Sort so parents precede children; fixes indices. */
export function reorder(rig) { const o = [], seen = new Set(), go = (i) => { seen.add(i); o.push(i); rig.joints.forEach((j, k) => { if (j.parent === i) go(k); }); }; rig.joints.forEach((j, i) => { if (j.parent < 0) go(i); }); const m = new Map(o.map((v, i) => [v, i])); rig.joints = o.map((i) => ({ ...rig.joints[i], parent: rig.joints[i].parent < 0 ? -1 : m.get(rig.joints[i].parent) })); return m; }
export const uniqueName = (rig, base) => { let n = base, k = 1; while (rig.joints.some((j) => j.name === n)) n = `${base}_${++k}`; return n; };
export function addChild(rig, i, pos) { const j = rig.joints[i], name = uniqueName(rig, `${j ? j.name.replace(/_\d+$/, '') : 'Bone'}_2`); rig.joints.push({ name, parent: i, pos: [...pos], ...(rig.type === 'mechanical' ? { motion: { type: 'hinge', axis: [1, 0, 0], min: -45, max: 45 } } : {}) }); return rig.joints.length - 1; }
export function splitBone(rig, i) { const p = rig.joints[i].parent; if (p < 0) return -1; const n = { name: uniqueName(rig, rig.joints[p].name + '_mid'), parent: p, pos: lerp3(rig.joints[p].pos, rig.joints[i].pos, 0.5) }; if (rig.joints[p].main === rig.joints[i].name) rig.joints[p].main = n.name; rig.joints.push(n); rig.joints[i].parent = rig.joints.length - 1; const m = reorder(rig); return m.get(m.size - 1); }
export function removeJoint(rig, i) { if (rig.joints.length < 2) return; const p = rig.joints[i].parent, kids = childrenOf(rig, i); kids.forEach((k, a) => { rig.joints[k].parent = p < 0 ? (a ? kids[0] : -1) : p; }); rig.joints.splice(i, 1); rig.joints.forEach((j) => { if (j.parent > i) j.parent--; }); reorder(rig); }
export function reparent(rig, i, p) { for (let q = p; q >= 0; q = rig.joints[q].parent) if (q === i) return false; rig.joints[i].parent = p; reorder(rig); return true; }
export const mirrorName = (n) => (/^Left/.test(n) ? n.replace(/^Left/, 'Right') : /^Right/.test(n) ? n.replace(/^Right/, 'Left') : /\.L$/.test(n) ? n.replace(/\.L$/, '.R') : /\.R$/.test(n) ? n.replace(/\.R$/, '.L') : null);
/** Copy one side's joint positions (and missing joints) to the other across the plane x = cx. from: 'L' (+x) | 'R'. */
export function mirrorRig(rig, from = 'L', cx = 0) {
  const isSrc = (n) => (from === 'L' ? /^Left|\.L$/.test(n) : /^Right|\.R$/.test(n)), f = (p) => p && [2 * cx - p[0], p[1], p[2]], at = (n) => rig.joints.findIndex((j) => j.name === n);
  for (const j of [...rig.joints]) { if (!isSrc(j.name)) continue; const m = mirrorName(j.name); let k = at(m); if (k < 0) { const pn = rig.joints[j.parent]?.name; const pp = pn ? (isSrc(pn) ? at(mirrorName(pn)) : at(pn)) : -1; rig.joints.push({ name: m, parent: pp }); k = rig.joints.length - 1; } rig.joints[k].pos = f(j.pos); if (j.tail) rig.joints[k].tail = f(j.tail); if (j.motion) rig.joints[k].motion = { ...j.motion, axis: [j.motion.axis[0], -j.motion.axis[1], -j.motion.axis[2]] }; }
  reorder(rig);
}

/** World rest orientation of every joint: +Y runs down the bone, roll kept towards +Z (or the hinge axis on X). */
export function restRotations(rig) {
  return rig.joints.map((j, i) => {
    let y = sub(tailOf(rig, i), j.pos); y = len(y) < 1e-7 ? [0, 1, 0] : norm(y);
    if (j.motion && j.motion.type !== 'fixed' && j.motion.type !== 'ball') { let x = norm(j.motion.axis); let yy = sub(y, scale(x, dot(x, y))); if (len(yy) < 0.05) { yy = Math.abs(x[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1]; yy = sub(yy, scale(x, dot(x, yy))); } yy = norm(yy); const z = cross(x, yy); return m2q([x[0], yy[0], z[0], x[1], yy[1], z[1], x[2], yy[2], z[2]]); }
    let z = Math.abs(y[2]) > 0.95 ? [0, 1, 0] : [0, 0, 1]; z = norm(sub(z, scale(y, dot(z, y)))); const x = cross(y, z); return m2q([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]);
  });
}
export function localTransforms(rig) { const W = restRotations(rig); return rig.joints.map((j, i) => (j.parent < 0 ? { t: j.pos, q: W[i] } : { t: qrot(qinv(W[j.parent]), sub(j.pos, rig.joints[j.parent].pos)), q: qnorm(qmul(qinv(W[j.parent]), W[i])) })); }

/** Forward kinematics with world-space deltas D[i] (rotation of each joint relative to rest). Returns posed joint positions. */
export function posed(rig, D, rootMove = [0, 0, 0], slide = null) { const P = []; rig.joints.forEach((j, i) => { let p = j.parent < 0 ? add(j.pos, rootMove) : add(P[j.parent], qrot(D[j.parent], sub(j.pos, rig.joints[j.parent].pos))); if (slide?.[i]) p = add(p, qrot(j.parent < 0 ? [0, 0, 0, 1] : D[j.parent], slide[i])); P.push(p); }); return P; }
/** Linear blend skinning on the CPU. */
export function skin(mesh, rig, weights, D, P) {
  const n = mesh.pos.length / 3, pos = new Float32Array(n * 3), nrm = new Float32Array(n * 3), tan = mesh.tan ? mesh.tan.slice() : null;
  for (let v = 0; v < n; v++) { const p = [0, 0, 0], m = [0, 0, 0], t = [0, 0, 0]; for (let k = 0; k < 4; k++) { const w = weights.w[4 * v + k]; if (!w) continue; const j = weights.j[4 * v + k], a = qrot(D[j], sub([mesh.pos[3 * v], mesh.pos[3 * v + 1], mesh.pos[3 * v + 2]], rig.joints[j].pos)), b = qrot(D[j], mesh.nrm.subarray(3 * v, 3 * v + 3)); for (let c = 0; c < 3; c++) { p[c] += w * (a[c] + P[j][c]); m[c] += w * b[c]; } if (tan) { const c = qrot(D[j], tan.subarray(4 * v, 4 * v + 3)); for (let e = 0; e < 3; e++) t[e] += w * c[e]; } } pos.set(p, 3 * v); nrm.set(norm(m), 3 * v); if (tan) tan.set(norm(t), 4 * v); }
  return { ...mesh, pos, nrm, ...(tan ? { tan } : {}) };
}
/** Re-pose a humanoid into a clean T-pose and make that the new rest pose. */
export function toTPose(mesh, rig, weights) {
  const goal = {}; for (const [s, x] of [['Left', 1], ['Right', -1]]) { for (const b of ['Arm', 'ForeArm', 'Hand']) goal[s + b] = [x, 0, 0]; for (const b of ['UpLeg', 'Leg']) goal[s + b] = [0, -1, 0]; }
  const D = []; rig.joints.forEach((j, i) => { const g = goal[j.name], up = j.parent < 0 ? [0, 0, 0, 1] : D[j.parent]; if (g) { const cur = norm(sub(tailOf(rig, i), j.pos)); D.push(qbetween(cur, g)); } else D.push(/Foot|Toe/.test(j.name) || /Hips|Spine|Neck|Head|Shoulder/.test(j.name) ? [0, 0, 0, 1] : up); });
  const P = posed(rig, D), out = skin(mesh, rig, weights, D, P), r = cloneRig(rig); r.joints.forEach((j, i) => { if (j.tail) j.tail = add(P[i], qrot(D[i], sub(j.tail, j.pos))); j.pos = P[i]; }); r.tpose = true;
  return { mesh: out, rig: r };
}
/** Rigidly move rig + mesh: used to face characters towards +Z with feet on the ground. */
export function transformRig(rig, q, t) { const r = cloneRig(rig), f = (p) => add(qrot(q, p), t); r.joints.forEach((j) => { j.pos = f(j.pos); if (j.tail) j.tail = f(j.tail); if (j.motion) j.motion.axis = qrot(q, j.motion.axis); }); if (r.markers) for (const k in r.markers) r.markers[k] = f(r.markers[k]); return r; }
export function transformMesh(m, q, t) { const o = { ...m, pos: m.pos.slice(), nrm: m.nrm.slice(), tan: m.tan?.slice() }; for (let i = 0; i < m.pos.length; i += 3) { o.pos.set(add(qrot(q, m.pos.subarray(i, i + 3)), t), i); o.nrm.set(qrot(q, m.nrm.subarray(i, i + 3)), i); } if (o.tan) for (let i = 0; i < o.tan.length; i += 4) o.tan.set(qrot(q, m.tan.subarray(i, i + 3)), i); return o; }
export { qaxis };
