import test from 'node:test'; import assert from 'node:assert/strict';
import { meshOf, human, quadruped, crane } from '../src/core/samples.js'; import { vertexNormals } from '../src/core/mesh.js'; import { voxelise } from '../src/rig/voxel.js'; import { autoHumanoid, humanoidFromMarkers } from '../src/rig/humanoid.js'; import { autoPuppet } from '../src/rig/puppet.js'; import { autoMechanical, rigidBind } from '../src/rig/mechanical.js'; import { smoothBind, paintWeights } from '../src/rig/weights.js';
import * as SK from '../src/rig/skeleton.js'; import { qaxis, qrot, dist, dot, qmul } from '../src/core/math.js';
const mk = (f, lo, hi, res = 70) => { const m = meshOf(f, lo, hi, res); return { pos: m.pos, idx: m.idx, nrm: vertexNormals(m.pos, m.idx) }; };
const H = mk(human, [-0.9, 0, -0.3], [0.9, 1.85, 0.3], 90), near = (rig, n, p, tol) => { const j = rig.joints.find((k) => k.name === n); assert.ok(j, n + ' missing'); assert.ok(dist(j.pos, p) < tol, `${n} at ${j.pos.map((v) => v.toFixed(2))}, expected ${p}`); };
test('humanoid: A-pose landmarks, any starting yaw', () => {
  for (const yaw of [0, 2.2]) {
    const q = qaxis([0, 1, 0], yaw), pos = new Float32Array(H.pos.length); for (let i = 0; i < pos.length; i += 3) pos.set(qrot(q, H.pos.subarray(i, i + 3)), i);
    const r = autoHumanoid(pos, H.idx); assert.deepEqual(r.notes, []); const rig = r.rig;
    near(rig, 'LeftForeArm', [0.45, 1.25, 0], 0.08); near(rig, 'LeftHand', [0.68, 1.08, 0.03], 0.08); near(rig, 'RightArm', [-0.19, 1.42, 0], 0.09); near(rig, 'LeftLeg', [0.12, 0.5, 0.01], 0.07); near(rig, 'RightFoot', [-0.13, 0.08, -0.01], 0.06); near(rig, 'Head', [0, 1.57, 0], 0.08); near(rig, 'Hips', [0, 0.97, 0], 0.09);
    const n = rig.joints.find((j) => j.name === 'LeftToeBase'); assert.ok(n.tail[2] > 0.1, 'faces +Z');
  }
});
test('weights are normalised, local, and T-pose straightens the arms', () => {
  const { rig, V } = autoHumanoid(H.pos, H.idx), w = smoothBind(H, V, rig); let cross = 0;
  for (let i = 0; i < w.w.length; i += 4) { const s = w.w[i] + w.w[i + 1] + w.w[i + 2] + w.w[i + 3]; assert.ok(Math.abs(s - 1) < 1e-4); const x = H.pos[3 * i / 4], b = rig.joints[w.j[i]].name; if ((x > 0.25 && /^Right/.test(b)) || (x < -0.25 && /^Left/.test(b))) cross++; if (Math.abs(x) > 0.55 && !/ForeArm|Hand/.test(b)) cross++; } assert.equal(cross, 0);
  const t = SK.toTPose(H, rig, w), a = t.rig.joints.find((j) => j.name === 'LeftArm').pos, h = t.rig.joints.find((j) => j.name === 'LeftHand').pos; assert.ok(Math.abs(a[1] - h[1]) < 1e-3 && h[0] - a[0] > 0.4); const mx = Math.max(...Array.from({ length: t.mesh.pos.length / 3 }, (_, i) => t.mesh.pos[3 * i])); assert.ok(mx > 0.8 && mx < 1);
  const c = { j: w.j.slice(), w: w.w.slice() }, b = rig.joints.findIndex((j) => j.name === 'Head'); paintWeights(H, c, b, [0, 1.42, 0], 0.15, 1); let up = 0; for (let i = 0; i < c.w.length; i++) if (c.j[i] === b) up += c.w[i] - (w.j[i] === b ? w.w[i] : 0); assert.ok(up > 5); for (let i = 0; i < c.w.length; i += 4) assert.ok(Math.abs(c.w[i] + c.w[i + 1] + c.w[i + 2] + c.w[i + 3] - 1) < 1e-4);
});
