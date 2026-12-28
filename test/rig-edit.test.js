import test from 'node:test'; import assert from 'node:assert/strict';
import { meshOf, human, quadruped, crane } from '../src/core/samples.js'; import { vertexNormals } from '../src/core/mesh.js'; import { voxelise } from '../src/rig/voxel.js'; import { autoHumanoid, humanoidFromMarkers } from '../src/rig/humanoid.js'; import { autoPuppet } from '../src/rig/puppet.js'; import { autoMechanical, rigidBind } from '../src/rig/mechanical.js'; import { smoothBind, paintWeights } from '../src/rig/weights.js';
import * as SK from '../src/rig/skeleton.js'; import { qaxis, qrot, dist, dot, qmul } from '../src/core/math.js';
const mk = (f, lo, hi, res = 70) => { const m = meshOf(f, lo, hi, res); return { pos: m.pos, idx: m.idx, nrm: vertexNormals(m.pos, m.idx) }; };
const H = mk(human, [-0.9, 0, -0.3], [0.9, 1.85, 0.3], 60), near = (rig, n, p, tol) => { const j = rig.joints.find((k) => k.name === n); assert.ok(j, n + ' missing'); assert.ok(dist(j.pos, p) < tol, `${n} at ${j.pos.map((v) => v.toFixed(2))}, expected ${p}`); };
test('skeleton editing keeps the hierarchy valid', () => {
  const { rig } = autoHumanoid(H.pos, H.idx), n = rig.joints.length, ok = () => rig.joints.forEach((j, i) => assert.ok(j.parent < i && (i === 0) === (j.parent < 0)));
  const at = (x) => rig.joints.findIndex((j) => j.name === x); const k = SK.splitBone(rig, at('LeftForeArm')); ok(); assert.equal(rig.joints[k].name, 'LeftArm_mid'); assert.equal(rig.joints[at('LeftForeArm')].parent, k); SK.removeJoint(rig, k); ok(); assert.equal(rig.joints.length, n);
  SK.addChild(rig, at('Head'), [0, 2, 0]); ok(); assert.equal(SK.reparent(rig, at('Hips'), at('Head')), false); rig.joints[at('LeftHand')].pos = [0.7, 1, 0]; SK.mirrorRig(rig, 'L'); ok(); near(rig, 'RightHand', [-0.7, 1, 0], 1e-6);
  const L = SK.localTransforms(rig), W = SK.restRotations(rig); rig.joints.forEach((j, i) => { let q = L[i].q, p = L[i].t, a = j.parent; while (a >= 0) { p = qrot(L[a].q, p).map((v, c) => v + L[a].t[c]); q = qmul(L[a].q, q); a = rig.joints[a].parent; } assert.ok(dist(p, j.pos) < 1e-6); assert.ok(Math.abs(dot(qrot(q, [0, 1, 0]), qrot(W[i], [0, 1, 0]))) > 0.9999); });
});
