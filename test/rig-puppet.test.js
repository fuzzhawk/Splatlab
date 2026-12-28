import test from 'node:test'; import assert from 'node:assert/strict';
import { meshOf, human, quadruped, crane } from '../src/core/samples.js'; import { vertexNormals } from '../src/core/mesh.js'; import { voxelise } from '../src/rig/voxel.js'; import { autoHumanoid, humanoidFromMarkers } from '../src/rig/humanoid.js'; import { autoPuppet } from '../src/rig/puppet.js'; import { autoMechanical, rigidBind } from '../src/rig/mechanical.js'; import { smoothBind, paintWeights } from '../src/rig/weights.js';
import * as SK from '../src/rig/skeleton.js'; import { qaxis, qrot, dist, dot, qmul } from '../src/core/math.js';
const mk = (f, lo, hi, res = 70) => { const m = meshOf(f, lo, hi, res); return { pos: m.pos, idx: m.idx, nrm: vertexNormals(m.pos, m.idx) }; };
const near = (rig, n, p, tol) => { const j = rig.joints.find((k) => k.name === n); assert.ok(j, n + ' missing'); assert.ok(dist(j.pos, p) < tol, `${n} at ${j.pos.map((v) => v.toFixed(2))}, expected ${p}`); };
test('puppet: quadruped gets four legs, a tail and a head automatically', () => {
  const m = mk(quadruped, [-0.4, 0, -1.1], [0.4, 1.2, 1.1], 90), V = voxelise(m.pos, m.idx), { rig, notes } = autoPuppet(V); assert.deepEqual(notes, []); const names = rig.joints.map((j) => j.name).join(' ');
  for (const l of ['LegFront1.L', 'LegFront1.R', 'LegBack1.L', 'LegBack1.R', 'Tail1', 'Front1']) assert.ok(names.includes(l), `${l} missing from ${names}`); rig.joints.forEach((j, i) => assert.ok(j.parent < i));
});
test('puppet: manual pointers decide limbs and joint positions', () => {
  const m = mk(quadruped, [-0.4, 0, -1.1], [0.4, 1.2, 1.1], 90), V = voxelise(m.pos, m.idx), { rig } = autoPuppet(V, { pointers: { root: [0, 0.75, 0], tips: [[0.14, 0, 0.38], [0, 0.95, 0.94]], joints: [[0.19, 0.3, 0.37]] } });
  const leaves = rig.joints.filter((_, i) => !SK.childrenOf(rig, i).length); assert.equal(leaves.length, 2); assert.ok(rig.joints.some((j) => dist(j.pos, [0.135, 0.3, 0.37]) < 0.05), 'joint pointer honoured');
});
