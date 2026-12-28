import test from 'node:test'; import assert from 'node:assert/strict';
import { meshOf, human, quadruped, crane } from '../src/core/samples.js'; import { vertexNormals } from '../src/core/mesh.js'; import { voxelise } from '../src/rig/voxel.js'; import { autoHumanoid, humanoidFromMarkers } from '../src/rig/humanoid.js'; import { autoPuppet } from '../src/rig/puppet.js'; import { autoMechanical, rigidBind } from '../src/rig/mechanical.js'; import { smoothBind, paintWeights } from '../src/rig/weights.js';
import * as SK from '../src/rig/skeleton.js'; import { qaxis, qrot, dist, dot, qmul } from '../src/core/math.js';
const mk = (f, lo, hi, res = 70) => { const m = meshOf(f, lo, hi, res); return { pos: m.pos, idx: m.idx, nrm: vertexNormals(m.pos, m.idx) }; };
const near = (rig, n, p, tol) => { const j = rig.joints.find((k) => k.name === n); assert.ok(j, n + ' missing'); assert.ok(dist(j.pos, p) < tol, `${n} at ${j.pos.map((v) => v.toFixed(2))}, expected ${p}`); };
test('mechanical: crane splits into base, turret and boom with sensible axes', () => {
  const m = mk(crane, [-0.5, -0.05, -0.4], [1.05, 1.0, 0.4], 90), V = voxelise(m.pos, m.idx), r = autoMechanical(V), J = r.rig.joints; assert.equal(J.length, 3, J.map((j) => j.name).join()); assert.equal(J[1].motion.type, 'spin'); assert.ok(Math.abs(J[1].motion.axis[1]) > 0.99); assert.equal(J[2].motion.type, 'hinge'); assert.equal(J[2].parent, 1); assert.ok(Math.abs(J[2].motion.axis[2]) > 0.9, `${J[2].motion.axis}`);
  const b = rigidBind(m, V, r.label); for (let i = 0; i < b.weights.w.length; i += 4) { assert.equal(b.weights.w[i], 1); if (b.mesh.pos[3 * i / 4] > 0.5) assert.equal(b.weights.j[i], 2); }
  const s = autoMechanical(V, { seeds: [[0, 0.1, 0.3], [0, 0.73, 0], [0.9, 0.89, 0]] }); assert.equal(s.rig.joints.length, 3); assert.ok(dist(s.rig.joints[2].pos, J[2].pos) < 0.12);
});
