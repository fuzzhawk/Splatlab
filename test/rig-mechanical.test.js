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
test('mechanical: part pointers work wherever on the part they are tapped', () => {
  const m = meshOf(crane, [-0.5, -0.05, -0.4], [1.05, 1, 0.4], 80), V = voxelise(m.pos, m.idx, 96), taps = [[[0.38, 0.03, 0.3], [-0.36, 0.18, -0.3], [0.38, 0.19, -0.3]], [[0.18, 0.36, 0.18], [-0.18, 0.75, -0.18], [0, 0.55, 0.19]], [[0.98, 0.8, 0.06], [0.4, 0.66, -0.06], [0.7, 0.8, 0]]];
  for (const a of taps[0]) for (const b of taps[1]) for (const c of taps[2]) { const r = autoMechanical(V, { seeds: [a, b, c] }), n = [0, 0, 0]; r.label.forEach((l) => { if (l >= 0) n[l]++; }); const tot = n[0] + n[1] + n[2], w = JSON.stringify([a, b, c, n]); assert.equal(r.rig.joints[0].name, 'Base', w); assert.deepEqual(r.rig.joints.map((j) => j.parent), [-1, 0, 1], w); assert(n[0] / tot > 0.55 && n[1] / tot > 0.18 && n[2] / tot > 0.08, w); }
  const two = autoMechanical(V, { seeds: [[0, 0.1, 0], [0.45, 0.74, 0], [0.95, 0.74, 0]] }); assert.equal(two.rig.joints.length, 3);
});
