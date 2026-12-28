// All heavy work happens here, off the UI thread. Each op gets (args, progress) and returns a structured-cloneable value.
import { sift, toGray, match } from '../core/sift.js'; import { sfm, normaliseScene } from '../core/sfm.js'; import { colourPoints, resize, undistort } from '../core/images.js'; import { initSplats } from '../core/init.js'; import { CpuTrainer } from '../core/trainer-cpu.js'; import { buildMesh, vertexNormals } from '../core/mesh.js'; import { filterSplats } from '../core/splat.js'; import { encodePng } from '../core/png.js'; import { packProject, unpackProject } from '../core/bundle.js'; import { autoIsolate, findFloaters, findGround, belowPlane, keepSubject } from '../core/clean.js'; import { Trainer, getDevice } from '../gpu/trainer.js'; import { voxelise } from '../rig/voxel.js'; import { autoHumanoid } from '../rig/humanoid.js'; import { autoPuppet } from '../rig/puppet.js'; import { autoMechanical, rigidBind } from '../rig/mechanical.js'; import { smoothBind } from '../rig/weights.js'; import { transformMesh } from '../rig/skeleton.js';
const decode = async (bytes, max = 0) => { const b = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' })), s = max ? Math.min(1, max / Math.max(b.width, b.height)) : 1, w = Math.round(b.width * s), h = Math.round(b.height * s), c = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true }); c.imageSmoothingQuality = 'high'; c.drawImage(b, 0, 0, w, h); b.close(); return c.getImageData(0, 0, w, h); };
const jpeg = async (rgba, size) => { const c = new OffscreenCanvas(size, size); c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, rgba.length), size, size), 0, 0); return { bytes: new Uint8Array(await (await c.convertToBlob({ type: 'image/jpeg', quality: 0.93 })).arrayBuffer()), mime: 'image/jpeg' }; };
const SFM_MAX = 1000; let vox = null, stop = false;
/** Photos at a given size, undistorted, paired with solved cameras. */
async function photos(frames, rec, max, prog) { const o = []; for (let i = 0; i < frames.length; i++) { const c = rec.cams[i]; if (!c) continue; prog?.('Loading photos', i / frames.length); const im = await decode(frames[i].bytes, max), k = im.width / rec.w; o.push({ R: c.R, t: c.t, f: rec.K.f * k, img: undistort(im, { ...rec.K, f: rec.K.f * k }) }); } return o; }
const ops = {
  async features({ bytes }) { const im = await decode(bytes, SFM_MAX), f = sift(toGray(im), { maxFeatures: 1300 }); return { f, w: im.width, h: im.height }; },
  async matches({ feats, pairs }) { const F = new Map(feats); return pairs.map(([i, j]) => ({ i, j, m: match(F.get(i), F.get(j)) })); },
  async solve({ feats, pairMatches, size, focal, gravity, frames }, prog) {
    const label = { verify: 'Checking overlaps', pose: 'Placing cameras', match: 'Matching' }, rec = sfm(feats, size, { focal, pairMatches, onProgress: (s, p) => prog(label[s] || s, p) }), n = normaliseScene(rec, gravity);
    prog('Colouring points', 0); const im = []; for (let i = 0; i < frames.length; i++) im.push(n.cams[i] ? await decode(frames[i].bytes, 400) : null); colourPoints(n, feats, im); n.points = n.points.map(({ p, c }) => ({ p, c })); return n;
  },
  async train({ frames, rec, opts, engine }, prog, emit) {
    stop = false; const views = await photos(frames, rec, opts.size, prog); let T = null, used = 'gpu';
    if (engine !== 'cpu') try { const d = await getDevice(), soft = /swiftshader|llvmpipe/i.test(`${d.adapterInfo?.architecture} ${d.adapterInfo?.description}`); if (soft && engine !== 'gpu') { d.destroy(); throw new Error('software GPU'); } let lost = null; d.lost.then((x) => { lost = x; }); T = new Trainer(d, initSplats(rec.points, rec.cams), views, opts); T.isLost = () => lost && lost.reason !== 'destroyed'; } catch (e) { if (engine === 'gpu') throw e; T = null; }
    if (!T) { used = 'cpu'; T = new CpuTrainer(initSplats(rec.points, rec.cams), views, opts); }
    const s = await T.run({ previewEvery: used === 'gpu' ? 200 : 100, shouldStop: () => { if (T.isLost?.()) throw new Error('The phone reclaimed the GPU. Keep the app in front and the screen on, or try a lower quality.'); return stop; }, onProgress: (p) => { prog('Training', p.step / p.steps, { n: p.n, step: p.step, steps: p.steps, ms: p.ms, engine: used }); if (p.splats) emit('preview', p.splats); } });
    T.d?.destroy?.(); return { splats: s, engine: used, steps: T.stepN };
  },
  async mesh({ splats, dead, rec, frames, opts }, prog) {
    const s = dead ? filterSplats(splats, (i) => !dead[i]) : splats, ph = rec && frames?.length ? await photos(frames, rec, Math.min(1600, opts.texSize), prog) : []; const cams = ph.length >= 8 ? ph.map((p) => ({ R: p.R, t: p.t, f: p.f, w: p.img.width, h: p.img.height })) : null;
    const r = await buildMesh(s, cams, ph.length >= 8 ? ph : [], { ...opts, onProgress: prog }), z = opts.texSize; prog('Compressing textures', 0);
    return { mesh: r.mesh, stats: r.stats, images: { color: await jpeg(r.maps.color, z), orm: await jpeg(r.maps.ao, z), normal: { bytes: encodePng(r.maps.normal, z, z), mime: 'image/png' }, height: { bytes: encodePng(r.maps.height, z, z), mime: 'image/png' } } };
  },
  async clean({ splats, dead, how, strength, radius }) { if (how === 'isolate') return autoIsolate(splats, dead, { strength, radius }).mask; if (how === 'floaters') return findFloaters(splats, dead, strength); if (how === 'ground') { const g = findGround(splats, dead, { radius: radius * 1.5 }); if (!g) throw new Error('No flat surface found under the object.'); return belowPlane(splats, g, g.tol * (0.6 + strength * 1.5)); } return keepSubject(splats, dead, { radius }); },
  async rig({ mesh, mode, pointers, opts }, prog) {
    prog('Reading the shape', 0); const nrm = mesh.nrm || vertexNormals(mesh.pos, mesh.idx), m = { ...mesh, nrm };
    if (mode === 'humanoid') { const a = autoHumanoid(m.pos, m.idx), mm = transformMesh(m, a.q, [0, 0, 0]); vox = { key: mm.pos.length, V: a.V }; return { rig: a.rig, mesh: mm, notes: a.notes, weights: smoothBind(mm, a.V, a.rig, { onProgress: prog }) }; }
    const V = voxelise(m.pos, m.idx, 96); vox = { key: m.pos.length, V }; if (mode === 'puppet') { const a = autoPuppet(V, { pointers, ...opts }); return { ...a, mesh: m, weights: smoothBind(m, V, a.rig, { onProgress: prog }) }; }
    const a = autoMechanical(V, { seeds: pointers?.parts?.length > 1 ? pointers.parts : null, ...opts }), b = rigidBind(m, V, a.label); return { rig: a.rig, notes: a.notes, mesh: b.mesh, weights: b.weights };
  },
  async bind({ mesh, rig, falloff }, prog) { return smoothBind(mesh, voxelise(mesh.pos, mesh.idx, 96), rig, { falloff, onProgress: prog }); },
  async pack({ project, options }) { return packProject(project, options); }, async unpack({ bytes }) { return unpackProject(bytes); }, async stop() { stop = true; },
};
self.onmessage = async ({ data: { id, op, args } }) => { try { const r = await ops[op](args, (label, value, info) => self.postMessage({ id, progress: { label, value, info } }), (event, data) => self.postMessage({ id, event, data })); self.postMessage({ id, result: r }); } catch (e) { self.postMessage({ id, error: e.message || String(e) }); } };
