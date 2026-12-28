// Splatlab bundle: one zip holding everything the app knows about a project.
// The phone, the GitHub workflow and Claude all read and write this same format (see CLAUDE.md).
import { zipSync, unzipSync, strToU8, strFromU8 } from 'fflate';
import { filterSplats, readPly, writePly } from './splat.js'; import { readGlb, writeGlb } from '../export/glb.js';
export const FORMAT = 'splatlab-bundle', VERSION = 1;
const pad = (i) => String(i + 1).padStart(4, '0'), J = (o) => strToU8(JSON.stringify(o, null, 1)), num = (k, v) => (ArrayBuffer.isView(v) ? Array.from(v) : v);
/**
 * project: { meta: {id, name, created}, frames: [{bytes, w, h, gravity, t}], rec, splats, dead, edits, mesh, images, rig, weights, meshStats, settings, log }
 * extra: { request, kind } travels in the manifest. Frames can be left out to keep a bundle small.
 */
export function packProject(p, { request = '', kind = 'project', frames = true } = {}) {
  const f = {}, jpg = { level: 0 }; const has = [];
  if (frames && p.frames?.length) { p.frames.forEach((x, i) => { f[`frames/${pad(i)}.jpg`] = [x.bytes, jpg]; }); has.push('frames'); }
  if (p.frames?.length) f['frames/frames.json'] = J(p.frames.map((x, i) => ({ file: `${pad(i)}.jpg`, w: x.w, h: x.h, gravity: x.gravity || null, t: x.t || 0 })));
  if (p.rec) { f['cameras.json'] = strToU8(JSON.stringify({ note: 'World is Y-up. cams[i] maps world to camera (OpenCV: +x right, +y down, +z forward) for frame i; null = not solved. f, k1, k2 are for images of size w x h.', w: p.rec.w, h: p.rec.h, K: p.rec.K, medianError: p.rec.medianError, cams: p.rec.cams, points: p.rec.points.map((q) => ({ p: q.p.map((v) => +v.toFixed(5)), c: q.c?.map((v) => +v.toFixed(3)) })) }, num)); has.push('cameras'); }
  if (p.splats) { f['splat/raw.ply'] = writePly(p.splats); if (p.dead?.some((x) => x)) { f['splat/removed.bin'] = p.dead; f['splat/clean.ply'] = writePly(filterSplats(p.splats, (i) => !p.dead[i])); } f['splat/edits.json'] = J(p.edits || []); has.push('splat'); }
  if (p.mesh) { f['mesh/model.glb'] = [writeGlb({ mesh: p.mesh, images: p.images, rig: p.rig, weights: p.rig ? p.weights : null, name: 'Model', preset: 'none' }), jpg]; if (p.images?.height) f['mesh/height.png'] = [p.images.height.bytes, jpg]; if (p.meshStats) f['mesh/stats.json'] = J(p.meshStats); has.push('mesh'); }
  if (p.rig) { f['rig/rig.json'] = strToU8(JSON.stringify(p.rig, num, 1)); has.push('rig'); } if (p.pointers) f['rig/pointers.json'] = J(p.pointers);
  f['settings.json'] = J(p.settings || {}); f['log.json'] = J(p.log || []); if (request) f['REQUEST.md'] = strToU8(request + '\n');
  f['manifest.json'] = J({ format: FORMAT, version: VERSION, kind, name: p.meta.name, id: p.meta.id, created: p.meta.created, packed: new Date().toISOString(), contains: has, request, counts: { frames: p.frames?.length || 0, splats: p.splats?.n || 0, removed: p.dead ? p.dead.reduce((a, b) => a + b, 0) : 0, triangles: p.mesh ? p.mesh.idx.length / 3 : 0, joints: p.rig?.joints.length || 0 } });
  return zipSync(f, { level: 6 });
}
export function unpackProject(zip) {
  let f; try { f = unzipSync(zip); } catch { throw new Error('This zip file is damaged or incomplete.'); } if (!f['manifest.json']) throw new Error('This zip is not a Splatlab project (manifest.json is missing).');
  const R = (n, d = null) => (f[n] ? JSON.parse(strFromU8(f[n])) : d), man = R('manifest.json'); if (man.format !== FORMAT) throw new Error('This zip is not a Splatlab project.'); if (man.version > VERSION) throw new Error('This project was saved by a newer version of Splatlab. Refresh the app and try again.');
  const p = { manifest: man, meta: { id: man.id, name: man.name, created: man.created }, settings: R('settings.json', {}), log: R('log.json', []), edits: R('splat/edits.json', []), pointers: R('rig/pointers.json') };
  p.frames = R('frames/frames.json', []).map((x) => ({ ...x, bytes: f[`frames/${x.file}`] })).filter((x) => x.bytes); p.rec = R('cameras.json'); if (p.rec) p.rec.registered = p.rec.cams.filter(Boolean).length;
  if (f['splat/raw.ply']) { p.splats = readPly(f['splat/raw.ply']); p.dead = f['splat/removed.bin']?.length === p.splats.n ? f['splat/removed.bin'].slice() : new Uint8Array(p.splats.n); }
  if (f['mesh/model.glb']) { const g = readGlb(f['mesh/model.glb']); p.mesh = { ...g.mesh, tan: g.tan }; p.images = { ...g.images }; if (f['mesh/height.png']) p.images.height = { bytes: f['mesh/height.png'], mime: 'image/png' }; p.weights = g.weights; p.meshStats = R('mesh/stats.json'); }
  p.rig = R('rig/rig.json'); if (p.rig && p.mesh && !p.weights) p.rigDirty = true; return p;
}
/** Split into parts small enough for the GitHub blob API on a phone. */
export const PART = 20 * 1024 * 1024;
export function splitParts(u8, name = 'bundle.zip') { if (u8.length <= PART) return [{ name, data: u8 }]; const o = []; for (let i = 0; i < u8.length; i += PART) o.push({ name: `${name}.part${String(o.length + 1).padStart(2, '0')}`, data: u8.subarray(i, i + PART) }); return o; }
export function joinParts(parts) { const n = parts.reduce((s, p) => s + p.length, 0), o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; }
