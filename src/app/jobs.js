// Promise wrapper around the workers, plus the parallel photo-alignment job.
import { choosePairs } from '../core/sfm.js';
const make = () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
class Rpc { constructor() { this.w = make(); this.n = 0; this.p = new Map(); this.w.onmessage = ({ data: d }) => { const p = this.p.get(d.id); if (!p) return; if (d.progress) return p.o.onProgress?.(d.progress.label, d.progress.value, d.progress.info); if (d.event) return p.o.onEvent?.(d.event, d.data); this.p.delete(d.id); if (d.error) p.no(new Error(d.error)); else p.ok(d.result); }; this.w.onerror = (e) => { const m = new Error(e.message || 'The worker stopped, probably out of memory. Try a lower quality setting.'); for (const p of this.p.values()) p.no(m); this.p.clear(); }; }
  call(op, args, o = {}) { return new Promise((ok, no) => { const id = ++this.n; this.p.set(id, { ok, no, o }); this.w.postMessage({ id, op, args }); }); } end() { this.w.terminate(); const e = new Error('Cancelled'); for (const p of this.p.values()) p.no(e); this.p.clear(); } }
let main = null; export const run = (op, args, o) => (main ||= new Rpc()).call(op, args, o); export const abort = () => { main?.end(); main = null; };
let pool = []; export function abortAlign() { pool.forEach((w) => w.end()); pool = []; abort(); }
/** Features and matching spread over the phone's cores, then one solver. */
export async function align(frames, { focal, onProgress }) {
  const n = Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 4) - 1)); pool = Array.from({ length: n }, () => new Rpc());
  try {
    const feats = new Array(frames.length); let size = null, next = 0, done = 0; await Promise.all(pool.map(async (w) => { while (next < frames.length) { const i = next++, r = await w.call('features', { bytes: frames[i].bytes }); if (size && (r.w !== size.w || r.h !== size.h)) { feats[i] = { n: 0, xy: new Float32Array(0), desc: new Float32Array(0), scale: new Float32Array(0) }; } else { size ||= { w: r.w, h: r.h }; feats[i] = r.f; } onProgress('Finding detail in photos', ++done / frames.length); } }));
    await new Promise((k) => setTimeout(k)); const pairs = choosePairs(feats, { window: 4, similar: frames.length > 90 ? 6 : 8 }), size1 = Math.ceil(pairs.length / (n * 4)), chunks = []; for (let i = 0; i < pairs.length; i += size1) chunks.push(pairs.slice(i, i + size1)); const out = []; next = 0; done = 0;
    await Promise.all(pool.map(async (w) => { while (next < chunks.length) { const c = chunks[next++], ids = [...new Set(c.flat())]; out.push(...await w.call('matches', { feats: ids.map((i) => [i, feats[i]]), pairs: c })); onProgress('Matching photos', ++done / chunks.length); } })); out.sort((a, b) => a.i - b.i || a.j - b.j);
    pool.forEach((w) => w.end()); pool = []; return await run('solve', { feats: feats.map(({ n: k, xy, scale }) => ({ n: k, xy, scale, desc: new Float32Array(0) })), pairMatches: out, size, focal: (focal || 0.8) * Math.max(size.w, size.h), gravity: frames.every((f) => f.gravity) ? frames.map((f) => f.gravity) : null, frames }, { onProgress });
  } finally { pool.forEach((w) => w.end()); pool = []; }
}
