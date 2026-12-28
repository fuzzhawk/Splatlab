// Worker-thread pool that runs the CPU training kernels over shared memory.
import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads'; import os from 'node:os';
import { project, raster, update } from '../src/core/kernels.js';
if (!isMainThread && workerData?.splatPool) {
  const { id, W, ctl } = workerData, C = new Int32Array(ctl), buf = {}; let B = null, gen = 0; const { receiveMessageOnPort } = await import('node:worker_threads');
  for (;;) {
    Atomics.wait(C, 0, gen); gen = Atomics.load(C, 0); let m, job = null; while ((m = receiveMessageOnPort(parentPort))) { if (m.message.bind) B = m.message.bind; else job = m.message; } if (job) {
      if (job.op === 'exit') process.exit(0); const a = Math.floor(B.n * id / W), b = Math.floor(B.n * (id + 1) / W);
      if (job.op === 'project') project(B.P, B.proj, job.cam, a, b); else if (job.op === 'raster') { if (job.train) B.G[id].fill(0); const e = raster(B.proj, B.order, job.m, job.img.data, job.img.width, job.img.height, job.bg, job.train ? B.G[id] : null, id, W, buf, job.image); C[8 + id] = Math.round(e * 16); } else update(B.P, B.A, B.S, B.proj, B.G, job.cam, a, b, job.lr, job.step, job.up);
    } Atomics.add(C, 1, 1); Atomics.notify(C, 1);
  }
}
export class Pool {
  constructor(size = Math.max(1, os.availableParallelism())) { this.size = size; const ctl = new SharedArrayBuffer(4 * (8 + size)); this.C = new Int32Array(ctl); this.w = Array.from({ length: size }, (_, id) => new Worker(new URL(import.meta.url), { workerData: { splatPool: true, id, W: size, ctl } })); this.w.forEach((w) => w.on('error', (e) => { console.error(e); process.exit(1); })); this.pend = null; }
  alloc(n, T = Float32Array) { return new T(new SharedArrayBuffer(n * T.BYTES_PER_ELEMENT)); }
  share(a) { const o = new a.constructor(new SharedArrayBuffer(a.byteLength)); o.set(a); return o; }
  bind(b) { for (const w of this.w) w.postMessage({ bind: b }); }
  run(op, job = {}) { this.C[1] = 0; for (const w of this.w) w.postMessage({ op, ...job }); Atomics.add(this.C, 0, 1); Atomics.notify(this.C, 0); for (;;) { const d = Atomics.load(this.C, 1); if (d >= this.size) break; Atomics.wait(this.C, 1, d, 1000); } let e = 0; for (let i = 0; i < this.size; i++) e += this.C[8 + i] / 16; return e; }
  close() { return Promise.all(this.w.map((w) => w.terminate())); }
}
