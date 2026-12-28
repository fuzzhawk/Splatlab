// WebGPU Gaussian splat trainer. Runs in a worker on the phone, and in headless Chromium for cloud jobs and tests.
import { PROJECT, COARSE, FINE, RASTER, UPDATE, FINE_CAP } from './shaders.js';
import { densify, learningRates } from '../core/density.js';
import { pack, unpack, sceneExtent } from '../core/trainer-cpu.js';
import { halveImage } from '../core/images.js';
import { rng } from '../core/math.js';
export { initSplats } from '../core/init.js';

export async function getDevice() {
  if (!globalThis.navigator?.gpu) throw new Error('This browser has no WebGPU. Use Chrome on Android or Safari on iOS 26+, or build the splat in the cloud.');
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!a) throw new Error('No usable GPU was found. You can still build the splat in the cloud.');
  const want = ['maxStorageBufferBindingSize', 'maxBufferSize'], L = {}; for (const k of want) L[k] = Math.min(a.limits[k], 512 * 1024 * 1024);
  return a.requestDevice({ requiredLimits: L });
}

export class Trainer {
  /** views: [{ R, t, f, img: {width, height, data RGBA} }]; f in pixels of img, principal point at the centre. */
  constructor(device, splats, views, opts = {}) {
    this.d = device; this.o = { steps: 2000, maxSplats: 60000, densifyEvery: 100, densifyUntil: 0.7, levels: 2, seed: 1, lr: 2, opacReg: 0.02, flatReg: 0, ...opts };
    this.views = views.map((v) => { const L = [v.img]; for (let i = 0; i < this.o.levels; i++) L.push(halveImage(L[L.length - 1])); return { ...v, L }; });
    let m = [0, 0, 0], n = 0; for (const v of views) for (let k = 0; k < views[0].img.data.length; k += 404) { m[0] += v.img.data[k & ~3]; m[1] += v.img.data[(k & ~3) + 1]; m[2] += v.img.data[(k & ~3) + 2]; n++; }
    this.bg = m.map((x) => x / n / 255);
    this.r = rng(this.o.seed); this.stepN = 0; this.queue = []; this.lossAvg = 0;
    this.extent = sceneExtent(views);
    const mk = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    this.P = { project: mk(PROJECT), coarse: mk(COARSE), fine: mk(FINE), raster: mk(RASTER), update: mk(UPDATE) };
    const { width: W, height: H } = views[0].img; this.maxW = Math.max(...views.map((v) => v.img.width)); this.maxH = Math.max(...views.map((v) => v.img.height));
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.buf = (size, usage = S) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
    const px = this.maxW * this.maxH, tiles = Math.ceil(this.maxW / 8) * Math.ceil(this.maxH / 8), ct = Math.ceil(this.maxW / 64) * Math.ceil(this.maxH / 64);
    this.ct = ct;
    this.B = { u: this.buf(192, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), target: this.buf(px * 4), image: this.buf(px * 16), flist: this.buf(tiles * FINE_CAP * 4), fcount: this.buf(tiles * 4), ccount: this.buf(ct * 4) };
    this.upload(splats);
  }
  upload(s, adam = null) {
    const n = s.n, d = this.d; this.n = n;
    for (const k of ['splats', 'adam', 'stats', 'order', 'proj', 'grad', 'clist']) this.B[k]?.destroy();
    this.ccap = Math.max(64, Math.min(n, Math.floor(96e6 / 4 / this.ct)));
    Object.assign(this.B, { splats: this.buf(n * 64), adam: this.buf(n * 128), stats: this.buf(n * 16), order: this.buf(n * 4), proj: this.buf(n * 48), grad: this.buf(n * 36), clist: this.buf(this.ct * this.ccap * 4) });
    const f = pack(s);
    d.queue.writeBuffer(this.B.splats, 0, f); if (adam) d.queue.writeBuffer(this.B.adam, 0, adam);
    this.pos = Float32Array.from(s.pos); this.orderA = new Uint32Array(n); this.keys = new Uint32Array(n); this.BG = null;
  }
  bind() {
    const b = this.B, g = (p, ...r) => this.d.createBindGroup({ layout: this.P[p].getBindGroupLayout(0), entries: [b.u, ...r].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.BG = { project: g('project', b.order, b.splats, b.proj), coarse: g('coarse', b.proj, b.clist, b.ccount), fine: g('fine', b.proj, b.clist, b.ccount, b.flist, b.fcount), raster: g('raster', b.proj, b.flist, b.fcount, b.target, b.grad, b.image), update: g('update', b.proj, b.grad, b.splats, b.adam, b.stats) };
  }
  sort(v) { // counting sort on quantised view depth
    const { R, t } = v, n = this.n, p = this.pos, N = 32768, cnt = new Uint32Array(N + 1), k = this.keys, far = this.extent * 12;
    for (let i = 0; i < n; i++) { const z = R[6] * p[3 * i] + R[7] * p[3 * i + 1] + R[8] * p[3 * i + 2] + t[2]; k[i] = z <= 0 ? 0 : Math.min(N - 1, Math.floor(z / (z + far * 0.15) * N)); cnt[k[i] + 1]++; }
    for (let i = 0; i < N; i++) cnt[i + 1] += cnt[i];
    for (let i = 0; i < n; i++) this.orderA[cnt[k[i]]++] = i;
  }
  /** One optimisation step (or, with train=false, a plain render of a view). */
  encode(v, level, { train = true, lrs = null } = {}) {
    const d = this.d, img = v.L[level], s = 1 / (1 << level), W = img.width, H = img.height, f = v.f * s, t = this.stepN / this.o.steps, L = lrs || learningRates(t, this.extent, this.o.lr);
    this.sort(v); d.queue.writeBuffer(this.B.order, 0, this.orderA); d.queue.writeBuffer(this.B.target, 0, img.data);
    const ub = new ArrayBuffer(192), F = new Float32Array(ub), I = new Uint32Array(ub), { R } = v, tx = Math.ceil(W / 8), ty = Math.ceil(H / 8), cx = Math.ceil(W / 64), cy = Math.ceil(H / 64);
    F.set([R[0], R[1], R[2], v.t[0], R[3], R[4], R[5], v.t[1], R[6], R[7], R[8], v.t[2], f, f, v.img.width * s / 2, v.img.height * s / 2]);
    I.set([W, H, this.n, this.stepN + 1, tx, ty, cx, this.ccap], 16); F.set([...this.bg, 0, L.pos, L.scale, L.quat, L.opac, L.color, Math.log(this.extent * 2.5), this.o.opacReg * W * H / this.n, this.o.flatReg], 24);
    d.queue.writeBuffer(this.B.u, 0, ub);
    if (!this.BG) this.bind();
    const e = d.createCommandEncoder(); e.clearBuffer(this.B.grad);
    const run = (p, x, y = 1) => { const c = e.beginComputePass(); c.setPipeline(this.P[p]); c.setBindGroup(0, this.BG[p]); c.dispatchWorkgroups(x, y); c.end(); };
    const g = Math.ceil(this.n / 64);
    run('project', g); run('coarse', cx, cy); run('fine', tx, ty); run('raster', tx, ty); if (train) run('update', g);
    d.queue.submit([e.finish()]);
    return { W, H };
  }
  level() { const t = this.stepN / this.o.steps, L = this.o.levels; return L ? Math.max(0, L - Math.floor(t * (L + 1) / 0.45)) : 0; }
  step() {
    if (!this.queue.length) { this.queue = this.views.map((_, i) => i); for (let i = this.queue.length - 1; i > 0; i--) { const j = this.r.int(i + 1); [this.queue[i], this.queue[j]] = [this.queue[j], this.queue[i]]; } }
    this.encode(this.views[this.queue.pop()], this.level()); this.stepN++;
  }
  async read(buf, bytes) {
    const m = this.d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), e = this.d.createCommandEncoder();
    e.copyBufferToBuffer(buf, 0, m, 0, bytes); this.d.queue.submit([e.finish()]); await m.mapAsync(GPUMapMode.READ);
    const o = new Float32Array(m.getMappedRange().slice(0)); m.destroy(); return o;
  }
  async snapshot() { return unpack(await this.read(this.B.splats, this.n * 64)); }
  /** Render a view and return { rgb: Float32Array RGBA (a = abs error), psnr }. */
  async render(i, level = 0) {
    const v = this.views[i], { W, H } = this.encode(v, level, { train: false }), o = await this.read(this.B.image, W * H * 16), t = v.L[level].data; let e = 0;
    for (let k = 0; k < W * H; k++) for (let c = 0; c < 3; c++) e += (Math.min(1, Math.max(0, o[4 * k + c])) - t[4 * k + c] / 255) ** 2;
    return { W, H, rgb: o, psnr: -10 * Math.log10(e / (3 * W * H)) };
  }
  /** Budgeted density control: drop dead splats, then grow where the image error keeps pulling hardest. */
  async densify() {
    const n = this.n, [f, adam, st] = await Promise.all([this.read(this.B.splats, n * 64), this.read(this.B.adam, n * 128), this.read(this.B.stats, n * 16)]);
    const d = densify(f, adam, st, { t: this.stepN / this.o.steps, extent: this.extent, maxSplats: this.o.maxSplats, until: this.o.densifyUntil, r: this.r });
    this.upload(unpack(d.params), d.adam);
  }
  /** Train to completion. onProgress({step, steps, n, psnr, splats?}); return false from shouldStop to continue. */
  async run({ onProgress = () => {}, shouldStop = () => false, previewEvery = 200 } = {}) {
    const o = this.o; let t0 = performance.now();
    while (this.stepN < o.steps && !shouldStop()) {
      this.step();
      if (this.stepN % 4 === 0) await this.d.queue.onSubmittedWorkDone();
      const s = this.stepN;
      if (s % o.densifyEvery === 0 && s < o.steps - 20) { await this.densify(); if (!Number.isFinite(this.pos[0])) throw new Error('Training diverged'); }
      if (s % 25 === 0) onProgress({ step: s, steps: o.steps, n: this.n, ms: (performance.now() - t0) / 25, splats: s % previewEvery === 0 ? await this.snapshot() : null });
      if (s % 25 === 0) t0 = performance.now();
    }
    return this.snapshot();
  }
}
