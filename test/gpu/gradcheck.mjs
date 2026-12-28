// Finite-difference check of the WGSL backward pass.
import { open } from './serve.mjs';
const { page, url, close } = await open();
await page.goto(url + '/blank');
const res = await page.evaluate(async () => {
  globalThis.SPLAT_SIGMAS = 6;
  const { Trainer, getDevice } = await import('/src/gpu/trainer.js'), { allocSplats } = await import('/src/core/splat.js'), { rng, rotvec } = await import('/src/core/math.js');
  const dev = await getDevice(); const errs = []; dev.addEventListener('uncapturederror', (e) => errs.push(e.error.message));
  const r = rng(4), n = 10, s = allocSplats(n), W = 64, H = 48;
  for (let i = 0; i < n; i++) { for (let a = 0; a < 3; a++) { s.pos[3 * i + a] = (r() - 0.5) * 0.9; s.scale[3 * i + a] = Math.log(0.12 + 0.2 * r()); s.color[3 * i + a] = r(); } for (let a = 0; a < 4; a++) s.quat[4 * i + a] = r.normal(); const l = Math.hypot(...s.quat.subarray(4 * i, 4 * i + 4)); for (let a = 0; a < 4; a++) s.quat[4 * i + a] /= l; s.opacity[i] = r() * 2 - 1; }
  const data = new Uint8Array(W * H * 4).fill(255); for (let i = 0; i < W * H; i++) for (let c = 0; c < 3; c++) data[4 * i + c] = 255 * (0.5 + 0.4 * Math.sin(i * 0.013 * (c + 1)));
  const v = { R: rotvec([0.2, -0.3, 0.1]), t: [0.05, -0.04, 3], f: 60, img: { width: W, height: H, data } };
  const zero = { pos: 0, scale: 0, quat: 0, opac: 0, color: 0 };
  const T = new Trainer(dev, s, [v], { levels: 0, opacReg: 0 });
  const loss = async (sp) => { T.upload(sp); T.encode(T.views[0], 0, { train: false }); const o = await T.read(T.B.image, W * H * 16); let e = 0; for (let k = 0; k < W * H; k++) for (let c = 0; c < 3; c++) { const x = o[4 * k + c] - data[4 * k + c] / 255; e += Math.sqrt(x * x + 1e-4); } return e; };
  T.upload(s); T.encode(T.views[0], 0, { lrs: zero }); const m = await T.read(T.B.adam, n * 128);
  const G = { pos: [], scale: [], quat: [], opacity: [], color: [] }, off = { pos: [0, 3], opacity: [3, 1], scale: [4, 3], quat: [8, 4], color: [12, 3] }, out = {};
  for (const k in off) { let num = 0, den = 0, dotp = 0; for (let i = 0; i < n; i++) for (let a = 0; a < off[k][1]; a++) { const h = 4e-3, c = (d) => { const q = { ...s, [k]: s[k].slice() }; q[k][off[k][1] * i + a] += d; return q; }; const fd = (await loss(c(h)) - await loss(c(-h))) / (2 * h), an = m[i * 32 + off[k][0] + a] * 10; num += (fd - an) ** 2; den += fd * fd; dotp += an * an; } out[k] = +(Math.sqrt(num / den)).toFixed(4); }
  return { out, errs };
});
console.log('relative gradient error', res.out, res.errs); await close();
if (res.errs.length || Object.values(res.out).some((v) => !(v < 0.05))) { console.error('GRADIENT CHECK FAILED'); process.exit(1); }
