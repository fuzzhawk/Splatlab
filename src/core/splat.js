// Gaussian splat container (structure of arrays) + PLY / .splat IO.
// scale = log std-dev, opacity = logit, quat = xyzw, color = display RGB 0..1 (view independent).
import { qmul, q2m, m2q, mul3, qnorm } from './math.js';

export const SH0 = 0.28209479177387814;
export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const logit = (p) => Math.log(p / (1 - p));

export function allocSplats(n) {
  return { n, pos: new Float32Array(3 * n), scale: new Float32Array(3 * n), quat: new Float32Array(4 * n), opacity: new Float32Array(n), color: new Float32Array(3 * n) };
}
export function filterSplats(s, keep) {
  let n = 0; for (let i = 0; i < s.n; i++) if (keep(i)) n++;
  const o = allocSplats(n); let k = 0;
  for (let i = 0; i < s.n; i++) if (keep(i)) {
    for (let a = 0; a < 3; a++) { o.pos[3 * k + a] = s.pos[3 * i + a]; o.scale[3 * k + a] = s.scale[3 * i + a]; o.color[3 * k + a] = s.color[3 * i + a]; }
    for (let a = 0; a < 4; a++) o.quat[4 * k + a] = s.quat[4 * i + a];
    o.opacity[k++] = s.opacity[i];
  }
  return o;
}
/** Apply p' = s * R * p + t to every splat (R row-major). */
export function transformSplats(sp, { R = [1, 0, 0, 0, 1, 0, 0, 0, 1], s = 1, t = [0, 0, 0] }) {
  const q = m2q(R), ls = Math.log(s);
  for (let i = 0; i < sp.n; i++) {
    const [x, y, z] = [sp.pos[3 * i], sp.pos[3 * i + 1], sp.pos[3 * i + 2]];
    for (let a = 0; a < 3; a++) { sp.pos[3 * i + a] = s * (R[a * 3] * x + R[a * 3 + 1] * y + R[a * 3 + 2] * z) + t[a]; sp.scale[3 * i + a] += ls; }
    const r = qmul(q, sp.quat.subarray(4 * i, 4 * i + 4)); for (let a = 0; a < 4; a++) sp.quat[4 * i + a] = r[a];
  }
  return sp;
}
/** Same similarity applied to a world->camera pose, so cameras keep lining up with the splats. */
export function transformCamera(c, { R = [1, 0, 0, 0, 1, 0, 0, 0, 1], s = 1, t = [0, 0, 0] }) {
  const Rn = mul3(c.R, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
  return { ...c, R: Rn, t: [0, 1, 2].map((i) => s * c.t[i] - (Rn[i * 3] * t[0] + Rn[i * 3 + 1] * t[1] + Rn[i * 3 + 2] * t[2])) };
}

/** 6 unique entries of the 3D covariance of splat i. */
export function covariance(s, i, out = new Float64Array(6)) {
  const R = q2m(qnorm(s.quat.subarray(4 * i, 4 * i + 4))), a = Math.exp(2 * s.scale[3 * i]), b = Math.exp(2 * s.scale[3 * i + 1]), c = Math.exp(2 * s.scale[3 * i + 2]);
  const e = (p, q) => a * R[p * 3] * R[q * 3] + b * R[p * 3 + 1] * R[q * 3 + 1] + c * R[p * 3 + 2] * R[q * 3 + 2];
  out[0] = e(0, 0); out[1] = e(0, 1); out[2] = e(0, 2); out[3] = e(1, 1); out[4] = e(1, 2); out[5] = e(2, 2);
  return out;
}

const PROPS = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
export function writePly(s) {
  const head = new TextEncoder().encode(`ply\nformat binary_little_endian 1.0\ncomment Splatlab\nelement vertex ${s.n}\n${PROPS.map((p) => `property float ${p}`).join('\n')}\nend_header\n`);
  const f = new Float32Array(s.n * 17);
  for (let i = 0; i < s.n; i++) {
    const o = i * 17;
    f[o] = s.pos[3 * i]; f[o + 1] = s.pos[3 * i + 1]; f[o + 2] = s.pos[3 * i + 2];
    for (let a = 0; a < 3; a++) { f[o + 6 + a] = (s.color[3 * i + a] - 0.5) / SH0; f[o + 10 + a] = s.scale[3 * i + a]; }
    f[o + 9] = s.opacity[i]; f[o + 13] = s.quat[4 * i + 3]; f[o + 14] = s.quat[4 * i]; f[o + 15] = s.quat[4 * i + 1]; f[o + 16] = s.quat[4 * i + 2];
  }
  const out = new Uint8Array(head.length + f.byteLength); out.set(head); out.set(new Uint8Array(f.buffer), head.length);
  return out;
}

const SZ = { char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, float: 4, int32: 4, uint32: 4, float32: 4, double: 8, float64: 8 };
export function readPly(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const txt = new TextDecoder('latin1').decode(u8.subarray(0, Math.min(u8.length, 65536))), end = txt.indexOf('end_header');
  if (!txt.startsWith('ply') || end < 0) throw new Error('Not a PLY file');
  if (!txt.includes('binary_little_endian')) throw new Error('Only binary little-endian PLY is supported');
  const start = txt.indexOf('\n', end) + 1; let n = 0, stride = 0, inV = false; const off = {}, typ = {};
  for (const l of txt.slice(0, end).split('\n')) {
    const w = l.trim().split(/\s+/);
    if (w[0] === 'element') { inV = w[1] === 'vertex'; if (inV) n = +w[2]; }
    else if (w[0] === 'property' && inV) { if (w[1] === 'list') throw new Error('Unexpected list property'); off[w[2]] = stride; typ[w[2]] = w[1]; stride += SZ[w[1]]; }
  }
  if (off.packed_position !== undefined || off.x === undefined) throw new Error('Compressed PLY is not supported; export a standard 3DGS PLY');
  if (start + n * stride > u8.length) throw new Error('PLY file is truncated');
  const dv = new DataView(u8.buffer, u8.byteOffset + start), s = allocSplats(n);
  const get = (i, p, d = 0) => { const o = off[p]; if (o === undefined) return d; const a = i * stride + o, t = typ[p]; return t === 'float' || t === 'float32' ? dv.getFloat32(a, true) : t === 'double' || t === 'float64' ? dv.getFloat64(a, true) : t === 'uchar' || t === 'uint8' ? dv.getUint8(a) : d; };
  const isGS = off.scale_0 !== undefined;
  for (let i = 0; i < n; i++) {
    s.pos.set([get(i, 'x'), get(i, 'y'), get(i, 'z')], 3 * i);
    if (isGS) {
      s.scale.set([get(i, 'scale_0'), get(i, 'scale_1'), get(i, 'scale_2', -9)], 3 * i);
      s.quat.set(qnorm([get(i, 'rot_1'), get(i, 'rot_2'), get(i, 'rot_3'), get(i, 'rot_0', 1)]), 4 * i);
      s.opacity[i] = get(i, 'opacity');
      for (let a = 0; a < 3; a++) s.color[3 * i + a] = 0.5 + SH0 * get(i, `f_dc_${a}`);
    } else { s.color.set([get(i, 'red', 128) / 255, get(i, 'green', 128) / 255, get(i, 'blue', 128) / 255], 3 * i); s.quat[4 * i + 3] = 1; s.opacity[i] = 3; s.scale.fill(-5, 3 * i, 3 * i + 3); }
  }
  return s;
}
/** antimatter15 ".splat": 32 bytes per splat. */
export function readSplat(buf) {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf), n = Math.floor(u8.length / 32), dv = new DataView(u8.buffer, u8.byteOffset), s = allocSplats(n);
  for (let i = 0; i < n; i++) {
    const o = i * 32;
    for (let a = 0; a < 3; a++) { s.pos[3 * i + a] = dv.getFloat32(o + a * 4, true); s.scale[3 * i + a] = Math.log(Math.max(1e-9, dv.getFloat32(o + 12 + a * 4, true))); s.color[3 * i + a] = u8[o + 24 + a] / 255; }
    s.opacity[i] = logit(Math.min(0.999, Math.max(0.001, u8[o + 27] / 255)));
    const q = [29, 30, 31, 28].map((k) => (u8[o + k] - 128) / 128); s.quat.set(qnorm(q), 4 * i);
  }
  return s;
}
export function writeSplat(s) {
  const out = new Uint8Array(s.n * 32), dv = new DataView(out.buffer), b = (v) => Math.max(0, Math.min(255, Math.round(v)));
  for (let i = 0; i < s.n; i++) {
    const o = i * 32;
    for (let a = 0; a < 3; a++) { dv.setFloat32(o + a * 4, s.pos[3 * i + a], true); dv.setFloat32(o + 12 + a * 4, Math.exp(s.scale[3 * i + a]), true); out[o + 24 + a] = b(s.color[3 * i + a] * 255); }
    out[o + 27] = b(sigmoid(s.opacity[i]) * 255);
    const q = qnorm(s.quat.subarray(4 * i, 4 * i + 4)); [q[3], q[0], q[1], q[2]].forEach((v, k) => { out[o + 28 + k] = b(v * 128 + 128); });
  }
  return out;
}

/** Hash grid neighbour query used by initialisation and floater removal. */
export function meanNeighbourDistance(pos, n, k = 3) {
  let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  // Robust bounds: ignore the far 2% so background points don't make the cells useless.
  const ext = [0, 1, 2].map((a) => { const v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = pos[3 * i + a]; v.sort(); lo[a] = v[Math.floor(n * 0.02)]; hi[a] = v[Math.floor(n * 0.98)]; return hi[a] - lo[a]; });
  const cell = Math.max(1e-9, Math.max(...ext) / Math.max(2, Math.cbrt(n) * 1.5)), map = new Map(), key = (x, y, z) => (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
  const ci = (i, a) => Math.floor((pos[3 * i + a] - lo[a]) / cell);
  for (let i = 0; i < n; i++) { const h = key(ci(i, 0), ci(i, 1), ci(i, 2)); let l = map.get(h); if (!l) map.set(h, l = []); l.push(i); }
  const out = new Float32Array(n), best = new Float64Array(k);
  for (let i = 0; i < n; i++) {
    best.fill(Infinity); const c = [ci(i, 0), ci(i, 1), ci(i, 2)];
    for (let r = 0; r <= 6; r++) {
      for (let x = -r; x <= r; x++) for (let y = -r; y <= r; y++) for (let z = -r; z <= r; z++) {
        if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) !== r) continue;
        const l = map.get(key(c[0] + x, c[1] + y, c[2] + z)); if (!l) continue;
        for (const j of l) { if (j === i) continue; const d = (pos[3 * j] - pos[3 * i]) ** 2 + (pos[3 * j + 1] - pos[3 * i + 1]) ** 2 + (pos[3 * j + 2] - pos[3 * i + 2]) ** 2; if (d < best[k - 1]) { let p = k - 1; while (p > 0 && best[p - 1] > d) { best[p] = best[p - 1]; p--; } best[p] = d; } }
      }
      if (best[k - 1] <= (r * cell) ** 2) break;
    }
    let s = 0, m = 0; for (const b of best) if (b < Infinity) { s += Math.sqrt(b); m++; }
    out[i] = m ? s / m : cell * 7;
  }
  return out;
}
