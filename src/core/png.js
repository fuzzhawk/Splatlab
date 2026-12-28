import { zlibSync } from 'fflate';
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
/** Encode an RGBA buffer as an opaque 8-bit RGB PNG. */
export function encodePng(data, w, h, level = 5) {
  const st = w * 3 + 1, raw = new Uint8Array(st * h);
  for (let y = 0; y < h; y++) { raw[y * st] = 1; let a = 0, b = 0, c = 0; for (let x = 0, i = y * w * 4, o = y * st + 1; x < w; x++, i += 4, o += 3) { raw[o] = data[i] - a; raw[o + 1] = data[i + 1] - b; raw[o + 2] = data[i + 2] - c; a = data[i]; b = data[i + 1]; c = data[i + 2]; } }
  const chunk = (t, d) => { const o = new Uint8Array(12 + d.length), v = new DataView(o.buffer); v.setUint32(0, d.length); for (let i = 0; i < 4; i++) o[4 + i] = t.charCodeAt(i); o.set(d, 8); v.setUint32(8 + d.length, crc(o.subarray(4, 8 + d.length))); return o; };
  const ih = new Uint8Array(13), v = new DataView(ih.buffer); v.setUint32(0, w); v.setUint32(4, h); ih.set([8, 2, 0, 0, 0], 8);
  const parts = [Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', zlibSync(raw, { level })), chunk('IEND', new Uint8Array(0))], n = parts.reduce((s, p) => s + p.length, 0), o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o;
}
