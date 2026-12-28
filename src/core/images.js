// Image helpers that work on plain {width, height, data: RGBA} objects (browser + Node).
export function bilinear(img, x, y, out) { // x, y in pixel-edge coordinates (centre of first pixel = 0.5)
  const { width: w, height: h, data: d } = img; x = Math.min(w - 1.001, Math.max(0, x - 0.5)); y = Math.min(h - 1.001, Math.max(0, y - 0.5));
  const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = (y0 * w + x0) * 4, j = i + w * 4, a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, e = fx * fy;
  for (let k = 0; k < 3; k++) out[k] = a * d[i + k] + b * d[i + 4 + k] + c * d[j + k] + e * d[j + 4 + k];
  return out;
}
/** Area-average resize to the given width (keeps aspect). */
export function resize(img, W) {
  const { width: w, height: h, data } = img; if (W >= w) return img;
  const H = Math.round(h * W / w), o = new Uint8Array(W * H * 4), sx = w / W, sy = h / H;
  for (let y = 0; y < H; y++) { const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
    for (let x = 0; x < W; x++) { const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx)); let r = 0, g = 0, b = 0, n = 0;
      for (let v = y0; v < y1; v++) for (let u = x0; u < x1; u++) { const i = (v * w + u) * 4; r += data[i]; g += data[i + 1]; b += data[i + 2]; n++; }
      const i = (y * W + x) * 4; o[i] = r / n; o[i + 1] = g / n; o[i + 2] = b / n; o[i + 3] = 255; } }
  return { width: W, height: H, data: o };
}
/** Remove radial distortion, keeping the focal length. K.f must be in pixels of this image. */
export function undistort(img, K) {
  const { width: w, height: h } = img, rm = (w * w + h * h) / 4 / (K.f * K.f);
  if (Math.abs(K.k1 * rm + K.k2 * rm * rm) * Math.sqrt(rm) * K.f < 0.3) return img;
  const o = new Uint8Array(w * h * 4), c = [0, 0, 0];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const X = (x + 0.5 - w / 2) / K.f, Y = (y + 0.5 - h / 2) / K.f, r2 = X * X + Y * Y, d = 1 + K.k1 * r2 + K.k2 * r2 * r2, u = K.f * X * d + w / 2, v = K.f * Y * d + h / 2, i = (y * w + x) * 4;
    if (u < 0 || v < 0 || u > w || v > h) continue; // alpha stays 0: ignored by the trainer
    bilinear(img, u, v, c); o[i] = c[0]; o[i + 1] = c[1]; o[i + 2] = c[2]; o[i + 3] = 255;
  }
  return { width: w, height: h, data: o };
}
/** Give each SfM point the average colour of the pixels it was seen in. */
export function colourPoints(rec, feats, imgs) {
  const c = [0, 0, 0];
  for (const p of rec.points) { const s = [0, 0, 0]; let n = 0; for (const [i, f] of p.views) { if (!imgs[i]) continue; const k = imgs[i].width / rec.w; bilinear(imgs[i], (feats ? feats[i].xy[2 * f] : p.xy?.[n * 2] ?? 0) * k, (feats ? feats[i].xy[2 * f + 1] : p.xy?.[n * 2 + 1] ?? 0) * k, c); for (let a = 0; a < 3; a++) s[a] += c[a] / 255; n++; } p.c = n ? s.map((v) => v / n) : [0.5, 0.5, 0.5]; }
}
/** Halve an RGBA image (box filter). */
export function halveImage({ width: w, height: h, data }) {
  const W = w >> 1, H = h >> 1, o = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 4; c++) { const i = (2 * y * w + 2 * x) * 4 + c; o[(y * W + x) * 4 + c] = (data[i] + data[i + 4] + data[i + w * 4] + data[i + w * 4 + 4] + 2) >> 2; }
  return { width: W, height: H, data: o };
}
