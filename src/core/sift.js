// Compact SIFT: DoG detector + 128-D gradient histogram descriptor (RootSIFT, L2-normalised).

export function toGray(img) {
  const { width: w, height: h, data } = img, g = new Float32Array(w * h);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) / 255;
  return { w, h, g };
}

function blur(src, w, h, sigma, dst, tmp) {
  const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(r + 1);
  let s = 0;
  for (let i = 0; i <= r; i++) { k[i] = Math.exp(-i * i / (2 * sigma * sigma)); s += i ? 2 * k[i] : k[i]; }
  for (let i = 0; i <= r; i++) k[i] /= s;
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) {
      let v = src[o + x] * k[0];
      if (x >= r && x < w - r) for (let i = 1; i <= r; i++) v += k[i] * (src[o + x - i] + src[o + x + i]);
      else for (let i = 1; i <= r; i++) v += k[i] * (src[o + (x < i ? 0 : x - i)] + src[o + (x + i >= w ? w - 1 : x + i)]);
      tmp[o + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    const o = y * w;
    for (let x = 0; x < w; x++) dst[o + x] = tmp[o + x] * k[0];
    for (let i = 1; i <= r; i++) {
      const a = (y < i ? 0 : y - i) * w, b = (y + i >= h ? h - 1 : y + i) * w, ki = k[i];
      for (let x = 0; x < w; x++) dst[o + x] += ki * (tmp[a + x] + tmp[b + x]);
    }
  }
}

/** Returns { n, xy: Float32Array(2n), desc: Float32Array(128n), scale }, strongest first, spread over the image. */
export function sift(gray, { maxFeatures = 1500, contrast = 0.006, edge = 10, scales = 3 } = {}) {
  const S = scales, sigma0 = 1.6, kf = 2 ** (1 / S);
  let { w, h, g } = gray;
  const cand = [], octs = [];
  let base = new Float32Array(w * h);
  blur(g, w, h, Math.sqrt(sigma0 * sigma0 - 0.25), base, new Float32Array(w * h));
  for (let o = 0; Math.min(w, h) >= 24 && o < 5; o++) {
    const n = w * h, tmp = new Float32Array(n), G = [base], D = [];
    let sig = sigma0;
    for (let i = 1; i < S + 3; i++) {
      const next = sig * kf, d = new Float32Array(n);
      blur(G[i - 1], w, h, Math.sqrt(next * next - sig * sig), d, tmp); G.push(d); sig = next;
    }
    for (let i = 0; i < S + 2; i++) { const d = new Float32Array(n), a = G[i], b = G[i + 1]; for (let j = 0; j < n; j++) d[j] = b[j] - a[j]; D.push(d); }
    octs.push({ w, h, G });
    const mul = 2 ** o, th0 = contrast * 0.6;
    for (let s = 1; s <= S; s++) {
      const A = D[s - 1], B = D[s], C = D[s + 1];
      for (let y = 6; y < h - 6; y++) for (let x = 6; x < w - 6; x++) {
        const i = y * w + x, v = B[i];
        if (v > th0) {
          if (v < B[i - 1] || v < B[i + 1] || v < B[i - w] || v < B[i + w] || v < A[i] || v < C[i]) continue;
          let ok = true;
          for (let yy = -w; yy <= w && ok; yy += w) for (let xx = -1; xx <= 1; xx++) { const j = i + yy + xx; if (v < A[j] || v < C[j] || v < B[j]) { ok = false; break; } }
          if (!ok) continue;
        } else if (v < -th0) {
          if (v > B[i - 1] || v > B[i + 1] || v > B[i - w] || v > B[i + w] || v > A[i] || v > C[i]) continue;
          let ok = true;
          for (let yy = -w; yy <= w && ok; yy += w) for (let xx = -1; xx <= 1; xx++) { const j = i + yy + xx; if (v > A[j] || v > C[j] || v > B[j]) { ok = false; break; } }
          if (!ok) continue;
        } else continue;
        const dx = (B[i + 1] - B[i - 1]) / 2, dy = (B[i + w] - B[i - w]) / 2, ds = (C[i] - A[i]) / 2;
        const dxx = B[i + 1] + B[i - 1] - 2 * v, dyy = B[i + w] + B[i - w] - 2 * v, dss = C[i] + A[i] - 2 * v;
        const dxy = (B[i + w + 1] - B[i + w - 1] - B[i - w + 1] + B[i - w - 1]) / 4;
        const dxs = (C[i + 1] - C[i - 1] - A[i + 1] + A[i - 1]) / 4, dys = (C[i + w] - C[i - w] - A[i + w] + A[i - w]) / 4;
        const tr = dxx + dyy, det = dxx * dyy - dxy * dxy;
        if (det <= 0 || tr * tr * edge >= (edge + 1) ** 2 * det) continue;
        const c00 = dyy * dss - dys * dys, c01 = dxs * dys - dxy * dss, c02 = dxy * dys - dyy * dxs;
        const dt = dxx * c00 + dxy * c01 + dxs * c02;
        if (Math.abs(dt) < 1e-18) continue;
        const ox = -(c00 * dx + c01 * dy + c02 * ds) / dt;
        const oy = -(c01 * dx + (dxx * dss - dxs * dxs) * dy + (dxs * dxy - dxx * dys) * ds) / dt;
        const os = -(c02 * dx + (dxs * dxy - dxx * dys) * dy + (dxx * dyy - dxy * dxy) * ds) / dt;
        if (Math.abs(ox) > 1 || Math.abs(oy) > 1 || Math.abs(os) > 1) continue;
        const val = Math.abs(v + 0.5 * (dx * ox + dy * oy + ds * os));
        if (val < contrast) continue;
        cand.push({ o, s, x: x + ox, y: y + oy, sig: sigma0 * 2 ** ((s + os) / S), r: val, px: (x + ox) * mul, py: (y + oy) * mul });
      }
    }
    const nw = w >> 1, nh = h >> 1, nb = new Float32Array(nw * nh), src = G[S];
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) nb[y * nw + x] = src[y * 2 * w + x * 2];
    base = nb; w = nw; h = nh;
  }
  // Strongest first, but cap each grid cell so textured background can't starve the object.
  cand.sort((a, b) => b.r - a.r);
  const gx = 10, gy = Math.max(1, Math.round(10 * gray.h / gray.w)), cap = Math.ceil(maxFeatures / (gx * gy) * 2.5);
  const cells = new Int32Array(gx * gy), keep = [], rest = [];
  for (const c of cand) {
    const k = Math.min(gy - 1, Math.floor(c.py / gray.h * gy)) * gx + Math.min(gx - 1, Math.floor(c.px / gray.w * gx));
    if (cells[k]++ < cap) keep.push(c); else rest.push(c);
    if (keep.length >= maxFeatures) break;
  }
  while (keep.length < maxFeatures && rest.length) keep.push(rest.shift());

  const feats = [];
  const hist = new Float32Array(36), sm = new Float32Array(36);
  for (const c of keep) {
    const { w: ow, h: oh, G } = octs[c.o], I = G[c.s], xi = Math.round(c.x), yi = Math.round(c.y);
    const sg = 1.5 * c.sig, rad = Math.round(3 * sg);
    hist.fill(0);
    for (let y = Math.max(1, yi - rad); y <= Math.min(oh - 2, yi + rad); y++) for (let x = Math.max(1, xi - rad); x <= Math.min(ow - 2, xi + rad); x++) {
      const i = y * ow + x, gx1 = I[i + 1] - I[i - 1], gy1 = I[i + ow] - I[i - ow];
      const wt = Math.exp(-((x - c.x) ** 2 + (y - c.y) ** 2) / (2 * sg * sg)) * Math.sqrt(gx1 * gx1 + gy1 * gy1);
      let b = Math.round((Math.atan2(gy1, gx1) / (2 * Math.PI)) * 36); if (b < 0) b += 36; if (b >= 36) b -= 36;
      hist[b] += wt;
    }
    for (let it = 0; it < 2; it++) { for (let i = 0; i < 36; i++) sm[i] = 0.25 * hist[(i + 35) % 36] + 0.5 * hist[i] + 0.25 * hist[(i + 1) % 36]; hist.set(sm); }
    let mx = 0; for (let i = 0; i < 36; i++) mx = Math.max(mx, hist[i]);
    if (!(mx > 0)) continue;
    let made = 0;
    for (let i = 0; i < 36 && made < 2; i++) {
      const l = hist[(i + 35) % 36], m = hist[i], r = hist[(i + 1) % 36];
      if (m < 0.8 * mx || m <= l || m < r) continue;
      feats.push({ c, a: (i + 0.5 * (l - r) / (l - 2 * m + r)) * 2 * Math.PI / 36 }); made++;
    }
  }
  const n = feats.length, xy = new Float32Array(2 * n), sc = new Float32Array(n), desc = new Float32Array(128 * n);
  const H = new Float32Array(6 * 6 * 9);
  for (let f = 0; f < n; f++) {
    const { c, a } = feats[f], { w: ow, h: oh, G } = octs[c.o], I = G[c.s], ca = Math.cos(a), sa = Math.sin(a);
    const cell = 3 * c.sig, rad = Math.min(Math.round(cell * Math.SQRT2 * 2.5), Math.max(ow, oh));
    H.fill(0);
    const xi = Math.round(c.x), yi = Math.round(c.y);
    for (let y = Math.max(1, yi - rad); y <= Math.min(oh - 2, yi + rad); y++) for (let x = Math.max(1, xi - rad); x <= Math.min(ow - 2, xi + rad); x++) {
      const dx = (x - c.x) / cell, dy = (y - c.y) / cell, u = ca * dx + sa * dy, v = -sa * dx + ca * dy;
      const cb = u + 1.5, rb = v + 1.5;
      if (cb <= -1 || cb >= 4 || rb <= -1 || rb >= 4) continue;
      const i = y * ow + x, gx1 = I[i + 1] - I[i - 1], gy1 = I[i + ow] - I[i - ow];
      const mag = Math.sqrt(gx1 * gx1 + gy1 * gy1) * Math.exp(-(u * u + v * v) / 8);
      let ob = (Math.atan2(gy1, gx1) - a) / (2 * Math.PI) * 8; ob -= Math.floor(ob / 8) * 8;
      const c0 = Math.floor(cb), r0 = Math.floor(rb), o0 = Math.floor(ob), fc = cb - c0, fr = rb - r0, fo = ob - o0;
      for (let rr = 0; rr < 2; rr++) for (let cc = 0; cc < 2; cc++) {
        const wt = mag * (rr ? fr : 1 - fr) * (cc ? fc : 1 - fc), k = ((r0 + rr + 1) * 6 + c0 + cc + 1) * 9;
        H[k + (o0 & 7)] += wt * (1 - fo); H[k + ((o0 + 1) & 7)] += wt * fo;
      }
    }
    const d = f * 128;
    let nn = 0;
    for (let r = 0; r < 4; r++) for (let q = 0; q < 4; q++) for (let o = 0; o < 8; o++) { const v = H[((r + 1) * 6 + q + 1) * 9 + o]; desc[d + r * 32 + q * 8 + o] = v; nn += v * v; }
    nn = 0.2 * Math.sqrt(nn); let s1 = 0;
    for (let i = 0; i < 128; i++) { const v = Math.min(nn, desc[d + i]); desc[d + i] = v; s1 += v; }
    for (let i = 0; i < 128; i++) desc[d + i] = Math.sqrt(desc[d + i] / (s1 || 1));
    const m = 2 ** c.o; // pixel-centre convention: octave pixel i covers full-res sample i*m
    xy[2 * f] = c.x * m + 0.5; xy[2 * f + 1] = c.y * m + 0.5; sc[f] = c.sig * m;
  }
  return { n, xy, desc, scale: sc };
}

/** Variance of the Laplacian: a cheap sharpness score used to reject motion-blurred frames. */
export function sharpness({ w, h, g }) {
  let s = 0, s2 = 0, n = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, l = g[i - 1] + g[i + 1] + g[i - w] + g[i + w] - 4 * g[i]; s += l; s2 += l * l; n++;
  }
  return (s2 / n - (s / n) ** 2) * 1e4;
}

// Orthonormal random projection (fixed seed) used to shortlist candidates before the full 128-D distance.
let PROJ = null;
const PD = 24;
function projection() {
  if (PROJ) return PROJ;
  let s = 7; const r = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
  const P = [];
  for (let i = 0; i < PD; i++) {
    const v = Float64Array.from({ length: 128 }, r);
    for (const p of P) { let d = 0; for (let k = 0; k < 128; k++) d += p[k] * v[k]; for (let k = 0; k < 128; k++) v[k] -= d * p[k]; }
    const l = Math.sqrt(v.reduce((a, b) => a + b * b, 0)); for (let k = 0; k < 128; k++) v[k] /= l;
    P.push(v);
  }
  PROJ = new Float32Array(PD * 128); P.forEach((p, i) => PROJ.set(p, i * 128));
  return PROJ;
}
function small(F) {
  if (F.small) return F.small;
  const P = projection(), n = F.n, o = new Float32Array(n * PD);
  for (let i = 0; i < n; i++) for (let k = 0; k < PD; k++) { let v = 0; for (let j = 0; j < 128; j++) v += P[k * 128 + j] * F.desc[i * 128 + j]; o[i * PD + k] = v; }
  return (F.small = o);
}

function oneWay(A, B, ratio2) {
  const a = small(A), b = small(B), na = A.n, nb = B.n, out = new Int32Array(na).fill(-1), K = 12;
  const bi = new Int32Array(K), bd = new Float32Array(K);
  for (let i = 0; i < na; i++) {
    const ia = i * PD; bd.fill(1e9); let worst = 1e9;
    for (let j = 0, jb = 0; j < nb; j++, jb += PD) {
      let d = 0;
      for (let k = 0; k < 8; k++) { const t = a[ia + k] - b[jb + k]; d += t * t; }
      if (d >= worst) continue;
      for (let k = 8; k < PD; k++) { const t = a[ia + k] - b[jb + k]; d += t * t; }
      if (d >= worst) continue;
      let p = K - 1; while (p > 0 && bd[p - 1] > d) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
      bd[p] = d; bi[p] = j; worst = bd[K - 1];
    }
    let d1 = 1e9, d2 = 1e9, best = -1; const da = i * 128;
    for (let q = 0; q < K; q++) {
      if (bd[q] >= 1e9) break;
      const db = bi[q] * 128; let d = 0;
      for (let k = 0; k < 128; k++) { const t = A.desc[da + k] - B.desc[db + k]; d += t * t; }
      if (d < d1) { d2 = d1; d1 = d; best = bi[q]; } else if (d < d2) d2 = d;
    }
    if (best >= 0 && d1 < 0.6 && d1 < ratio2 * d2) out[i] = best;
  }
  return out;
}

/** Mutual nearest neighbours passing Lowe's ratio test. Returns flat [i0, j0, i1, j1, ...]. */
export function match(A, B, ratio = 0.8) {
  if (!A.n || !B.n) return new Int32Array(0);
  const ab = oneWay(A, B, ratio * ratio), ba = oneWay(B, A, 1), out = [];
  for (let i = 0; i < A.n; i++) if (ab[i] >= 0 && ba[ab[i]] === i) out.push(i, ab[i]);
  return Int32Array.from(out);
}
