// WGSL for the on-device Gaussian splat trainer.
// project -> coarse bin (64px) -> fine bin (8px) -> rasterise + backprop per tile -> chain rule + Adam.
export const FINE_CAP = 768;
// Splat footprint in standard deviations. The gradient check widens it so the hard cut-off doesn't pollute finite differences.
const SIGMAS = globalThis.SPLAT_SIGMAS || 3;
const U = /* wgsl */`
struct U {
  r0: vec4f, r1: vec4f, r2: vec4f,          // world->camera rows (R | t)
  fx: f32, fy: f32, cx: f32, cy: f32,
  w: u32, h: u32, n: u32, step: u32,
  tx: u32, ty: u32, cx64: u32, ccap: u32,
  bg: vec4f,
  lrPos: f32, lrScale: f32, lrQuat: f32, lrOpac: f32,
  lrColor: f32, maxLogScale: f32, opacReg: f32, flatReg: f32,
};
@group(0) @binding(0) var<uniform> u: U;
struct Proj { mean: vec2f, rad: vec2f, inv: vec3f, alpha: f32, color: vec3f, id: u32 };
struct Splat { pos: vec4f, scale: vec4f, quat: vec4f, color: vec4f };
fn rotm(q0: vec4f) -> mat3x3f { // columns
  let q = normalize(q0); let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  return mat3x3f(
    vec3f(1 - 2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)),
    vec3f(2*(x*y-w*z), 1 - 2*(x*x+z*z), 2*(y*z+w*x)),
    vec3f(2*(x*z+w*y), 2*(y*z-w*x), 1 - 2*(x*x+y*y)));
}
const BLUR = 0.3; const SIG = f32(${SIGMAS}); const CUT = 0.5 * SIG * SIG;
`;

export const PROJECT = U + /* wgsl */`
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read> splats: array<Splat>;
@group(0) @binding(3) var<storage, read_write> proj: array<Proj>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x; if (r >= u.n) { return; }
  let id = order[r]; let s = splats[id]; var o: Proj; o.id = id; o.rad = vec2f(-1.0);
  let p = vec4f(s.pos.xyz, 1.0); let c = vec3f(dot(u.r0, p), dot(u.r1, p), dot(u.r2, p));
  if (c.z > 0.05) {
    let iz = 1.0 / c.z; let m = vec2f(u.fx * c.x * iz + u.cx, u.fy * c.y * iz + u.cy);
    let j0 = vec3f(u.fx * iz, 0.0, -u.fx * c.x * iz * iz); let j1 = vec3f(0.0, u.fy * iz, -u.fy * c.y * iz * iz);
    // rows of J * Rcam
    let k0 = j0.x * u.r0.xyz + j0.z * u.r2.xyz; let k1 = j1.y * u.r1.xyz + j1.z * u.r2.xyz;
    let R = rotm(s.quat); let d = exp(s.scale.xyz);
    let a0 = (k0 * R) * d; let a1 = (k1 * R) * d;
    let s00 = dot(a0, a0) + BLUR; let s01 = dot(a0, a1); let s11 = dot(a1, a1) + BLUR;
    let det = s00 * s11 - s01 * s01; let rad = SIG * sqrt(vec2f(s00, s11));
    if (det > 0.0 && all(m + rad > vec2f(0.0)) && all(m - rad < vec2f(f32(u.w), f32(u.h))) && max(rad.x, rad.y) < 4.0 * f32(max(u.w, u.h))) {
      o.mean = m; o.rad = rad; o.inv = vec3f(s11, -s01, s00) / det; o.alpha = 1.0 / (1.0 + exp(-s.pos.w)); o.color = s.color.rgb;
    }
  }
  proj[r] = o;
}`;

export const COARSE = U + /* wgsl */`
@group(0) @binding(1) var<storage, read> proj: array<Proj>;
@group(0) @binding(2) var<storage, read_write> list: array<u32>;
@group(0) @binding(3) var<storage, read_write> count: array<u32>;
var<workgroup> cnt: array<u32, 64>;
fn hit(r: u32, lo: vec2f, hi: vec2f) -> bool { let m = proj[r].mean; let q = proj[r].rad; return q.x > 0.0 && all(m + q > lo) && all(m - q < hi); }
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = g.y * u.cx64 + g.x; let lo = vec2f(g.xy) * 64.0; let hi = lo + 64.0;
  let a = u.n * li / 64u; let b = u.n * (li + 1u) / 64u; var c = 0u;
  for (var r = a; r < b; r++) { if (hit(r, lo, hi)) { c++; } }
  cnt[li] = c; workgroupBarrier();
  var o = 0u; for (var i = 0u; i < li; i++) { o += cnt[i]; }
  if (li == 63u) { count[tile] = min(o + c, u.ccap); }
  for (var r = a; r < b; r++) { if (hit(r, lo, hi)) { if (o < u.ccap) { list[tile * u.ccap + o] = r; } o++; } }
}`;

export const FINE = U + /* wgsl */`
@group(0) @binding(1) var<storage, read> proj: array<Proj>;
@group(0) @binding(2) var<storage, read> clist: array<u32>;
@group(0) @binding(3) var<storage, read> ccount: array<u32>;
@group(0) @binding(4) var<storage, read_write> list: array<u32>;
@group(0) @binding(5) var<storage, read_write> count: array<u32>;
const CAP = ${FINE_CAP}u;
var<workgroup> cnt: array<u32, 64>;
fn hit(r: u32, c: vec2f) -> bool {
  let p = proj[r]; let d = max(abs(c - p.mean) - 4.0, vec2f(0.0));
  return all(d < p.rad);
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = g.y * u.tx + g.x; let mid = vec2f(g.xy) * 8.0 + 4.0; let ct = (g.y / 8u) * u.cx64 + g.x / 8u;
  let n = ccount[ct]; let base = ct * u.ccap; let a = n * li / 64u; let b = n * (li + 1u) / 64u; var c = 0u;
  for (var i = a; i < b; i++) { if (hit(clist[base + i], mid)) { c++; } }
  cnt[li] = c; workgroupBarrier();
  var o = 0u; for (var i = 0u; i < li; i++) { o += cnt[i]; }
  if (li == 63u) { count[tile] = min(o + c, CAP); }
  if (o >= CAP) { return; }
  for (var i = a; i < b; i++) { let r = clist[base + i]; if (hit(r, mid)) { if (o < CAP) { list[tile * CAP + o] = r; } o++; } }
}`;

// Backward pass: gradients are summed over the tile in workgroup memory first, so each splat costs
// one atomic add per tile instead of one per pixel. That is what makes this viable on mobile GPUs.
export const RASTER = U + /* wgsl */`
@group(0) @binding(1) var<storage, read> proj: array<Proj>;
@group(0) @binding(2) var<storage, read> list: array<u32>;
@group(0) @binding(3) var<storage, read> count: array<u32>;
@group(0) @binding(4) var<storage, read> target_: array<u32>;
@group(0) @binding(5) var<storage, read_write> grad: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> image: array<vec4f>;
const CAP = ${FINE_CAP}u; const B = 7u; const G = 9u; const S = 63u;
var<workgroup> acc: array<f32, 4032>;
var<workgroup> total: u32;
var<workgroup> last: atomic<u32>; // deepest list entry any pixel in the tile still needs
var<workgroup> depth: u32;
fn addf(i: u32, v: f32) {
  var o = atomicLoad(&grad[i]);
  loop { let r = atomicCompareExchangeWeak(&grad[i], o, bitcast<u32>(bitcast<f32>(o) + v)); if (r.exchanged) { break; } o = r.old_value; }
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = g.y * u.tx + g.x; if (li == 0u) { total = count[tile]; }
  let n = workgroupUniformLoad(&total); let base = tile * CAP;
  let xy = g.xy * 8u + vec2u(li % 8u, li / 8u); let px = vec2f(xy) + 0.5; let inside = xy.x < u.w && xy.y < u.h;
  var C = vec3f(0.0); var T = 1.0; var mine = 0u;
  if (inside) {
    for (var k = 0u; k < n; k++) {
      let p = proj[list[base + k]]; let d = px - p.mean;
      let e = 0.5 * (p.inv.x * d.x * d.x + 2.0 * p.inv.y * d.x * d.y + p.inv.z * d.y * d.y); if (e > CUT) { continue; }
      let a = min(p.alpha * exp(-e), 0.995); C += T * a * p.color; T *= 1.0 - a; mine = k + 1u; if (T < 0.002) { break; }
    }
  }
  atomicMax(&last, mine); workgroupBarrier(); if (li == 0u) { depth = atomicLoad(&last); } let m = workgroupUniformLoad(&depth);
  let full = C + T * u.bg.rgb; var gc = vec3f(0.0);
  if (inside) {
    let i = xy.y * u.w + xy.x; let t = unpack4x8unorm(target_[i]); let err = (full - t.rgb) * t.a; // alpha 0 = ignore this pixel
    gc = err / sqrt(err * err + 1e-4); image[i] = vec4f(full, dot(abs(err), vec3f(1.0 / 3.0)));
  }
  var A = vec3f(0.0); T = 1.0; var live = inside;
  for (var k = 0u; k < m; k += B) {
    for (var j = 0u; j < B; j++) {
      var v = array<f32, 9>();
      if (live && k + j < m) {
        let p = proj[list[base + k + j]]; let d = px - p.mean; let q = vec2f(p.inv.x * d.x + p.inv.y * d.y, p.inv.y * d.x + p.inv.z * d.y); let e = 0.5 * dot(q, d);
        if (e <= CUT) {
          let raw = p.alpha * exp(-e); let a = min(raw, 0.995); A += T * a * p.color;
          let ga = select(dot(gc, T * p.color - (full - A) / (1.0 - a)) * a, 0.0, raw > 0.995);
          v = array<f32, 9>(ga * q.x, ga * q.y, 0.5 * ga * q.x * q.x, 0.5 * ga * q.x * q.y, 0.5 * ga * q.y * q.y, ga, T * a * gc.x, T * a * gc.y, T * a * gc.z);
          T *= 1.0 - a; if (T < 0.002) { live = false; }
        }
      }
      for (var c = 0u; c < G; c++) { acc[li * S + j * G + c] = v[c]; }
    }
    workgroupBarrier();
    if (li < S && k + li / G < m) { var s = 0.0; for (var q = 0u; q < 64u; q++) { s += acc[q * S + li]; } if (s != 0.0) { addf(list[base + k + li / G] * G + li % G, s); } }
    workgroupBarrier();
  }
}`;

export const UPDATE = U + /* wgsl */`
@group(0) @binding(1) var<storage, read> proj: array<Proj>;
@group(0) @binding(2) var<storage, read> grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> splats: array<Splat>;
@group(0) @binding(4) var<storage, read_write> adam: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> stats: array<vec4f>;
fn adam4(i: u32, g: vec4f, lr: vec4f) -> vec4f {
  let m = 0.9 * adam[i] + 0.1 * g; let v = 0.999 * adam[i + 4u] + 0.001 * g * g; adam[i] = m; adam[i + 4u] = v;
  let t = f32(min(u.step, 20000u)); let mh = m / (1.0 - pow(0.9, t)); let vh = v / (1.0 - pow(0.999, t));
  return -lr * mh / (sqrt(vh) + 1e-6);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let r = gid.x; if (r >= u.n) { return; }
  let q = proj[r]; if (q.rad.x < 0.0) { return; }
  let id = q.id; var s = splats[id]; let b = r * 9u;
  let gm = vec2f(grad[b], grad[b + 1u]); let gs = vec3f(grad[b + 2u], grad[b + 3u], grad[b + 4u]); let ge = grad[b + 5u]; let gc = vec3f(grad[b + 6u], grad[b + 7u], grad[b + 8u]);
  if (gc.x == 0.0 && gc.y == 0.0 && ge == 0.0) { return; }
  let p = vec4f(s.pos.xyz, 1.0); let c = vec3f(dot(u.r0, p), dot(u.r1, p), dot(u.r2, p)); let iz = 1.0 / c.z; let iz2 = iz * iz;
  let j0 = vec3f(u.fx * iz, 0.0, -u.fx * c.x * iz2); let j1 = vec3f(0.0, u.fy * iz, -u.fy * c.y * iz2);
  let k0 = j0.x * u.r0.xyz + j0.z * u.r2.xyz; let k1 = j1.y * u.r1.xyz + j1.z * u.r2.xyz;
  let R = rotm(s.quat); let d = exp(s.scale.xyz); let a0 = (k0 * R) * d; let a1 = (k1 * R) * d;
  // dL/dA = 2 * dL/dSigma * A
  let d0 = 2.0 * (gs.x * a0 + gs.y * a1); let d1 = 2.0 * (gs.y * a0 + gs.z * a1);
  let gScale = d0 * a0 + d1 * a1;
  // dL/dR[row][col] = (J Rcam)^T dL/dA D, stored as columns
  let e0 = d0 * d; let e1 = d1 * d;
  let GR = mat3x3f(k0 * e0.x + k1 * e1.x, k0 * e0.y + k1 * e1.y, k0 * e0.z + k1 * e1.z);
  let ql = length(s.quat); let qn = s.quat / ql; let x = qn.x; let y = qn.y; let z = qn.z; let w = qn.w;
  let m00 = GR[0].x; let m10 = GR[0].y; let m20 = GR[0].z; let m01 = GR[1].x; let m11 = GR[1].y; let m21 = GR[1].z; let m02 = GR[2].x; let m12 = GR[2].y; let m22 = GR[2].z;
  var gq = 2.0 * vec4f(
    y * (m01 + m10) + z * (m02 + m20) - 2.0 * x * (m11 + m22) + w * (m21 - m12),
    x * (m01 + m10) + z * (m12 + m21) - 2.0 * y * (m00 + m22) + w * (m02 - m20),
    x * (m02 + m20) + y * (m12 + m21) - 2.0 * z * (m00 + m11) + w * (m10 - m01),
    z * (m10 - m01) + y * (m02 - m20) + x * (m21 - m12));
  gq = (gq - qn * dot(gq, qn)) / ql;
  // position: through the projected mean and through the Jacobian
  var gp = j0 * gm.x + j1 * gm.y;
  // B = Rcam * R * D (rows), dL/dJ = dL/dA * B^T
  let B0 = (u.r0.xyz * R) * d; let B1 = (u.r1.xyz * R) * d; let B2 = (u.r2.xyz * R) * d;
  let J00 = dot(d0, B0); let J02 = dot(d0, B2); let J11 = dot(d1, B1); let J12 = dot(d1, B2);
  gp.x += -u.fx * iz2 * J02; gp.y += -u.fy * iz2 * J12;
  gp.z += -u.fx * iz2 * J00 - u.fy * iz2 * J11 + 2.0 * iz2 * iz * (u.fx * c.x * J02 + u.fy * c.y * J12);
  let gw = u.r0.xyz * gp.x + u.r1.xyz * gp.y + u.r2.xyz * gp.z;

  let op = q.alpha; let i = id * 8u;
  let up = adam4(i, vec4f(gw, ge * (1.0 - op) + u.opacReg * op * (1.0 - op)), vec4f(vec3f(u.lrPos), u.lrOpac));
  s.pos += up; s.pos.w = clamp(s.pos.w, -9.0, 9.0);
  // Push the thinnest axis flatter: disc-like splats give cleaner surfaces when meshing.
  let mn = min(s.scale.x, min(s.scale.y, s.scale.z)); let thin = select(vec3f(0.0), vec3f(1.0), s.scale.xyz == vec3f(mn));
  s.scale += adam4(i + 1u, vec4f(gScale + thin * u.flatReg * exp(mn), 0.0), vec4f(vec3f(u.lrScale), 0.0));
  s.scale = vec4f(clamp(s.scale.xyz, vec3f(-12.0), vec3f(u.maxLogScale)), 0.0);
  s.quat = normalize(s.quat + adam4(i + 2u, gq, vec4f(u.lrQuat)));
  s.color += adam4(i + 3u, vec4f(gc, 0.0), vec4f(vec3f(u.lrColor), 0.0));
  splats[id] = s;
  stats[id] += vec4f(length(gm), 1.0, 0.0, 0.0); stats[id].z = max(stats[id].z, max(q.rad.x, q.rad.y) / SIG);
}`;
