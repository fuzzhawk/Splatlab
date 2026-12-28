/** OBJ + MTL text (unrigged), the format Mixamo's own auto-rigger likes alongside FBX. */
export function writeObj({ mesh, name = 'Splatlab', texture = 'color.jpg', normal = 'normal.png' }) {
  const o = [`# Splatlab`, `mtllib ${name}.mtl`, `o ${name}`], { pos, nrm, uv, idx } = mesh, f = (v) => +v.toFixed(6);
  for (let i = 0; i < pos.length; i += 3) o.push(`v ${f(pos[i])} ${f(pos[i + 1])} ${f(pos[i + 2])}`); if (uv) for (let i = 0; i < uv.length; i += 2) o.push(`vt ${f(uv[i])} ${f(1 - uv[i + 1])}`); for (let i = 0; i < nrm.length; i += 3) o.push(`vn ${f(nrm[i])} ${f(nrm[i + 1])} ${f(nrm[i + 2])}`);
  o.push(`usemtl ${name}_Material`, 's 1'); for (let i = 0; i < idx.length; i += 3) o.push('f ' + [0, 1, 2].map((k) => { const a = idx[i + k] + 1; return uv ? `${a}/${a}/${a}` : `${a}//${a}`; }).join(' '));
  return { obj: o.join('\n') + '\n', mtl: `newmtl ${name}_Material\nKd 1 1 1\nKs 0.04 0.04 0.04\nNs 20\nmap_Kd ${texture}\nmap_Bump ${normal}\n` };
}
