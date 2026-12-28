// Present only inside the Android app (see android/.../MainActivity.java).
const A = globalThis.SplatlabAndroid; export const inApp = !!A;
/** Save to Downloads/Splatlab in pieces, because a big model does not fit in one bridge call. */
export async function saveNative(name, bytes) {
  if (!A.saveStart(name, 'application/octet-stream')) return false; const N = 3 * 512 * 1024;
  for (let i = 0; i < bytes.length; i += N) { const u = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => no(r.error); r.readAsDataURL(new Blob([bytes.subarray(i, i + N)])); }); if (!A.saveChunk(u.slice(u.indexOf(',') + 1))) return false; } return A.saveEnd();
}
const awake = new Set(); export const keepAwake = (who, on) => { if (on) awake.add(who); else awake.delete(who); A?.keepAwake(awake.size > 0); };
/** The phone's back button: close what is on top. Returns true when there was something to close. */
globalThis.splatlabBack = () => { const d = [...document.querySelectorAll('dialog[open]')].pop(); if (d) { d.close(); return true; } const c = document.querySelector('.cam .bar button'); if (c) { c.click(); return true; } return false; };
