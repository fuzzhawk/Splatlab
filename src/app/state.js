// Shared app state, undo history and long-job wrapper.
import * as store from './store.js'; import { h, btn, toast } from './ui.js'; import { abort, run } from './jobs.js';
export const S = { p: store.blank(), stage: 'scan', vp: null, sel: null, render: () => {}, header: () => {}, busy: null };
let past = [], future = []; export const canUndo = () => past.length, canRedo = () => future.length;
export function act(label, redo, undo) { redo(); past.push({ label, redo, undo }); if (past.length > 40) past.shift(); future = []; S.header(); }
export const undo = () => { const a = past.pop(); if (a) { a.undo(); future.push(a); toast(`Undid: ${a.label}`, 1500); S.header(); S.render(); } }; export const redo = () => { const a = future.pop(); if (a) { a.redo(); past.push(a); toast(`Redid: ${a.label}`, 1500); S.header(); S.render(); } }; export const forget = () => { past = []; future = []; S.header(); };
let t = null; const dirty = new Set();
export function persist(...sections) { sections.forEach((s) => dirty.add(s)); clearTimeout(t); t = setTimeout(flush, 500); }
export async function flush() { clearTimeout(t); if (!dirty.size) return; const s = [...dirty]; dirty.clear(); try { await store.save(S.p, s); } catch (e) { toast(e.message, 6000); } S.header(); }
export const log = (what, data = {}) => { S.p.log.push({ at: new Date().toISOString(), what, ...data }); persist('log'); };
/** Run a worker job with a progress panel. Returns undefined if cancelled or failed (after telling the user why). */
export async function job(title, fn, { stop = null, cancel = abort } = {}) {
  if (S.busy) { toast('Another job is still running.'); return undefined; } const bar = h('progress', { max: 1, value: 0, 'aria-label': title }), msg = h('p', { class: 'note' }, 'Starting'), t0 = performance.now(); S.busy = { title, bar, msg, stop, cancel: () => { S.busy.cancelled = true; cancel(); } }; S.render(); let lock = null; try { lock = await navigator.wakeLock?.request('screen'); } catch { /* optional */ }
  try { const r = await fn((label, v, info) => { if (!S.busy) return; bar.value = v || 0; const left = v > 0.08 && label === 'Training' ? (performance.now() - S.busy.t0) / (v - S.busy.v0) * (1 - v) : 0; if (label === 'Training' && !S.busy.t0) { S.busy.t0 = performance.now(); S.busy.v0 = v; } msg.textContent = `${label}, ${Math.round((v || 0) * 100)}%${info?.n ? `. ${info.n.toLocaleString('en-US')} splats` : ''}${left > 0 && Number.isFinite(left) ? `. About ${left > 90000 ? `${Math.round(left / 60000)} min` : `${Math.round(left / 1000)} s`} left` : ''}`; S.onProgress?.(info); }); log(title, { seconds: Math.round((performance.now() - t0) / 1000) }); return r; } catch (e) { if (!S.busy?.cancelled) { toast(e.message, 7000); log(title, { error: e.message }); console.warn(title, e); } return undefined; } finally { S.busy = null; lock?.release?.(); S.render(); }
}
export const busyTray = () => { const b = S.busy; return [h('h2', {}, b.title), b.bar, b.msg, h('div', { class: 'row' }, b.stop ? btn(b.stop, () => { run('stop', {}); b.msg.textContent = 'Finishing up'; }, { kind: 'main' }) : null, btn('Cancel', () => b.cancel()))]; };
