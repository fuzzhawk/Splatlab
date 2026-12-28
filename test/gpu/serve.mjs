// Tiny static server + Chromium with software WebGPU, shared by GPU tests and cloud training.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module';
const ROOT = path.resolve(import.meta.dirname, '../..'), MIME = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png' };
export async function open(roots = [ROOT], { args = [], page: po = {} } = {}) {
  roots = roots.map((r) => path.resolve(r));
  const srv = http.createServer((q, r) => {
    const u = decodeURIComponent(q.url.split('?')[0]); if (u === '/blank') { r.setHeader('content-type', 'text/html'); return r.end('<!doctype html><title>t</title>'); }
    for (const root of roots) { let f = path.join(root, path.normalize(u)); if (!f.startsWith(root)) continue; if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, 'index.html'); if (fs.existsSync(f)) { r.setHeader('content-type', MIME[path.extname(f)] || 'application/octet-stream'); return fs.createReadStream(f).pipe(r); } }
    r.statusCode = 404; r.end();
  });
  await new Promise((k) => srv.listen(0, '127.0.0.1', k));
  let pw; try { pw = await import('playwright'); } catch { const rq = createRequire(import.meta.url); pw = rq(rq.resolve('playwright', { paths: [ROOT, ...(process.env.NODE_PATH || '').split(':').filter(Boolean), '/opt/node22/lib/node_modules', '/usr/local/lib/node_modules'] })); }
  const chromium = pw.chromium || pw.default.chromium;
  const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', ...args] });
  const ctx = await browser.newContext(po), page = await ctx.newPage();
  page.on('console', (m) => { if (process.env.VERBOSE || m.type() === 'error' || m.type() === 'warning') console.log(`[page ${m.type()}]`, m.text()); }); page.on('pageerror', (e) => console.log('[pageerror]', e.message));
  const url = `http://127.0.0.1:${srv.address().port}`;
  return { page, ctx, browser, url, close: async () => { await browser.close(); srv.close(); } };
}
