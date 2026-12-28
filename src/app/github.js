// Talks to GitHub straight from the phone (api.github.com allows browser calls). The token stays on the device.
import { joinParts, splitParts } from '../core/bundle.js';
export const INBOX = 'claude-inbox', CLOUD = 'splatlab-cloud';
const b64 = (u) => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result.slice(r.result.indexOf(',') + 1)); r.onerror = () => no(r.error); r.readAsDataURL(new Blob([u])); });
export class GitHub {
  constructor({ repo, token }) { if (!/^[\w.-]+\/[\w.-]+$/.test(repo || '')) throw new Error('Enter the repository as owner/name.'); if (!token) throw new Error('Add a GitHub access token in Settings first.'); this.repo = repo; this.token = token; }
  async api(path, { method = 'GET', body, raw = false, ok404 = false } = {}) {
    let r; try { r = await fetch(`https://api.github.com${path}`, { method, cache: 'no-store', headers: { Authorization: `Bearer ${this.token}`, Accept: raw ? 'application/vnd.github.raw+json' : 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28', ...(body ? { 'Content-Type': 'application/json' } : {}) }, body: body ? JSON.stringify(body) : undefined }); } catch { throw new Error('Could not reach GitHub. Check your connection and try again.'); }
    if (r.status === 404 && ok404) return null; if (!r.ok) { const m = await r.json().then((j) => j.message).catch(() => ''); throw new Error(r.status === 401 ? 'GitHub rejected the access token. It may have expired.' : r.status === 403 || r.status === 404 ? `GitHub refused access to ${this.repo}. Check that the token covers this repository with Contents (read and write)${/dispatch/.test(path) ? ' and Actions (read and write)' : ''}.` : `GitHub error ${r.status}: ${m}`); }
    return r.status === 204 ? null : raw ? new Uint8Array(await r.arrayBuffer()) : r.json();
  }
  info() { return this.api(`/repos/${this.repo}`); }
  /** Commit files [{path, data}] to a branch, creating it as an orphan so scans never bloat the code history. */
  async commit(branch, files, message, onProgress = () => {}) {
    const R = `/repos/${this.repo}`, tree = []; for (let i = 0; i < files.length; i++) { onProgress(i / files.length); const b = await this.api(`${R}/git/blobs`, { method: 'POST', body: { content: await b64(files[i].data), encoding: 'base64' } }); tree.push({ path: files[i].path, mode: '100644', type: 'blob', sha: b.sha }); } onProgress(1);
    for (let k = 0; k < 4; k++) { const ref = await this.api(`${R}/git/ref/heads/${branch}`, { ok404: true }), parent = ref?.object.sha, base = parent ? (await this.api(`${R}/git/commits/${parent}`)).tree.sha : undefined, t = await this.api(`${R}/git/trees`, { method: 'POST', body: { tree, ...(base ? { base_tree: base } : {}) } }), c = await this.api(`${R}/git/commits`, { method: 'POST', body: { message, tree: t.sha, parents: parent ? [parent] : [] } }); try { if (parent) await this.api(`${R}/git/refs/heads/${branch}`, { method: 'PATCH', body: { sha: c.sha } }); else await this.api(`${R}/git/refs`, { method: 'POST', body: { ref: `refs/heads/${branch}`, sha: c.sha } }); return c.sha; } catch (e) { if (k === 3 || !/error 4(09|22)/.test(e.message)) throw e; } } // someone else pushed: rebuild on top
  }
  async list(branch, dir) { const t = await this.api(`/repos/${this.repo}/contents/${dir}?ref=${branch}&per_page=100`, { ok404: true }); return Array.isArray(t) ? t : []; }
  blob(sha) { return this.api(`/repos/${this.repo}/git/blobs/${sha}`, { raw: true }); }
  async json(branch, path) { const u = await this.api(`/repos/${this.repo}/contents/${path}?ref=${branch}`, { raw: true, ok404: true }); return u && JSON.parse(new TextDecoder().decode(u)); }
  async fetchBundle(branch, dir, onProgress = () => {}) { const l = (await this.list(branch, dir)).filter((x) => /^bundle\.zip(\.part\d+)?$/.test(x.name)).sort((a, b) => (a.name < b.name ? -1 : 1)); if (!l.length) return null; const p = []; for (let i = 0; i < l.length; i++) { onProgress(i / l.length); p.push(await this.blob(l[i].sha)); } return joinParts(p); }
  /** Claude input mode: put the whole project in the inbox branch for Claude Code to pick up. */
  async sendToClaude(slug, zip, request, onProgress) { const dir = `inbox/${slug}`, enc = new TextEncoder(); await this.commit(INBOX, [...splitParts(zip).map((p) => ({ path: `${dir}/${p.name}`, data: p.data })), { path: `${dir}/REQUEST.md`, data: enc.encode(`${request || 'No request was written. Unpack the bundle, look it over and suggest improvements.'}\n`) }], `Splatlab bundle: ${slug}`, onProgress); return dir; }
  async outbox() { return (await this.list(INBOX, 'outbox')).filter((x) => x.type === 'dir').map((x) => x.name).sort().reverse(); }
  /** Cloud job: upload the bundle, then start the workflow. */
  async startJob(id, kind, zip, options, onProgress) { const dir = `jobs/${id}/in`, enc = new TextEncoder(); await this.commit(CLOUD, [...splitParts(zip).map((p) => ({ path: `${dir}/${p.name}`, data: p.data })), { path: `jobs/${id}/job.json`, data: enc.encode(JSON.stringify({ kind, options })) }], `Job ${id}: ${kind}`, onProgress); const { default_branch: ref } = await this.info(); await this.api(`/repos/${this.repo}/actions/workflows/cloud.yml/dispatches`, { method: 'POST', body: { ref, inputs: { job: id } } }); }
  status(id) { return this.json(CLOUD, `jobs/${id}/status.json`); }
}
