// Defect history: searchable, filterable list of every inspection.
import { api, esc, fmtDate, pct, pretty, sevChip, statusChip } from './core.js';

const f = { category: '', status: '', source: '', q: '', offset: 0, limit: 25 };
let LABELS = {};  // product code -> readable name

export async function initHistory(el, { openInspection }) {
  const cats = await api('/api/categories');
  LABELS = Object.fromEntries(cats.map(c => [c.name, c.label]));
  el.innerHTML = `
  <div class="page-head"><div><h1>Defect history</h1><p>Every inspection is stored in the database and indexed in FAISS for similarity search.</p></div></div>
  <div class="card">
    <div class="toolbar" style="margin-bottom:14px">
      <input type="search" id="h-q" placeholder="Search file, machine, defect, root cause…" style="max-width:320px">
      <select id="h-cat" style="width:auto"><option value="">All products</option>${cats.map(c => `<option value="${c.name}">${esc(c.label)}</option>`).join('')}</select>
      <select id="h-status" style="width:auto"><option value="">All results</option><option value="defective">Defective</option><option value="normal">Pass</option></select>
      <select id="h-src" style="width:auto"><option value="">All sources</option><option value="upload">Your inspections</option><option value="seed">Seeded history</option></select>
    </div>
    <div class="table-wrap"><table class="tbl click"><thead><tr><th></th><th>#</th><th>When</th><th>File</th><th>Product</th><th>Result</th><th>Score</th><th>Defect type</th><th>Severity</th><th>Root cause</th><th>Machine</th></tr></thead><tbody id="h-rows"></tbody></table></div>
    <div class="pager"><span id="h-info"></span><div class="toolbar"><button class="btn" id="h-prev">← Prev</button><button class="btn" id="h-next">Next →</button></div></div>
  </div>`;
  let t;
  el.querySelector('#h-q').addEventListener('input', e => { clearTimeout(t); t = setTimeout(() => { f.q = e.target.value; f.offset = 0; load(el, openInspection); }, 250); });
  for (const [id, key] of [['#h-cat', 'category'], ['#h-status', 'status'], ['#h-src', 'source']])
    el.querySelector(id).addEventListener('change', e => { f[key] = e.target.value; f.offset = 0; load(el, openInspection); });
  el.querySelector('#h-prev').addEventListener('click', () => { f.offset = Math.max(0, f.offset - f.limit); load(el, openInspection); });
  el.querySelector('#h-next').addEventListener('click', () => { f.offset += f.limit; load(el, openInspection); });
  await load(el, openInspection);
}

export async function load(el, openInspection) {
  const qs = new URLSearchParams(Object.entries(f).filter(([, v]) => v !== '' && v != null));
  const d = await api(`/api/inspections?${qs}`);
  el.querySelector('#h-rows').innerHTML = d.items.map(r => `<tr data-id="${r.id}">
    <td><img class="thumb" src="${r.overlay_url}" loading="lazy" alt=""></td><td class="num muted">${r.id}</td><td class="small">${fmtDate(r.created_at)}</td>
    <td class="small" style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(r.filename)}">${esc(r.filename)}${r.source === 'seed' ? ' <span class="chip outline" style="font-size:10px">seed</span>' : ''}</td>
    <td>${esc(LABELS[r.category] || pretty(r.category))}</td><td>${statusChip(r.is_anomalous)}</td><td class="num">${r.anomaly_score.toFixed(2)}</td>
    <td>${esc(pretty(r.defect_type))}${r.defect_confidence ? ` <span class="muted small">${pct(r.defect_confidence)}</span>` : ''}</td><td>${sevChip(r.severity)}</td>
    <td class="small">${esc(r.root_cause || '-')}${r.confirmed ? ' <span class="chip good xs">confirmed</span>' : ''}</td><td class="small muted">${esc(r.machine_id || '-')}</td></tr>`).join('')
    || `<tr><td colspan="11" class="muted" style="padding:30px;text-align:center">No inspections match these filters.</td></tr>`;
  el.querySelector('#h-info').textContent = d.total ? `${f.offset + 1}-${Math.min(f.offset + f.limit, d.total)} of ${d.total.toLocaleString()}` : '0 results';
  el.querySelector('#h-prev').disabled = f.offset === 0;
  el.querySelector('#h-next').disabled = f.offset + f.limit >= d.total;
  el.querySelectorAll('#h-rows tr[data-id]').forEach(tr => tr.addEventListener('click', () => openInspection(+tr.dataset.id)));
}
