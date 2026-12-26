// Dashboard: KPIs, trend, defect breakdowns, recent inspections.
import { api, countUp, esc, fmtDate, icon, pct, pretty, sevChip, statusChip } from './core.js';

// The latest inspected parts ride past on a conveyor belt (pauses on hover/focus; click opens the inspection).
// The list is drawn twice so the loop is seamless; the copy is hidden from screen readers and the tab order.
function lineFeedHTML(recent) {
  if (!recent?.length) return '';
  const item = (r, copy) => `<button class="lf-item ${r.is_anomalous ? 'bad' : 'good'}" data-id="${r.id}" ${copy ? 'tabindex="-1" aria-hidden="true"' : ''}
      aria-label="Inspection ${r.id}: ${esc(label(r.category))}, ${r.is_anomalous ? `defective (${esc(pretty(r.defect_type))})` : 'pass'}">
      <img src="${r.overlay_url}" alt="" loading="lazy"><span class="lf-light">${r.is_anomalous ? 'Defect' : 'Pass'}</span>
      <span class="lf-meta"><b>${esc(label(r.category))}</b><span>#${r.id} · ${r.is_anomalous ? esc(pretty(r.defect_type)) : 'ok'}</span></span></button>`;
  const list = recent.map(r => item(r, false)).join(''), copy = recent.map(r => item(r, true)).join('');
  return `<div class="card line-feed">
    <div class="lf-head"><span class="eyebrow"><i class="live-dot"></i> Production line feed</span>
      <span class="small muted">Latest ${recent.length} parts off the line · hover to pause · click one to open it</span></div>
    <div class="lf-track"><div class="lf-belt" style="--belt-time:${Math.max(30, recent.length * 5)}s">${list}${copy}</div></div></div>`;
}
import { hbars, stackedBars } from './charts.js';

const opts = { days: 30, seed: true };
const SEV_COLOR = { critical: 'var(--critical)', high: 'var(--serious)', medium: 'var(--warning)', low: '#8a929e' };

export async function initDashboard(el, { openInspection, go }) {
  el.innerHTML = `
  <div class="page-head"><div><h1>Quality dashboard</h1><p>Live overview of inspections, defects and their root causes.</p></div>
    <div class="toolbar"><div class="seg" id="d-range"><button data-d="7">7 days</button><button data-d="30" class="active">30 days</button><button data-d="90">90 days</button></div>
    <label class="check"><input type="checkbox" id="d-seed" checked> Include seeded history</label>
    <button class="btn primary" id="d-new">${icon('scan')} New inspection</button></div></div>
  <div id="d-body"></div>`;
  el.querySelectorAll('#d-range button').forEach(b => b.addEventListener('click', () => {
    el.querySelectorAll('#d-range button').forEach(x => x.classList.toggle('active', x === b));
    opts.days = +b.dataset.d; load(el, openInspection);
  }));
  el.querySelector('#d-seed').addEventListener('change', e => { opts.seed = e.target.checked; load(el, openInspection); });
  el.querySelector('#d-new').addEventListener('click', () => go('inspect'));
  await load(el, openInspection);
}

let LABELS = null;  // product code -> readable name ("visa_macaroni1" -> "Macaroni (4, plain background)")
const label = c => LABELS?.[c] || pretty(c);

export async function load(el, openInspection) {
  const body = el.querySelector('#d-body');
  const [s, cats] = await Promise.all([api(`/api/stats?days=${opts.days}&include_seed=${opts.seed}`), LABELS ? null : api('/api/categories').catch(() => [])]);
  if (cats) LABELS = Object.fromEntries(cats.map(c => [c.name, c.label]));
  // value: a number (counted up on load, with an optional unit) or text
  const tile = (ic, label, value, sub, color, unit = '') => `<div class="card stat"><div class="label"><span class="stat-icon" style="color:${color}">${icon(ic)}</span>${label}</div>
    <div class="value num">${typeof value === 'number' ? `<span data-count="${value}">${value.toLocaleString()}</span>${unit}` : value}</div><div class="sub">${sub}</div></div>`;
  body.innerHTML = `<div class="grid fade-in">
    ${lineFeedHTML(s.recent)}
    <div class="grid g-4">
      ${tile('activity', 'Inspections', s.total, `last ${s.window_days} days · ${s.all_time_total.toLocaleString()} all time`, 'var(--series-1)')}
      ${tile('alert', 'Defects found', s.defects, `${pct(s.defect_rate, 1)} defect rate`, 'var(--critical)')}
      ${tile('percent', 'Critical + high', s.critical, 'need immediate action', 'var(--serious)')}
      ${tile('clock', 'Avg. analysis time', s.avg_processing_ms ? Math.round(s.avg_processing_ms) : '-', 'all six agents, per image', 'var(--series-3)', s.avg_processing_ms ? '<small style="font-size:16px;color:var(--text-secondary)"> ms</small>' : '')}
    </div>
    <div class="grid dash-main">
      <div class="card"><h3>Inspections per day</h3><div class="chart" id="c-trend"></div></div>
      <div class="card"><h3>Defect severity</h3><div id="c-sev"></div><h3 style="margin-top:22px">Problem machines</h3><div id="c-mach"></div></div>
    </div>
    <div class="grid g-3">
      <div class="card"><h3>Defects by product</h3><div class="legend"><span><i style="background:var(--series-2)"></i>Defective</span><span><i style="background:var(--series-1)"></i>Pass</span></div><div id="c-cat"></div></div>
      <div class="card"><h3>Defect families</h3><div id="c-fam"></div></div>
      <div class="card"><h3>Top root causes</h3><div id="c-rc"></div></div>
    </div>
    <div class="card"><h3>Recent inspections <button class="btn ghost" id="d-all" style="text-transform:none;letter-spacing:0">View all →</button></h3>
      <div class="table-wrap"><table class="tbl click"><thead><tr><th></th><th>#</th><th>When</th><th>Product</th><th>Result</th><th>Defect</th><th>Severity</th><th>Root cause</th><th>Machine</th></tr></thead>
      <tbody>${s.recent.map(r => `<tr data-id="${r.id}"><td><img class="thumb" src="${r.overlay_url}" loading="lazy" alt=""></td><td class="num muted">${r.id}</td><td class="small">${fmtDate(r.created_at)}</td><td>${esc(label(r.category))}</td>
        <td>${statusChip(r.is_anomalous)}</td><td>${esc(pretty(r.defect_type))}</td><td>${sevChip(r.severity)}</td><td class="small">${esc(r.root_cause || '-')}</td><td class="small muted">${esc(r.machine_id || '-')}</td></tr>`).join('') || `<tr><td colspan="9" class="muted">No inspections yet.</td></tr>`}</tbody></table></div></div>
  </div>`;
  stackedBars(body.querySelector('#c-trend'), s.timeline.map(d => ({ ...d, normal: d.inspections - d.defects })),
    [{ key: 'normal', label: 'Pass', color: 'var(--series-1)' }, { key: 'defects', label: 'Defective', color: 'var(--series-2)' }]);
  hbars(body.querySelector('#c-sev'), s.severity.map(x => ({ label: pretty(x.severity), value: x.count, color: SEV_COLOR[x.severity] })));
  hbars(body.querySelector('#c-mach'), s.machines.map(x => ({ label: x.machine_id, value: x.count })), { empty: 'Add a machine ID when inspecting to track machines.' });
  hbars(body.querySelector('#c-cat'), s.by_category.map(x => ({
    label: label(x.category), value: x.inspections,
    parts: [{ value: x.defects, color: 'var(--series-2)' }, { value: x.inspections - x.defects, color: 'var(--series-1)' }],
    tip: `<div class="tt-title">${esc(label(x.category))}</div><div class="tt-row"><span>Defective</span><b>${x.defects}</b></div><div class="tt-row"><span>Pass</span><b>${x.inspections - x.defects}</b></div><div class="tt-row"><span>Defect rate</span><b>${pct(x.defects / x.inspections)}</b></div>`,
  })));
  hbars(body.querySelector('#c-fam'), s.families.map(x => ({ label: x.family, value: x.count })), { color: 'var(--series-2)' });
  hbars(body.querySelector('#c-rc'), s.root_causes.map(x => ({ label: x.root_cause, value: x.count })), { color: 'var(--series-3)' });
  body.querySelectorAll('tbody tr[data-id], .lf-item[data-id]').forEach(tr => tr.addEventListener('click', () => openInspection(+tr.dataset.id)));
  body.querySelectorAll('[data-count]').forEach(n => countUp(n, +n.dataset.count));
  body.querySelector('#d-all').addEventListener('click', () => document.querySelector('[data-page=history]').click());
}
