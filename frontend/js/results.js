// Renders one inspection (all six agents' outputs). Used by Inspect and History.
import { AGENTS, api, bindTips, esc, icon, pct, pretty, sevChip, toast } from './core.js';
import { mount3D, section3DHTML } from './inspect3d.js';

export function pipelineHTML(trace = null, running = -1) {
  const byKey = Object.fromEntries((trace || []).map(t => [t.agent, t]));
  return `<div class="pipeline">${AGENTS.map((a, i) => {
    const t = byKey[a.key];
    let cls = '', state = 'Waiting';
    if (t) { cls = t.status; state = t.status === 'skipped' ? 'Skipped' : t.status === 'failed' ? 'Failed' : 'Done'; }
    else if (i === running) { cls = 'running'; state = 'Running…'; }
    else if (running >= 0 && i < running) { cls = 'completed'; state = 'Done'; }
    const ms = t && t.status === 'completed' ? `${t.duration_ms < 1 ? '<1' : Math.round(t.duration_ms)} ms` : '';
    return `<div class="step ${cls}" ${t ? `data-tip="${esc(`<div class='tt-title'>${a.name} Agent</div>${esc(t.summary)}`)}"` : ''}>
      <div class="s-top"><div class="s-ico">${icon(t?.status === 'completed' ? 'check' : t?.status === 'skipped' ? 'skip' : a.icon)}</div><div class="s-name">${a.name}</div></div>
      <div class="s-state"><span>${state}</span><span class="num">${ms}</span></div></div>`;
  }).join('')}</div>`;
}

function regionBoxes(det) {
  const [w, h] = det.image_size;
  return `<svg class="boxes" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${(det.regions || []).map((r, i) => {
    const [x, y, bw, bh] = r.bbox, sw = Math.max(2, w / 250);
    return `<rect x="${x}" y="${y}" width="${bw}" height="${bh}" fill="none" stroke="#fff" stroke-width="${sw}" stroke-dasharray="${sw * 3} ${sw * 2}" rx="${sw}"/>
      <rect x="${x}" y="${Math.max(0, y - w / 22)}" width="${w / 22}" height="${w / 22}" fill="#fff" rx="${sw}"/>
      <text x="${x + w / 44}" y="${Math.max(0, y - w / 22) + w / 30}" font-size="${w / 30}" font-weight="700" text-anchor="middle" fill="#000">${i + 1}</text>`;
  }).join('')}</svg>`;
}

function viewerHTML(det) {
  const v = det.visuals;
  return `<div class="card">
    <div class="eyebrow" style="margin-bottom:10px">${icon('image')} Images (2D)</div>
    <div class="viewer-bar">
      <div class="seg" data-role="vmode"><button data-m="overlay" class="active">Heat overlay</button><button data-m="wipe">Before / after</button><button data-m="original">Original</button><button data-m="heatmap">Heatmap</button><button data-m="compare">Side by side</button></div>
      <div class="toolbar"><label class="slider">Heat opacity <input type="range" min="0" max="100" value="80" data-role="opacity"></label>
      <label class="check"><input type="checkbox" checked data-role="boxes"> Regions</label></div>
    </div>
    <div class="viewer">
      <div class="stack revealing" data-role="stack"><img src="${v.image_url}" alt="Inspected image" data-role="base"><img class="heat reveal" src="${v.heat_rgba_url}" alt="" data-role="heat" style="opacity:.8">${regionBoxes(det)}
        <span class="wipe-tag l hidden" data-role="wipe">Photo</span><span class="wipe-tag r hidden" data-role="wipe">Heat map</span>
        <input type="range" class="wipe-range hidden" data-role="wipe" min="0" max="100" value="50" aria-label="Compare the photo and the heat map: move left or right">
        <div class="wipe-line hidden" data-role="wipe" style="left:50%"></div></div>
      <div class="compare hidden" data-role="compare">
        <figure><img src="${v.image_url}"><figcaption>Original</figcaption></figure>
        <figure><img src="${v.heatmap_url}"><figcaption>Anomaly heatmap</figcaption></figure>
        <figure><img src="${v.overlay_url}"><figcaption>Overlay + regions</figcaption></figure></div>
    </div>
    <div class="legend-ramp"><span>Normal</span><div class="ramp"></div><span>Highly anomalous</span><span style="margin-left:auto">Calibrated: 0.5 on the map = decision threshold</span></div>
  </div>`;
}

function bindViewer(root, det) {
  const v = det.visuals;
  const base = root.querySelector('[data-role=base]'), heat = root.querySelector('[data-role=heat]');
  const stack = root.querySelector('[data-role=stack]'), cmp = root.querySelector('[data-role=compare]');
  const boxes = root.querySelector('svg.boxes'), op = root.querySelector('[data-role=opacity]');
  const wipeEls = root.querySelectorAll('[data-role=wipe]'), range = root.querySelector('.wipe-range'), line = root.querySelector('.wipe-line');
  setTimeout(() => stack.classList.remove('revealing'), 1500);  // the one-off "heat develops" sweep
  const setWipe = on => {
    const clip = on ? `inset(0 0 0 ${range.value}%)` : '';
    heat.style.clipPath = clip; if (boxes) boxes.style.clipPath = clip;
    line.style.left = `${range.value}%`;
  };
  range.addEventListener('input', () => setWipe(true));
  root.querySelectorAll('[data-role=vmode] button').forEach(b => b.addEventListener('click', () => {
    root.querySelectorAll('[data-role=vmode] button').forEach(x => x.classList.toggle('active', x === b));
    const m = b.dataset.m;
    stack.classList.toggle('hidden', m === 'compare'); cmp.classList.toggle('hidden', m !== 'compare');
    base.src = m === 'heatmap' ? v.heatmap_url : v.image_url;
    heat.style.display = m === 'overlay' || m === 'wipe' ? '' : 'none';
    wipeEls.forEach(x => x.classList.toggle('hidden', m !== 'wipe'));
    setWipe(m === 'wipe');
    if (m === 'wipe') range.focus({ preventScroll: true });
  }));
  op.addEventListener('input', () => { heat.style.opacity = op.value / 100; });
  root.querySelector('[data-role=boxes]').addEventListener('change', e => { if (boxes) boxes.style.display = e.target.checked ? '' : 'none'; });
}

function verdictHTML(ins) {
  const r = ins.result, det = r.detection, cls = r.classification, rep = r.report;
  const anom = det.is_anomalous;
  const title = anom ? `${cls ? cls.defect_label : 'Defect'} detected` : 'No defect - part passes';
  const zs = det.zero_shot;
  const sub = anom ? `${det.product.label} · ${det.regions.length} region(s) · ${det.defect_area_pct.toFixed(2)}% of surface affected`
                   : zs ? `${det.product.label} · no clear damage found` : `${det.product.label} matches the learned normal appearance`;
  const banner = zs ? `<div class="zs-banner fade-in">${icon('alert')}<div><b>Zero-shot (any-part) mode - lower accuracy.</b>
      This product is ${esc(zs.reason)}. CLIP compared the photo with text descriptions of good and damaged parts
      (looks like: <b>${esc(zs.object_guess)}</b>, ${pct(zs.object_confidence)}). Treat the result as a screening hint -
      <a href="#add">add this product</a> with 10+ photos of good parts for reliable results.</div></div>` : '';
  return `${banner}<div class="verdict ${anom ? 'defect' : 'pass'} fade-in">
    <div class="v-badge">${icon(anom ? 'alert' : 'check')}</div>
    <div><div class="v-title">${esc(title)}</div><div class="v-sub">${esc(sub)}</div>
      <div class="v-meta">${sevChip(det.severity)}<span class="chip outline">${esc(det.category_mode)}: ${esc(det.product.label)} (${pct(det.category_confidence)})</span>
      <span class="chip outline">${esc(r.recommendation?.disposition || '')}</span>${ins.id ? `<span class="chip outline">#${ins.id}</span>` : ''}</div></div>
    <div class="v-kpis"><div class="v-kpi"><span>Anomaly score</span><b class="num">${det.anomaly_score.toFixed(2)}</b></div>
      <div class="v-kpi"><span>Confidence</span><b class="num">${pct(rep?.overall_confidence)}</b></div>
      <div class="v-kpi"><span>Time</span><b class="num">${Math.round(ins.processing_ms || 0)}<small style="font-size:13px"> ms</small></b></div></div>
  </div>`;
}

function detectionCard(det) {
  const s = Math.min(det.anomaly_score, 1);
  const col = det.is_anomalous ? 'var(--critical)' : 'var(--good)';
  return `<div class="card"><h3>${icon('scan')} Anomaly detection <span class="tag chip outline">${pct(det.confidence)} sure</span></h3>
    <div class="score-track"><div class="score-fill" style="width:${s * 100}%;background:${col}"></div><div class="score-thr" style="left:50%"></div></div>
    <dl class="kv"><dt>Calibrated score</dt><dd>${det.anomaly_score.toFixed(3)}</dd><dt>${det.zero_shot ? 'Raw CLIP damage share' : 'Raw PatchCore distance'}</dt><dd>${det.raw_score.toFixed(2)} (thr ${det.raw_threshold.toFixed(2)})</dd>
    <dt>Defect regions</dt><dd>${det.regions.length}</dd><dt>Affected area</dt><dd>${det.defect_area_pct.toFixed(2)}%</dd><dt>Inference</dt><dd>${det.inference_ms} ms</dd></dl>
    ${det.regions.length ? `<table class="tbl" style="margin-top:14px"><thead><tr><th>#</th><th>Location</th><th>Area</th><th>Peak</th><th>Shape</th></tr></thead><tbody>
      ${det.regions.map((r, i) => `<tr><td>${i + 1}</td><td>${esc(r.location)}</td><td class="num">${r.area_pct.toFixed(2)}%</td><td class="num">${r.peak.toFixed(2)}</td><td>${r.elongation >= 3 ? 'elongated' : 'compact'} (${r.elongation})</td></tr>`).join('')}
    </tbody></table>` : ''}
    <p class="muted small" style="margin:12px 0 0">${esc(det.method)}</p></div>`;
}

function classificationCard(cls) {
  if (!cls) return '';
  return `<div class="card"><h3>${icon('tag')} Defect classification <span class="tag chip ${cls.uncertain ? 'warning' : 'info'}">${pct(cls.confidence)} ${cls.uncertain ? 'uncertain' : 'confident'}</span></h3>
    <div style="display:flex;align-items:baseline;gap:10px;margin-bottom:14px"><span style="font-size:22px;font-weight:700">${esc(cls.defect_label)}</span><span class="muted">${esc(cls.family_label)}</span></div>
    <div class="bars">${cls.probabilities.slice(0, 6).map((p, i) => `<div class="bar-row ${i === 0 ? 'top' : ''}"><span class="bl" title="${esc(p.pretty)}">${esc(p.pretty)}</span><div class="bar-track"><div class="bar-fill" style="width:${p.p * 100}%;${i ? 'background:var(--surface-3);filter:brightness(1.8)' : ''}"></div></div><span class="bv">${pct(p.p)}</span></div>`).join('')}</div>
    ${cls.known_label ? `<p class="small muted" style="margin:12px 0 0">Ground-truth label: <b>${esc(pretty(cls.known_label))}</b></p>` : ''}
    <p class="muted small" style="margin:12px 0 0">${esc(cls.method)}</p></div>`;
}

function retrievalCard(ret) {
  if (!ret) return '';
  const cases = ret.similar_cases || [];
  return `<div class="card"><h3>${icon('search')} Similar historical defects <span class="tag muted small">${ret.index_size} vectors indexed</span></h3>
    ${cases.length ? `<div class="similar">${cases.map(c => `<div class="sim" data-open="${c.id}" data-tip="${esc(`<div class='tt-title'>Case #${c.id}</div><div class='tt-row'><span>Similarity</span><b>${pct(c.similarity)}</b></div><div class='tt-row'><span>Defect</span><b>${esc(c.defect_label)}</b></div><div class='tt-row'><span>Root cause</span><b>${esc(c.root_cause || '-')}</b></div><div class='tt-row'><span>Machine</span><b>${esc(c.machine_id || '-')}</b></div>`)}">
        <img src="${c.overlay_url}" alt="" loading="lazy"><div class="sim-b"><span class="sim-s">${pct(c.similarity)} similar</span><span>${esc(c.defect_label)}</span><span class="muted">${c.machine_id ? esc(c.machine_id) + ' · ' : ''}#${c.id}</span></div></div>`).join('')}</div>`
      : `<div class="muted">No similar past defects for this product yet - this case is now stored for future matching.</div>`}
    ${ret.recurrence ? `<p class="small" style="margin:14px 0 0">${icon('history', '').replace('<svg', '<svg style="width:14px;height:14px;vertical-align:-2px"')} Machine <b>${esc(ret.recurrence.machine_id)}</b>: ${ret.recurrence.anomalies} anomalies on this product in the last ${ret.recurrence.window_days} days.</p>` : ''}
    <p class="muted small" style="margin:12px 0 0">${esc(ret.summary)}</p></div>`;
}

function rootCauseCard(rc, insId, confirmed) {
  if (!rc) return '';
  return `<div class="card"><h3>${icon('branch')} Root cause analysis <span class="tag chip info">${pct(rc.confidence)} confidence</span></h3>
    <div class="explain">${esc(rc.explanation)}</div>
    <div class="causes">${rc.causes.map((c, i) => `<div class="cause ${i === 0 ? 'top' : ''}">
      <div class="cause-head"><div><div class="cause-name">${i + 1}. ${esc(c.name)}</div><div class="small muted">${esc(c.stage)} stage</div></div><div class="cause-p">${pct(c.probability)}</div></div>
      <div class="bar-track"><div class="bar-fill" style="width:${c.probability * 100}%;${i ? 'opacity:.55' : ''}"></div></div>
      <div class="cause-why">${esc(c.why)}</div>
      ${c.evidence.length ? `<div class="ev">${c.evidence.map(e => `<span class="chip ${e.kind === 'history' ? 'info' : 'outline'}">${esc(e.text)} <b>${esc(e.effect)}</b></span>`).join('')}</div>` : ''}
      ${insId ? `<div><button class="btn ghost" style="padding:4px 8px;font-size:12px" data-confirm="${c.id}">${icon('check')} ${confirmed && rc.top_id === c.id ? 'Confirmed' : 'Confirm as actual cause'}</button></div>` : ''}
    </div>`).join('')}</div>
    ${rc.evidence.length ? '' : `<p class="small muted" style="margin:12px 0 0">Tip: add process context (humidity, temperature, maintenance hours, machine) for a sharper diagnosis.</p>`}
  </div>`;
}

function recommendationCard(rec) {
  if (!rec) return '';
  const pc = { P1: 'critical', P2: 'warning', P3: 'info', info: 'good', routine: 'good' };
  return `<div class="card"><h3>${icon('wrench')} Recommended actions</h3>
    <div class="disp">${icon('layers').replace('<svg', '<svg style="width:20px;height:20px;color:var(--accent)"')}<div><b>${esc(rec.disposition)}</b><div class="small muted">${esc(rec.disposition_note)}</div></div></div>
    <div class="table-wrap"><table class="tbl"><thead><tr><th>Type</th><th>Action</th><th>Priority</th><th>Owner</th><th>Due</th></tr></thead><tbody>
    ${rec.actions.map(a => `<tr><td><span class="chip outline">${esc(pretty(a.type))}</span></td><td>${esc(a.action)}</td><td><span class="chip ${pc[a.priority] || 'outline'}">${esc(a.priority)}</span></td><td class="small">${esc(a.owner)}</td><td class="small muted">${esc(a.due)}</td></tr>`).join('')}
    </tbody></table></div></div>`;
}

function reportCard(ins) {
  const r = ins.result, rep = r.report, cb = rep.confidence_breakdown || {};
  return `<div class="card"><h3>${icon('file')} Inspection report</h3>
    <p style="margin:0 0 14px">${esc(rep.headline)}</p>
    <div class="bars" style="margin-bottom:16px">${Object.entries(cb).map(([k, v]) => `<div class="bar-row"><span class="bl">${esc(pretty(k))}</span><div class="bar-track"><div class="bar-fill" style="width:${(v || 0) * 100}%;background:var(--series-3)"></div></div><span class="bv">${v == null ? '-' : pct(v)}</span></div>`).join('')}</div>
    <div class="toolbar">${ins.report_url ? `<a class="btn primary" href="${ins.report_url}" target="_blank">${icon('external')} Open full report</a>
      <a class="btn" href="${ins.report_url}" download="inspection_${ins.id}.html">${icon('download')} Download HTML</a>` : ''}
      <button class="btn" data-role="json">${icon('download')} Export JSON</button></div>
    <p class="small muted" style="margin:10px 0 0">Open the report and use your browser's Print → Save as PDF for a PDF copy.</p></div>`;
}

function traceCard(trace) {
  const ic = { completed: ['check', 'var(--good)'], skipped: ['skip', 'var(--text-muted)'], failed: ['x', 'var(--critical)'] };
  return `<div class="card"><h3>${icon('activity')} Agent execution trace <span class="tag muted small">LangGraph</span></h3><div class="trace">
    ${trace.map(t => `<div class="trace-row"><span style="color:${ic[t.status]?.[1]}">${icon(ic[t.status]?.[0] || 'activity')}</span><b>${esc(t.name)}</b><span class="muted num">${t.status === 'completed' ? Math.round(t.duration_ms) + ' ms' : t.status}</span><span class="muted">${esc(t.summary)}</span></div>`).join('')}
  </div></div>`;
}

// An agent that failed stores {error: "..."} instead of its output (the workflow keeps going):
// show that as a short notice instead of letting the card read missing fields and break the whole page.
const failed = x => x && typeof x === 'object' && 'error' in x;
const AGENT_TITLE = Object.fromEntries(AGENTS.map(a => [a.key, a.name]));
function failedCard(key, x) {
  return `<div class="card"><h3>${icon('alert')} ${esc(AGENT_TITLE[key] || key)}</h3><p class="muted small" style="margin:0">This agent failed: ${esc(x.error)}</p></div>`;
}
const card = (key, x, render) => (failed(x) ? failedCard(key, x) : x ? render(x) : '');

export function renderResult(el, ins, { onOpenCase } = {}) {
  const src = ins.result, det = src.detection;
  // the verdict, report and 3D view read these too: hand them only real agent output
  const r = { ...src };
  for (const k of ['classification', 'retrieval', 'root_cause', 'recommendation', 'report']) if (failed(r[k])) r[k] = null;
  const view = { ...ins, result: { ...r, report: r.report || {} } };
  el.innerHTML = `<div class="grid fade-in">
    ${verdictHTML(view)}
    ${pipelineHTML(r.trace)}
    <div class="grid result-main">${viewerHTML(det)}<div class="grid" style="align-content:start">${detectionCard(det)}${card('classification', src.classification, classificationCard)}</div></div>
    ${section3DHTML()}
    ${card('retrieval', src.retrieval, retrievalCard)}
    ${card('root_cause', src.root_cause, rc => rootCauseCard(rc, ins.id, ins.confirmed))}
    ${card('recommendation', src.recommendation, recommendationCard)}
    <div class="grid g-2">${reportCard(view)}${traceCard(r.trace || [])}</div>
  </div>`;
  bindViewer(el, det);
  mount3D(el, view);
  bindTips(el);
  el.querySelector('[data-role=json]')?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(ins, null, 2)], { type: 'application/json' });
    const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `inspection_${ins.id || 'result'}.json` });
    a.click(); URL.revokeObjectURL(a.href);
  });
  el.querySelectorAll('[data-open]').forEach(c => c.addEventListener('click', () => onOpenCase && onOpenCase(+c.dataset.open)));
  el.querySelectorAll('[data-confirm]').forEach(b => b.addEventListener('click', async () => {
    try {
      await api(`/api/inspections/${ins.id}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ root_cause_id: b.dataset.confirm, confirmed: true }) });
      el.querySelectorAll('[data-confirm]').forEach(x => { x.innerHTML = `${icon('check')} Confirm as actual cause`; });
      b.innerHTML = `${icon('check')} Confirmed`;
      toast('Root cause confirmed - future similar cases will weight it higher.', true);
    } catch (e) { toast(e.message); }
  }));
}
