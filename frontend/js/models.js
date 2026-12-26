// Models page (per-product accuracy) and the "How it works" page.
import { AGENTS, api, esc, icon, pct } from './core.js';

export async function initModels(el) {
  const cats = await api('/api/categories');
  const rows = cats.filter(c => c.metrics && c.metrics.image_auroc != null);
  const mean = k => rows.reduce((s, c) => s + (c.metrics[k] || 0), 0) / Math.max(1, rows.filter(c => c.metrics[k] != null).length);
  const tile = (label, v, sub) => `<div class="card stat"><div class="label">${label}</div><div class="value num">${v}</div><div class="sub">${sub}</div></div>`;
  const cell = v => v == null ? '<td class="muted">-</td>' : `<td class="num"><div style="display:flex;align-items:center;gap:8px"><div class="bar-track" style="width:60px"><div class="bar-fill" style="width:${v * 100}%;background:${v >= .95 ? 'var(--good)' : v >= .85 ? 'var(--series-1)' : 'var(--warning)'}"></div></div>${pct(v, 1)}</div></td>`;
  el.innerHTML = `
  <div class="page-head"><div><h1>Models</h1><p>One PatchCore anomaly model + defect classifier per product, trained on MVTec AD. Scores below are on held-out test images.</p></div></div>
  <div class="grid fade-in">
    <div class="grid g-4">
      ${tile('Products covered', cats.length, 'MVTec AD categories')}
      ${tile('Mean image AUROC', pct(mean('image_auroc'), 1), 'defect vs. normal ranking')}
      ${tile('Mean pixel AUROC', pct(mean('pixel_auroc'), 1), 'defect localisation')}
      ${tile('Mean defect-type accuracy', pct(mean('defect_type_accuracy'), 1), 'held-out labelled defects')}
    </div>
    <div class="card"><div class="table-wrap"><table class="tbl"><thead><tr><th>Product</th><th>Process</th><th>Image AUROC</th><th>Pixel AUROC</th><th>Accuracy @ threshold</th><th>Recall</th><th>False alarms</th><th>Defect-type acc.</th><th>Defect types</th></tr></thead><tbody>
      ${cats.map(c => { const m = c.metrics || {}; return `<tr><td style="min-width:130px"><b>${esc(c.label)}</b><div class="small muted">${esc(c.name)}</div></td><td class="small muted" style="min-width:170px;max-width:240px">${esc(c.process || '')}</td>
        ${cell(m.image_auroc)}${cell(m.pixel_auroc)}${cell(m.threshold_accuracy)}${cell(m.threshold_recall)}<td class="num">${m.threshold_false_positive_rate == null ? '-' : pct(m.threshold_false_positive_rate, 1)}</td>${cell(m.defect_type_accuracy)}
        <td><div class="ev">${c.defect_types.map(d => `<span class="chip outline" title="${esc(d.family)}">${esc(d.pretty)}</span>`).join('') || '<span class="muted small">generic</span>'}</div></td></tr>`; }).join('')}
    </tbody></table></div></div>
  </div>`;
}

export function initArchitecture(el) {
  const tech = [
    ['PyTorch + timm', 'Wide-ResNet50-2 backbone (ImageNet), layers 2+3 patch features'],
    ['PatchCore', 'Coreset memory bank of normal patches; kNN distance = anomaly'],
    ['FAISS', 'Exact kNN for anomaly scoring + cosine search over defect history'],
    ['OpenCV', 'Heatmaps, region extraction, shape and colour descriptors'],
    ['scikit-learn', 'Defect-type classifier and 64-d PCA retrieval embeddings'],
    ['LangGraph', 'StateGraph orchestrating the six agents with conditional routing'],
    ['FastAPI', 'REST API, static dashboard, report serving'],
    ['SQLAlchemy', 'SQLite by default; PostgreSQL via DATABASE_URL'],
  ];
  el.innerHTML = `
  <div class="page-head"><div><h1>How it works</h1><p>Six specialised agents share one state and hand over their findings in a LangGraph workflow.</p></div></div>
  <div class="grid fade-in">
    <div class="card"><h3>Agent workflow</h3><div class="flow">${AGENTS.map((a, i) => `<div class="flow-node"><div class="n">AGENT ${i + 1}</div><h4>${a.name}</h4><p>${a.desc}</p></div>`).join('')}</div>
      <p class="muted small" style="margin:16px 0 0">If the Detection agent finds the part normal, LangGraph routes straight to Recommendation and Report, skipping classification, retrieval and root-cause analysis.</p></div>
    <div class="grid g-2">
      <div class="card"><h3>Explainability</h3><ul style="margin:0;padding-left:18px;display:grid;gap:8px;color:var(--text-secondary)">
        <li><b style="color:var(--text-primary)">Where:</b> a calibrated heatmap and numbered region boxes show exactly which pixels look abnormal.</li>
        <li><b style="color:var(--text-primary)">How sure:</b> every agent reports a confidence; the report combines them into an overall score.</li>
        <li><b style="color:var(--text-primary)">Why:</b> each root cause lists the evidence that raised it - process conditions, defect geometry and matching past cases.</li>
        <li><b style="color:var(--text-primary)">Learns:</b> engineers confirm the actual cause; confirmed cases weigh double in future retrieval.</li></ul></div>
      <div class="card"><h3>Technology</h3><div class="stack-list">${tech.map(([b, s]) => `<div class="stack-item"><b>${b}</b><span>${s}</span></div>`).join('')}</div></div>
    </div>
    <div class="card"><h3>API</h3><p class="muted" style="margin:0 0 10px">Interactive API documentation is available at <a href="/docs" target="_blank">/docs ${icon('external').replace('<svg', '<svg style="width:12px;height:12px"')}</a>.</p>
      <pre class="mono small" style="margin:0;background:var(--surface-0);padding:14px;border-radius:8px;overflow:auto;color:var(--text-secondary)">POST /api/analyze              multipart: file | sample, category, machine_id, shift, temperature_c, humidity_pct, ...
GET  /api/inspections          ?category=&status=defective&q=
GET  /api/inspections/{id}     full agent output
POST /api/inspections/{id}/feedback   {"root_cause_id": "...", "confirmed": true}
GET  /api/stats?days=30        dashboard aggregates
GET  /api/categories           products, defect types, model metrics</pre></div>
  </div>`;
}
