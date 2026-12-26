// "Trained products" data page: every model, what it was trained and tested on, and its held-out accuracy.
import { api, esc, fmtNum, icon, pct, pretty } from './core.js';

const BASELINE = { products: 15, train_normal: 3629, label: 'MVTec AD only (before)' };

export async function initData(el) {
  el.innerHTML = '<div class="skeleton" style="height:480px"></div>';
  const inv = await api('/api/products/inventory');
  const rows = inv.products, T = inv.totals;
  const ds = Object.keys(T.by_dataset);
  let filter = 'all', q = '';

  const tile = (label, v, sub) => `<div class="card stat"><div class="label">${label}</div><div class="value num">${v}</div><div class="sub">${sub}</div></div>`;
  const cell = v => v == null ? '<td class="muted">-</td>' : `<td class="num"><div class="mini-bar"><div class="bar-track"><div class="bar-fill" style="width:${v * 100}%;background:${v >= .95 ? 'var(--good)' : v >= .85 ? 'var(--series-1)' : 'var(--warning)'}"></div></div>${pct(v, 1)}</div></td>`;
  const zs = inv.zero_shot?.results;
  const mean = (list, k) => { const v = list.map(r => r[k]).filter(x => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };

  el.innerHTML = `
  <div class="page-head"><div><h1>Trained products</h1>
    <p>Every product the system can inspect, how many photos each model was trained and tested on, and its accuracy on held-out test photos it never saw in training.</p></div>
    <div class="toolbar"><a class="btn" href="/api/products/inventory" target="_blank">${icon('download')} JSON</a><button class="btn" id="d-csv">${icon('download')} CSV</button><a class="btn primary" href="#add">${icon('upload')} Add a product</a></div></div>
  <div class="grid fade-in">
    <div class="grid g-4">
      ${tile('Trained products', T.all.products, `was ${BASELINE.products} (MVTec AD only)`)}
      ${tile('Normal training photos', fmtNum(T.all.train_normal), 'good parts the models learned from')}
      ${tile('Test photos', fmtNum(T.all.test_normal + T.all.test_defective), `${fmtNum(T.all.test_defective)} defective · ${fmtNum(T.all.test_normal)} good`)}
      ${tile('Datasets', ds.length, ds.join(' · '))}
    </div>
    <div class="card"><h3>${icon('layers')} By dataset</h3><div class="table-wrap"><table class="tbl"><thead><tr><th>Dataset</th><th>Products</th><th>Normal training photos</th><th>Good test photos</th><th>Defective test photos</th><th>Mean image AUROC</th><th>Mean accuracy</th><th>Mean recall</th><th>Mean false alarms</th><th>Licence</th></tr></thead><tbody>
      ${ds.map(d => { const t = T.by_dataset[d], rs = rows.filter(r => r.dataset === d); return `<tr><td><b>${esc(d)}</b></td><td class="num">${t.products}</td><td class="num">${fmtNum(t.train_normal)}</td><td class="num">${fmtNum(t.test_normal)}</td><td class="num">${fmtNum(t.test_defective)}</td>
        ${cell(mean(rs, 'image_auroc'))}${cell(mean(rs, 'accuracy'))}${cell(mean(rs, 'recall'))}<td class="num">${pct(mean(rs, 'false_alarm_rate'), 1)}</td><td class="small muted">${esc(rs[0]?.license || '')}</td></tr>`; }).join('')}
      <tr class="total"><td><b>All</b></td><td class="num"><b>${T.all.products}</b></td><td class="num"><b>${fmtNum(T.all.train_normal)}</b></td><td class="num"><b>${fmtNum(T.all.test_normal)}</b></td><td class="num"><b>${fmtNum(T.all.test_defective)}</b></td>
        ${cell(mean(rows, 'image_auroc'))}${cell(mean(rows, 'accuracy'))}${cell(mean(rows, 'recall'))}<td class="num">${pct(mean(rows, 'false_alarm_rate'), 1)}</td><td></td></tr>
    </tbody></table></div></div>
    ${zs ? `<div class="card"><h3>${icon('sparkle')} Any other part: zero-shot mode <span class="tag chip warning">lower accuracy</span></h3>
      <p class="muted small" style="margin:0 0 10px">Products that are not trained are checked by CLIP against text descriptions of good and damaged parts. Measured on datasets it was not tuned on:</p>
      <div class="table-wrap"><table class="tbl"><thead><tr><th>Test set</th><th>Images</th><th>Image AUROC (one threshold for all)</th><th>Mean AUROC per product</th><th>Accuracy</th><th>Recall</th><th>False alarms</th></tr></thead><tbody>
      ${zs.sets.map(s => `<tr><td><b>${esc(s.name)}</b><div class="small muted">${esc(s.note || '')}</div></td><td class="num">${s.n}</td>${cell(s.auroc)}${cell(s.auroc_per_product)}${cell(s.accuracy)}${cell(s.recall)}<td class="num">${pct(s.false_alarm_rate, 1)}</td></tr>`).join('')}
      </tbody></table></div><p class="small muted" style="margin:10px 0 0">${esc(zs.summary || '')}</p></div>` : ''}
    <div class="card">
      <div class="toolbar" style="justify-content:space-between;margin-bottom:12px;flex-wrap:wrap">
        <div class="seg" id="d-ds"><button data-d="all" class="active">All (${rows.length})</button>${ds.map(d => `<button data-d="${esc(d)}">${esc(d)} (${T.by_dataset[d].products})</button>`).join('')}</div>
        <input type="search" id="d-q" placeholder="Search product or defect type" style="max-width:260px">
      </div>
      <div class="table-wrap"><table class="tbl data-tbl"><thead><tr><th>Product</th><th>Dataset</th><th>Train normal</th><th>Test good</th><th>Test defective</th><th>Defect types (test photos)</th><th>Image AUROC</th><th>Pixel AUROC</th><th>Accuracy</th><th>Recall</th><th>False alarms</th><th>Defect-type acc.</th></tr></thead>
      <tbody id="d-rows"></tbody></table></div>
      <p class="small muted" style="margin:10px 0 0">Accuracy, recall and false alarms are measured at the model's decision threshold on held-out photos (half the test set, never used for training or tuning). AUROCs use the full test set. Normal training photos include the ones used to calibrate the score.</p>
    </div>
  </div>`;

  const draw = () => {
    const list = rows.filter(r => (filter === 'all' || r.dataset === filter)
      && (!q || `${r.label} ${r.name} ${Object.keys(r.defect_types).join(' ')}`.toLowerCase().includes(q)));
    el.querySelector('#d-rows').innerHTML = list.map(r => `<tr>
      <td style="min-width:150px"><b>${esc(r.label)}</b>${r.user_added ? ' <span class="chip outline xs">yours</span>' : ''}<div class="small muted">${esc(r.name)}</div></td>
      <td class="small">${esc(r.dataset)}</td><td class="num">${fmtNum(r.train_normal)}${r.train_available && r.train_available > r.train_normal ? `<div class="small muted" title="photos available in the dataset; memory bank built from a sample">of ${fmtNum(r.train_available)}</div>` : ''}</td>
      <td class="num">${fmtNum(r.test_normal)}</td><td class="num">${fmtNum(r.test_defective)}</td>
      <td><div class="ev">${Object.entries(r.defect_types).map(([k, n]) => `<span class="chip outline">${esc(pretty(k))} <b class="num">${n}</b></span>`).join('') || '<span class="small muted">none given</span>'}</div></td>
      ${cell(r.image_auroc)}${cell(r.pixel_auroc)}${cell(r.accuracy)}${cell(r.recall)}<td class="num">${r.false_alarm_rate == null ? '-' : pct(r.false_alarm_rate, 1)}</td>${cell(r.defect_type_accuracy)}</tr>`).join('')
      || '<tr><td colspan="12" class="muted">No products match.</td></tr>';
  };
  draw();
  el.querySelectorAll('#d-ds button').forEach(b => b.addEventListener('click', () => {
    el.querySelectorAll('#d-ds button').forEach(x => x.classList.toggle('active', x === b));
    filter = b.dataset.d; draw();
  }));
  el.querySelector('#d-q').addEventListener('input', e => { q = e.target.value.trim().toLowerCase(); draw(); });
  el.querySelector('#d-csv').addEventListener('click', () => {
    const head = ['product', 'name', 'dataset', 'user_added', 'train_normal', 'test_normal', 'test_defective', 'defect_types', 'image_auroc', 'pixel_auroc', 'accuracy', 'recall', 'false_alarm_rate', 'defect_type_accuracy'];
    const lines = [head.join(',')].concat(rows.map(r => [r.label, r.name, r.dataset, r.user_added, r.train_normal, r.test_normal, r.test_defective,
      Object.entries(r.defect_types).map(([k, n]) => `${k}:${n}`).join(' '), r.image_auroc, r.pixel_auroc, r.accuracy, r.recall, r.false_alarm_rate, r.defect_type_accuracy]
      .map(v => `"${String(v ?? '').replace(/"/g, '""')}"`).join(',')));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
    a.download = 'trained_products.csv'; a.click();
  });
}
