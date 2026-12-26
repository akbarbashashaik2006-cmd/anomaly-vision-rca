// Inspect page: upload one or many images (or pick samples), add process context, run the agents.
import { AGENTS, api, esc, icon, IMAGE_EXT, isImageFile, pct, prefersReducedMotion, pretty, sevChip, toast } from './core.js';
import { pipelineHTML, renderResult } from './results.js';
import { mountHero } from './inspect3d.js';

// queue: [{ kind: 'file'|'sample', file?, sample?, name, url }]
let state = { queue: [], categories: [], samples: [], filter: 'all', running: false };

export async function initInspect(el, { openInspection }) {
  el.innerHTML = `
  <div class="hero">
    <div class="hero-copy">
      <div class="eyebrow">${icon('sparkle')} AI visual inspection</div>
      <h1>Inspect images</h1>
      <p>Upload one image or a whole batch. Six AI agents find the defect, show it in 2D and 3D, name it, match it to past cases, explain the root cause and recommend the fix.</p>
      <div class="hero-stats">
        <div><b id="hero-n">-</b><span>products</span></div><div><b>6</b><span>AI agents</span></div>
        <div><b>94%</b><span>defects caught</span></div><div><b>~0.35 s</b><span>per image</span></div>
      </div>
    </div>
    <div class="hero-3d" id="hero-3d"><div class="hero-3d-cap">Live 3D · latest defect · drag to rotate</div></div>
  </div>
  <div class="inspect">
    <div class="side-stack">
      <div class="card">
        <h3>1 · Images</h3>
        <div class="dropzone" id="dz" tabindex="0" role="button" aria-label="Upload images">
          <input type="file" id="file" accept="image/*,${IMAGE_EXT}" multiple hidden>
          <div id="dz-empty">${icon('upload')}<div class="dz-title">Drop images or click to browse</div><div class="small muted">One image, or select many for a batch · PNG, JPG, HEIC, AVIF, WEBP, TIFF, BMP, GIF · up to 15 MB each</div></div>
          <div id="dz-prev" class="hidden"><img id="dz-img" alt="preview"><div class="small muted" id="dz-name" style="margin-top:8px"></div></div>
          <div id="dz-multi" class="hidden"><div class="multi-grid" id="dz-grid"></div><div class="small muted" id="dz-count" style="margin-top:8px"></div></div>
          <button class="btn ghost dz-clear hidden" id="dz-clear" title="Clear">${icon('x')}</button>
        </div>
        <div class="samples-head">
          <span class="small muted" style="font-weight:600">Or try held-out test images</span>
          <div class="toolbar" style="gap:6px">
            <select id="sample-filter" style="width:auto;padding:4px 8px;font-size:12px"><option value="all">All products</option></select>
            <button class="btn ghost xs" id="sample-all" title="Queue every sample shown as one batch">Select all</button>
          </div></div>
        <div class="samples" id="samples"></div>
        <p class="small muted" style="margin:8px 0 0">Tip: Ctrl/Shift-click samples to build a batch.</p>
      </div>
      <div class="card">
        <h3>2 · Product & context</h3>
        <label class="field">Product category<select id="category"><option value="auto">Auto-detect product</option></select></label>
        <details class="ctx" style="margin-top:12px"><summary>Process context (optional, improves root cause)</summary>
          <div class="form-grid" style="margin-top:10px">
            <label class="field">Machine ID<input type="text" id="m_machine" placeholder="e.g. BOT-01"></label>
            <label class="field">Production line<input type="text" id="m_line" placeholder="Line 1"></label>
            <label class="field">Shift<select id="m_shift"><option value="">-</option><option>morning</option><option>afternoon</option><option>night</option></select></label>
            <label class="field">Operator<input type="text" id="m_operator" placeholder="OP-101"></label>
            <label class="field">Temperature °C<input type="number" id="m_temp" step="0.1" placeholder="24"></label>
            <label class="field">Humidity %RH<input type="number" id="m_hum" step="0.1" placeholder="50"></label>
            <label class="field" style="grid-column:span 2">Hours since last maintenance<input type="number" id="m_hours" placeholder="120"></label>
            <label class="field" style="grid-column:span 2">Notes<textarea id="m_notes" placeholder="Anything unusual on the line?"></textarea></label>
          </div>
        </details>
      </div>
      <button class="btn primary lg block" id="run" disabled>${icon('play')} Run AI inspection</button>
    </div>
    <div id="result-area">
      <div class="card"><div class="empty">${icon('image')}<h2>Ready to inspect</h2><p>Pick a sample on the left or upload your own images, then press <b>Run AI inspection</b>.<br>Several images run as a batch with a live results table.</p></div>
      ${pipelineHTML()}</div>
    </div>
  </div>`;

  const [cats, samples] = await Promise.all([api('/api/categories'), api('/api/samples')]);
  state.categories = cats; state.samples = samples; state.queue = [];
  el.querySelector('#hero-n').textContent = cats.length;
  const groups = {};
  cats.forEach(c => (groups[c.dataset || 'MVTec AD'] ||= []).push(c));
  const rank = g => ['MVTec AD', 'VisA', 'MPDD', 'BTAD', 'User-added'].indexOf(g) >>> 0;
  const opts = Object.entries(groups).sort((a, b) => rank(a[0]) - rank(b[0])).map(([g, cs]) => `<optgroup label="${esc(g)} (${cs.length})">${cs.map(c => `<option value="${c.name}">${esc(c.label)}</option>`).join('')}</optgroup>`).join('');
  el.querySelector('#category').insertAdjacentHTML('beforeend', `<option value="zero_shot">Any other part - zero-shot (lower accuracy)</option>${opts}`);
  el.querySelector('#sample-filter').insertAdjacentHTML('beforeend', opts);
  state.labels = Object.fromEntries(cats.map(c => [c.name, c.label]));
  renderSamples(el);
  mountHero(el.querySelector('#hero-3d'));

  const dz = el.querySelector('#dz'), fi = el.querySelector('#file');
  dz.addEventListener('click', e => { if (!e.target.closest('#dz-clear')) fi.click(); });
  dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') fi.click(); });
  fi.addEventListener('change', () => fi.files.length && setFiles(el, [...fi.files]));
  ['dragenter', 'dragover'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.remove('drag'); }));
  dz.addEventListener('drop', e => { if (e.dataTransfer.files.length) setFiles(el, [...e.dataTransfer.files]); });
  el.querySelector('#dz-clear').addEventListener('click', e => { e.stopPropagation(); clearSel(el); });
  el.querySelector('#sample-filter').addEventListener('change', e => { state.filter = e.target.value; renderSamples(el); });
  el.querySelector('#sample-all').addEventListener('click', () => {
    const list = visibleSamples();
    state.queue = list.map(s => ({ kind: 'sample', sample: s.file, name: `${catLabel(s.category)} · ${s.pretty}`, url: s.url }));
    showQueue(el);
  });
  el.querySelector('#run').addEventListener('click', () => (state.queue.length > 1 ? runBatch : runOne)(el, openInspection));
}

const catLabel = c => state.labels?.[c] || pretty(c);
const visibleSamples = () => state.samples.filter(s => state.filter === 'all' || s.category === state.filter);

function renderSamples(el) {
  const queued = new Set(state.queue.filter(q => q.kind === 'sample').map(q => q.sample));
  el.querySelector('#samples').innerHTML = visibleSamples().map(s => `<div class="sample ${queued.has(s.file) ? 'sel' : ''}" data-f="${esc(s.file)}" title="${esc(catLabel(s.category))} · ${esc(s.pretty)}">
    <img src="${s.url}" loading="lazy" alt=""><span>${esc(catLabel(s.category))} · ${esc(s.pretty)}</span></div>`).join('');
  el.querySelectorAll('.sample').forEach(n => n.addEventListener('click', e => {
    const s = state.samples.find(x => x.file === n.dataset.f);
    const item = { kind: 'sample', sample: s.file, name: `${catLabel(s.category)} · ${s.pretty}`, url: s.url };
    if (e.ctrlKey || e.metaKey || e.shiftKey) {  // build a batch
      state.queue = state.queue.filter(q => q.kind === 'sample');
      const i = state.queue.findIndex(q => q.sample === s.file);
      if (i >= 0) state.queue.splice(i, 1); else state.queue.push(item);
    } else state.queue = [item];
    showQueue(el);
  }));
}

function setFiles(el, files) {
  const ok = files.filter(isImageFile);
  if (ok.length < files.length) toast(`${files.length - ok.length} file(s) skipped - not images.`);
  if (!ok.length) return;
  releaseFileUrls();
  state.queue = ok.map(f => ({ kind: 'file', file: f, name: f.name, url: URL.createObjectURL(f), size: f.size }));
  showQueue(el);
}

function showQueue(el) {
  const q = state.queue, one = q.length === 1;
  el.querySelector('#dz-empty').classList.toggle('hidden', q.length > 0);
  el.querySelector('#dz-prev').classList.toggle('hidden', !one);
  el.querySelector('#dz-multi').classList.toggle('hidden', q.length < 2);
  el.querySelector('#dz-clear').classList.toggle('hidden', !q.length);
  if (one) {
    el.querySelector('#dz-img').src = q[0].url;
    el.querySelector('#dz-name').textContent = q[0].kind === 'file' ? `${q[0].name} · ${(q[0].size / 1024).toFixed(0)} KB` : `Sample: ${q[0].name}`;
  } else if (q.length) {
    el.querySelector('#dz-grid').innerHTML = q.slice(0, 15).map(x => `<img src="${x.url}" alt="" title="${esc(x.name)}">`).join('')
      + (q.length > 15 ? `<div class="more">+${q.length - 15}</div>` : '');
    el.querySelector('#dz-count').textContent = `${q.length} images queued as a batch`;
  }
  const btn = el.querySelector('#run');
  btn.disabled = !q.length || state.running;
  btn.innerHTML = `${icon('play')} ${q.length > 1 ? `Run AI inspection on ${q.length} images` : 'Run AI inspection'}`;
  const queued = new Set(q.filter(x => x.kind === 'sample').map(x => x.sample));
  el.querySelectorAll('.sample').forEach(n => n.classList.toggle('sel', queued.has(n.dataset.f)));
}

// Each picked file gets a blob: preview URL that holds the whole file in memory until revoked.
// Drop the previous selection's URLs when it is replaced (a running batch keeps its own copy of the list).
function releaseFileUrls() {
  if (state.running) return;
  state.queue.forEach(q => { if (q.kind === 'file') URL.revokeObjectURL(q.url); });
}

function clearSel(el) {
  releaseFileUrls();
  state.queue = [];
  el.querySelector('#file').value = '';
  showQueue(el);
}

function formData(el, item, category) {
  const fd = new FormData();
  if (item.kind === 'file') fd.append('file', item.file); else fd.append('sample', item.sample);
  fd.append('category', category ?? el.querySelector('#category').value);
  const m = { machine_id: '#m_machine', production_line: '#m_line', shift: '#m_shift', operator: '#m_operator', temperature_c: '#m_temp', humidity_pct: '#m_hum', hours_since_maintenance: '#m_hours', notes: '#m_notes' };
  for (const [k, sel] of Object.entries(m)) { const v = el.querySelector(sel).value.trim(); if (v) fd.append(k, v); }
  return fd;
}

function setRunning(el, on, label) {
  state.running = on;
  const btn = el.querySelector('#run');
  btn.disabled = on || !state.queue.length;
  btn.innerHTML = on ? `<span class="spinner"></span> ${label}` : `${icon('play')} ${state.queue.length > 1 ? `Run AI inspection on ${state.queue.length} images` : 'Run AI inspection'}`;
}

const isUnknownProduct = msg => /unknown product/i.test(msg || '');

function errorCard(msg) {
  const unknown = isUnknownProduct(msg);
  return `<div class="card"><div class="empty">${icon('alert')}<h2>${unknown ? 'Product not recognised' : 'Inspection failed'}</h2><p>${esc(msg)}</p>
    ${unknown ? `<button class="btn primary" data-role="pick-cat">${icon('tag')} Choose the product manually</button>` : ''}</div></div>`;
}

async function runOne(el, openInspection) {
  const area = el.querySelector('#result-area'), item = state.queue[0];
  if (!item) return;
  setRunning(el, true, 'Agents working…');
  let step = 0;
  const t0 = performance.now();
  area.innerHTML = scannerHTML(item);
  area.querySelector('.scanner').setAttribute('aria-busy', 'true');
  const draw = () => {
    area.querySelector('[data-role=pipe]').innerHTML = pipelineHTML(null, step);
    area.querySelector('[data-role=desc]').textContent = AGENTS[step].desc;
    area.querySelector('[data-role=agent]').textContent = `${AGENTS[step].name.toUpperCase()} AGENT`;
  };
  draw();
  const clock = setInterval(() => { area.querySelector('[data-role=clock]').textContent = `${((performance.now() - t0) / 1000).toFixed(2)} s`; }, 50);
  const timer = setInterval(() => { if (step < AGENTS.length - 1) { step++; draw(); } }, 260);
  const stopTimers = () => { clearInterval(timer); clearInterval(clock); };
  try {
    // the GPU answers in ~0.3 s: keep the scan on screen for a second so it reads as a sweep, not a flicker
    const minShow = prefersReducedMotion() ? 0 : 1000;
    const [res] = await Promise.all([api('/api/analyze', { method: 'POST', body: formData(el, item) }), new Promise(r => setTimeout(r, minShow))]);
    stopTimers();
    renderResult(area, res, { onOpenCase: openInspection });
    area.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (e) {
    stopTimers();
    area.innerHTML = errorCard(e.message);
    area.querySelector('[data-role=pick-cat]')?.addEventListener('click', () => {
      const sel = el.querySelector('#category'); sel.focus(); sel.scrollIntoView({ behavior: 'smooth', block: 'center' });
      sel.classList.add('pulse'); setTimeout(() => sel.classList.remove('pulse'), 1600);
    });
    if (!isUnknownProduct(e.message)) toast(e.message);
  } finally { setRunning(el, false); }
}

// The photo under a live "scanner": sweeping beam, patch grid, flashing patches being compared with the memory bank.
function scannerHTML(item) {
  const patches = Array.from({ length: 18 }, () =>
    `<i class="patch" style="left:${(4 + Math.random() * 88).toFixed(1)}%;top:${(6 + Math.random() * 82).toFixed(1)}%;animation-delay:${(Math.random() * 2.4).toFixed(2)}s"></i>`).join('');
  return `<div class="card scan-card fade-in">
    <div class="scan-head"><div class="eyebrow">${icon('scan')} Inspecting · ${esc(item.name)}</div><span class="scan-clock" data-role="clock" aria-hidden="true">0.00 s</span></div>
    <div class="scanner" role="img" aria-label="Scanning the photo">
      <img src="${item.url}" alt="">
      <div class="scan-grid"></div>${patches}<div class="scan-beam"></div>
      <i class="corner tl"></i><i class="corner tr"></i><i class="corner bl"></i><i class="corner br"></i>
      <div class="scan-readout"><span data-role="agent"></span><span>WRN-50 PATCHES vs MEMORY BANK</span></div>
    </div>
    <div data-role="pipe"></div>
    <p class="muted small" style="margin:0" data-role="desc" aria-live="polite"></p>
  </div>`;
}

// ------------------------------------------------------------------ batch
async function runBatch(el, openInspection) {
  const area = el.querySelector('#result-area'), items = [...state.queue];
  const rows = items.map(() => ({ status: 'queued' }));
  const t0 = performance.now();
  let stop = false;
  area.innerHTML = `<div class="grid fade-in">
    <div class="card batch-head"><div><h3 style="margin:0 0 4px">Batch inspection</h3><div class="small muted" id="b-sub"></div></div>
      <div class="toolbar"><button class="btn" id="b-stop">${icon('x')} Stop</button><button class="btn" id="b-csv" disabled>${icon('download')} Export CSV</button></div>
      <div class="b-progress"><div class="b-fill" id="b-fill"></div></div>
      <div class="b-kpis" id="b-kpis"></div></div>
    <div class="card"><div class="table-wrap"><table class="tbl click batch-tbl"><thead><tr><th></th><th>Image</th><th>Result</th><th>Defect</th><th>Probable root cause</th><th>Conf.</th></tr></thead>
      <tbody id="b-rows"></tbody></table></div>
      <p class="small muted" style="margin:10px 0 0">Click a finished row for the full six-agent result: heatmap, similar cases, root cause and actions.</p></div></div>`;
  area.scrollIntoView({ behavior: 'smooth', block: 'start' });
  area.querySelector('#b-stop').addEventListener('click', () => { stop = true; });

  const draw = () => {
    const done = rows.filter(r => r.status !== 'queued' && r.status !== 'running');
    const ok = done.filter(r => r.status === 'done');
    const defects = ok.filter(r => r.res.is_anomalous).length;
    area.querySelector('#b-fill').style.width = `${(done.length / items.length) * 100}%`;
    area.querySelector('#b-sub').textContent = `${done.length} of ${items.length} done${stop && done.length < items.length ? ' · stopping…' : ''}`;
    const avg = ok.length ? ok.reduce((s, r) => s + (r.res.processing_ms || 0), 0) / ok.length : 0;
    const k = (label, v, cls = '') => `<div class="b-kpi ${cls}"><span>${label}</span><b class="num">${v}</b></div>`;
    area.querySelector('#b-kpis').innerHTML = k('Inspected', ok.length) + k('Defective', defects, defects ? 'bad' : '')
      + k('Pass', ok.length - defects, 'good') + k('Not analysed', done.length - ok.length, done.length - ok.length ? 'warn' : '')
      + k('Avg. time', ok.length ? `${Math.round(avg)} ms` : '-');
    area.querySelector('#b-rows').innerHTML = items.map((it, i) => {
      const r = rows[i];
      const name = `<div class="b-name" title="${esc(it.name)}">${esc(it.name)}</div>`;
      if (r.status === 'queued' || r.status === 'running') {
        return `<tr class="pending"><td><img class="thumb" src="${it.url}" alt=""></td><td class="small">${name}</td>
          <td colspan="4" class="muted small">${r.status === 'running' ? '<span class="spinner sm"></span> Agents working…' : 'Queued'}</td></tr>`;
      }
      if (r.status === 'error') {
        const unknown = isUnknownProduct(r.error);
        return `<tr class="err"><td><img class="thumb" src="${it.url}" alt=""></td><td class="small">${name}</td>
          <td><span class="chip warning">${icon('alert')}${unknown ? 'Unknown product' : 'Not analysed'}</span></td>
          <td colspan="3" class="small muted wrap">${esc(r.error.replace(/^Unknown product:\s*/i, ''))}</td></tr>`;
      }
      const x = r.res, det = x.result.detection, cls = x.result.classification || {}, rc = x.result.root_cause || {};
      return `<tr data-id="${x.id}"><td><img class="thumb" src="${x.overlay_url}" alt=""></td>
        <td class="small">${name}<div class="muted">${esc(det.product.label)}</div></td>
        <td>${x.is_anomalous ? `<span class="chip critical">${icon('x')}Defective</span>` : `<span class="chip good">${icon('check')}Pass</span>`}<div class="small muted num" style="margin-top:3px">score ${det.anomaly_score.toFixed(2)}</div></td>
        <td>${cls.defect_label ? `<div style="font-weight:600;margin-bottom:3px">${esc(cls.defect_label)}</div>` : ''}${sevChip(det.severity)}</td>
        <td class="small wrap">${esc(rc.top_cause || '-')}</td>
        <td class="small"><b class="num">${pct(x.result.report?.overall_confidence)}</b><div class="muted num">${Math.round(x.processing_ms)} ms</div></td></tr>`;
    }).join('');
    area.querySelectorAll('#b-rows tr[data-id]').forEach(tr => tr.addEventListener('click', () => openInspection(+tr.dataset.id)));
  };

  setRunning(el, true, `Inspecting 0 / ${items.length}…`);
  draw();
  const category = el.querySelector('#category').value;
  for (let i = 0; i < items.length && !stop; i++) {
    rows[i].status = 'running'; draw();
    try {
      rows[i] = { status: 'done', res: await api('/api/analyze', { method: 'POST', body: formData(el, items[i], category) }) };
    } catch (e) { rows[i] = { status: 'error', error: e.message }; }
    setRunning(el, true, `Inspecting ${i + 1} / ${items.length}…`);
    draw();
  }
  rows.forEach(r => { if (r.status === 'queued') { r.status = 'error'; r.error = 'Stopped before this image.'; } });
  draw();
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  area.querySelector('#b-sub').textContent = `${rows.filter(r => r.status === 'done').length} of ${items.length} inspected in ${secs} s${stop ? ' (stopped)' : ''}`;
  area.querySelector('#b-stop').disabled = true;
  const csvBtn = area.querySelector('#b-csv');
  csvBtn.disabled = false;
  csvBtn.addEventListener('click', () => exportCsv(items, rows));
  setRunning(el, false);
  toast(`Batch finished: ${rows.filter(r => r.status === 'done' && r.res.is_anomalous).length} defective of ${items.length}.`, true);
}

function exportCsv(items, rows) {
  const head = ['image', 'inspection_id', 'product', 'result', 'anomaly_score', 'defect_type', 'severity', 'root_cause', 'confidence', 'processing_ms', 'error'];
  const q = v => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const lines = items.map((it, i) => {
    const r = rows[i];
    if (r.status !== 'done') return [it.name, '', '', 'not analysed', '', '', '', '', '', '', r.error].map(q).join(',');
    const x = r.res, d = x.result.detection;
    return [it.name, x.id, d.product.label, x.is_anomalous ? 'defective' : 'pass', d.anomaly_score, x.result.classification?.defect_label,
      d.severity, x.result.root_cause?.top_cause, x.result.report?.overall_confidence, Math.round(x.processing_ms), ''].map(q).join(',');
  });
  const blob = new Blob([[head.join(','), ...lines].join('\n')], { type: 'text/csv' });
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `batch_inspection_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.csv` });
  a.click(); URL.revokeObjectURL(a.href);
}
