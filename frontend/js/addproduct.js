// "Add a product" page: upload photos of good parts (and optionally defective ones), train in the background.
import { api, esc, icon, IMAGE_EXT, isImageFile, pct, toast } from './core.js';

const MIN_GOOD = 10;

export async function initAdd(el) {
  const files = { good: [], bad: [] };
  el.innerHTML = `
  <div class="page-head"><div><h1>Add a product</h1>
    <p>Teach the system a new part - for example your own bolts. It learns what a <b>good</b> part looks like from your photos, so it can then spot anything that differs: cracks, rust, breaks, dents, missing pieces.</p></div></div>
  <div class="add-grid fade-in">
    <div class="grid">
      <div class="card"><h3>1 · Product</h3>
        <div class="form-grid">
          <label class="field" style="grid-column:span 2">Product name<input type="text" id="a-name" maxlength="40" placeholder="e.g. M12 hex bolt"></label>
          <label class="field">Material<input type="text" id="a-mat" placeholder="e.g. galvanised steel"></label>
          <label class="field">Process<input type="text" id="a-proc" placeholder="e.g. cold forging, thread rolling"></label>
        </div></div>
      <div class="card"><h3>2 · Photos of GOOD parts <span class="tag chip outline" id="a-gc">0</span></h3>
        <div class="dropzone small-dz" id="a-dz-good" tabindex="0" role="button"><input type="file" accept="image/*,${IMAGE_EXT}" multiple hidden>
          <div>${icon('upload')}<div class="dz-title">Drop ${MIN_GOOD}+ photos of good parts</div><div class="small muted">20-50 is better. Same framing for all: same distance, background and lighting.</div></div></div>
        <div class="thumbs" id="a-good"></div></div>
      <div class="card"><h3>3 · Photos of DEFECTIVE parts <span class="small muted" style="font-weight:400">(optional)</span> <span class="tag chip outline" id="a-bc">0</span></h3>
        <div class="dropzone small-dz" id="a-dz-bad" tabindex="0" role="button"><input type="file" accept="image/*,${IMAGE_EXT}" multiple hidden>
          <div>${icon('upload')}<div class="dz-title">Drop photos of damaged parts</div><div class="small muted">Used to tune the threshold; with 6 or more, half are kept aside to measure accuracy.</div></div></div>
        <label class="field" style="margin-top:10px">Defect type of these photos<input type="text" id="a-type" placeholder="e.g. rust, crack, broken (default: defective)"></label>
        <div class="thumbs" id="a-bad"></div></div>
      <button class="btn primary lg block" id="a-run" disabled>${icon('play')} Train model</button>
    </div>
    <div class="grid">
      <div class="card" id="a-status"><h3>${icon('activity')} Training</h3>
        <div class="empty" style="padding:20px 0">${icon('cube')}<h2>Nothing training yet</h2><p>Name the product, add at least ${MIN_GOOD} photos of good parts and press <b>Train model</b>. Training takes about 10-60 seconds on the GPU.</p></div></div>
      <div class="card"><h3>${icon('alert')} Tips for good results</h3><ul class="tips">
        <li>Photograph the parts <b>the same way every time</b> - the model compares new photos with these.</li>
        <li>Plain, constant background; even lighting; part centred and filling most of the frame.</li>
        <li>Only <b>good</b> parts in step 2. One damaged part there teaches the model that damage is normal.</li>
        <li>Inspect new parts with the same set-up - the product is added to <b>Auto-detect</b> on the Inspect page.</li>
        <li>No photos yet? Use the <b>zero-shot</b> mode on the Inspect page - it works on any part, with lower accuracy.</li></ul></div>
      <div class="card"><h3>${icon('layers')} Your products</h3><div id="a-mine" class="small muted">Loading…</div></div>
    </div>
  </div>`;

  const upd = () => {
    el.querySelector('#a-gc').textContent = files.good.length;
    el.querySelector('#a-bc').textContent = files.bad.length;
    for (const k of ['good', 'bad']) {
      el.querySelector(`#a-${k}`).innerHTML = files[k].slice(0, 40).map((f, i) => `<div class="thumb-x"><img src="${f.url}" alt=""><button data-k="${k}" data-i="${i}" title="Remove">${icon('x')}</button></div>`).join('')
        + (files[k].length > 40 ? `<div class="more">+${files[k].length - 40}</div>` : '');
    }
    el.querySelectorAll('.thumb-x button').forEach(b => b.addEventListener('click', () => { files[b.dataset.k].splice(+b.dataset.i, 1); upd(); }));
    el.querySelector('#a-run').disabled = !(el.querySelector('#a-name').value.trim() && files.good.length >= MIN_GOOD);
  };
  const bindDz = (id, key) => {
    const dz = el.querySelector(id), fi = dz.querySelector('input');
    const add = list => { files[key].push(...[...list].filter(isImageFile).map(f => ({ file: f, url: URL.createObjectURL(f) }))); upd(); };
    dz.addEventListener('click', () => fi.click());
    dz.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') fi.click(); });
    fi.addEventListener('change', () => { add(fi.files); fi.value = ''; });
    ['dragenter', 'dragover'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.add('drag'); }));
    ['dragleave', 'drop'].forEach(t => dz.addEventListener(t, e => { e.preventDefault(); dz.classList.remove('drag'); }));
    dz.addEventListener('drop', e => add(e.dataTransfer.files));
  };
  bindDz('#a-dz-good', 'good'); bindDz('#a-dz-bad', 'bad');
  el.querySelector('#a-name').addEventListener('input', upd);

  el.querySelector('#a-run').addEventListener('click', async () => {
    const fd = new FormData();
    fd.append('name', el.querySelector('#a-name').value.trim());
    fd.append('material', el.querySelector('#a-mat').value.trim());
    fd.append('process', el.querySelector('#a-proc').value.trim());
    fd.append('defect_type', el.querySelector('#a-type').value.trim() || 'defective');
    files.good.forEach(f => fd.append('good', f.file));
    files.bad.forEach(f => fd.append('defective', f.file));
    const btn = el.querySelector('#a-run');
    btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Uploading…';
    try {
      const job = await api('/api/products', { method: 'POST', body: fd });
      poll(el, job.id);
    } catch (e) { toast(e.message); }
    finally { btn.innerHTML = `${icon('play')} Train model`; upd(); }
  });
  loadMine(el);
}

async function poll(el, id) {
  const box = el.querySelector('#a-status');
  let job;
  try { job = await api(`/api/products/jobs/${id}`); } catch (e) { box.innerHTML = `<h3>Training</h3><p class="muted">${esc(e.message)}</p>`; return; }
  const head = `<h3>${icon('activity')} Training · ${esc(job.name)}</h3>`;
  if (job.status === 'running') {
    box.innerHTML = `${head}<div class="b-progress" style="margin:6px 0 10px"><div class="b-fill" style="width:${job.progress * 100}%"></div></div>
      <div class="small"><span class="spinner sm"></span> ${esc(job.step)} <span class="muted">· ${job.elapsed_s}s · ${job.n_good} good + ${job.n_defective} defective photos</span></div>`;
    setTimeout(() => poll(el, id), 800);
    return;
  }
  if (job.status === 'failed') {
    box.innerHTML = `${head}<div class="zs-banner">${icon('alert')}<div><b>Training failed.</b> ${esc(job.error)}</div></div>`;
    return;
  }
  const r = job.result, ev = r.eval || {};
  const row = (k, v) => `<dt>${k}</dt><dd>${v}</dd>`;
  box.innerHTML = `${head}<div class="verdict pass" style="margin-bottom:12px"><div class="v-badge">${icon('check')}</div><div><div class="v-title">Ready - added to auto-detect</div>
      <div class="v-sub">Trained in ${job.elapsed_s}s. Open <a href="#inspect">Inspect image</a> and upload a photo of this product.</div></div></div>
    <dl class="kv">${row('Photos learned from', r.n_fit)}${row('Calibration photos', r.n_calibration)}${row('Memory bank', `${r.memory_bank} patches`)}
      ${row('Threshold', r.threshold_mode === 'normal_only' ? 'set from good photos only' : 'tuned with your defective photos')}
      ${ev.image_auroc != null ? row('Image AUROC', pct(ev.image_auroc, 1)) : ''}${ev.threshold_accuracy != null ? row('Accuracy', pct(ev.threshold_accuracy, 1)) : ''}
      ${ev.threshold_recall != null ? row('Defects caught', pct(ev.threshold_recall, 1)) : ''}${ev.threshold_false_positive_rate != null ? row('False alarms', pct(ev.threshold_false_positive_rate, 1)) : ''}
      ${r.classes ? row('Defect types', r.classes.join(', ')) : ''}</dl>
    <p class="small muted" style="margin:8px 0 0">${esc(ev.note || '')}</p>`;
  window.dispatchEvent(new Event('products-changed'));
  loadMine(el);
}

async function loadMine(el) {
  const box = el.querySelector('#a-mine');
  try {
    const inv = await api('/api/products/inventory');
    const mine = inv.products.filter(p => p.user_added);
    box.innerHTML = mine.length ? mine.map(p => `<div class="mine-row"><div><b>${esc(p.label)}</b><div class="small muted">${p.train_normal} good · ${p.test_defective} defective photos${p.trained_at ? ` · ${esc(p.trained_at)}` : ''}</div></div>
      <button class="btn ghost xs" data-del="${esc(p.name)}" title="Delete this product">${icon('trash')}</button></div>`).join('')
      : 'None yet - products you add appear here.';
    box.querySelectorAll('[data-del]').forEach(b => b.addEventListener('click', async () => {
      if (!confirm(`Delete the product "${b.dataset.del}" and its model? This cannot be undone.`)) return;
      try { await api(`/api/products/${b.dataset.del}`, { method: 'DELETE' }); toast('Product deleted', true); window.dispatchEvent(new Event('products-changed')); loadMine(el); } catch (e) { toast(e.message); }
    }));
  } catch (e) { box.textContent = e.message; }
}
