// UI around the 3D viewer: the "3D inspection" section of a result, and the live hero preview.
import { api, esc, icon, pretty, toast } from './core.js';
import { Inspection3D, webglAvailable } from './viewer3d.js';

const refCache = {};
const reference = cat => (refCache[cat] ??= api(`/api/reference/${cat}`).catch(e => { delete refCache[cat]; throw e; }));

export function section3DHTML() {
  return `<section class="card v3d-card" data-role="v3d">
    <div class="section-head">
      <div><div class="eyebrow">${icon('cube')} 3D inspection</div>
        <h2>Inspected part vs. good reference</h2>
        <p class="muted small">Surface relief from the photo, defects pressed in as craters by the anomaly map. Drag to orbit, scroll to zoom, right-drag to pan, click a marker to fly to it.</p></div>
      <div class="seg v3d-mode" data-role="mode"><button data-m="damaged" class="active">Inspected</button><button data-m="good">Good reference</button><button data-m="both">Side by side</button></div>
    </div>
    <div class="v3d-stage" data-role="stage">
      <div class="v3d-loading" data-role="loading"><span class="spinner"></span> Building 3D surface…</div>
      <div class="v3d-float">
        <button class="icon-btn" data-act="rotate" title="Auto-rotate">${icon('refresh')}</button>
        <button class="icon-btn" data-act="reset" title="Reset view">${icon('home')}</button>
        <button class="icon-btn" data-act="shot" title="Save PNG">${icon('camera')}</button>
        <button class="icon-btn" data-act="full" title="Fullscreen">${icon('expand')}</button>
      </div>
      <div class="v3d-legend"><span>Normal</span><div class="ramp"></div><span>Anomalous</span></div>
    </div>
    <div class="v3d-controls">
      <div class="ctl"><span>Colour layer</span><div class="seg" data-role="color"><button data-c="0">Photo</button><button data-c="1" class="active">Heat blend</button><button data-c="2">Heatmap</button></div></div>
      <label class="ctl"><span>Depth <b data-out="depth">1.0×</b></span><input type="range" min="0" max="3" step="0.05" value="1" data-role="depth"></label>
      <label class="ctl"><span>Heat opacity <b data-out="heat">85%</b></span><input type="range" min="0" max="1" step="0.01" value="0.85" data-role="heat"></label>
      <label class="ctl"><span>Light angle <b data-out="light">35°</b></span><input type="range" min="0" max="360" step="1" value="35" data-role="light"></label>
      <div class="ctl toggles"><label class="check"><input type="checkbox" data-role="markers" checked> Markers</label><label class="check"><input type="checkbox" data-role="wire"> Wireframe</label></div>
    </div>
  </section>`;
}

/** Wire the 3D section for one inspection result (`ins` as returned by /api/analyze or /api/inspections/{id}). */
export function mount3D(root, ins) {
  const card = root.querySelector('[data-role=v3d]');
  if (!card) return;
  const stage = card.querySelector('[data-role=stage]'), loading = card.querySelector('[data-role=loading]');
  if (!webglAvailable()) {
    loading.innerHTML = `${icon('alert')} 3D needs WebGL2, which this browser or graphics driver does not provide. The 2D images above show the same result.`;
    return;
  }
  const det = ins.result.detection, cls = ins.result.classification;
  let v;
  try { v = new Inspection3D(stage); } catch (e) { loading.textContent = `3D view unavailable: ${e.message}`; return; }
  const regions = (det.regions || []).map((r, i) => ({ bbox: r.bbox, label: `${i === 0 && cls ? esc(cls.defect_label) : 'Region'} · ${r.peak.toFixed(2)}` }));
  const anom = det.is_anomalous;
  v.setPart(0, {
    imageUrl: det.visuals.image_url, heatUrl: det.visuals.heat_rgba_url, size: det.image_size, regions,
    tone: anom ? 'bad' : 'good',
    title: `${anom ? icon('alert') : icon('check')} Inspected · ${anom ? esc(cls?.defect_label || 'Defective') : 'Pass'} <span>${det.anomaly_score.toFixed(2)}</span>`,
  }).then(() => { loading.remove(); v.setMode('damaged', false); }).catch(e => { loading.textContent = e.message; });
  if (det.category === 'zero_shot') {  // untrained product: there is no known-good reference to show
    card.querySelectorAll('[data-role=mode] button').forEach(b => {
      if (b.dataset.m !== 'damaged') { b.disabled = true; b.title = 'No good reference for an untrained product - add it on the Add product page'; }
    });
  }
  let refReady = null;
  const loadRef = () => (refReady ??= reference(det.category).then(ref => v.setPart(1, {
    imageUrl: ref.visuals.image_url, heatUrl: ref.visuals.heat_rgba_url, size: ref.image_size, regions: [],
    tone: 'good', title: `${icon('check')} Good reference · ${esc(ref.product?.label || pretty(det.category))} <span>${ref.anomaly_score.toFixed(2)}</span>`,
  })));
  if (det.category !== 'zero_shot') setTimeout(() => loadRef().catch(() => {}), 600);   // warm up in the background

  card.querySelectorAll('[data-role=mode] button').forEach(b => b.addEventListener('click', async () => {
    card.querySelectorAll('[data-role=mode] button').forEach(x => x.classList.toggle('active', x === b));
    if (b.dataset.m !== 'damaged') {
      try { await loadRef(); } catch (e) { toast(`Good reference unavailable: ${e.message}`); return; }
    }
    v.setMode(b.dataset.m);
  }));
  card.querySelectorAll('[data-role=color] button').forEach(b => b.addEventListener('click', () => {
    card.querySelectorAll('[data-role=color] button').forEach(x => x.classList.toggle('active', x === b));
    v.params.mode = +b.dataset.c;
  }));
  const out = (k, s) => { card.querySelector(`[data-out=${k}]`).textContent = s; };
  card.querySelector('[data-role=depth]').addEventListener('input', e => { v.params.depth = +e.target.value; out('depth', `${(+e.target.value).toFixed(1)}×`); });
  card.querySelector('[data-role=heat]').addEventListener('input', e => { v.params.heatOpacity = +e.target.value; out('heat', `${Math.round(e.target.value * 100)}%`); });
  card.querySelector('[data-role=light]').addEventListener('input', e => { v.params.light = +e.target.value; out('light', `${e.target.value}°`); });
  card.querySelector('[data-role=markers]').addEventListener('change', e => { v.params.markers = e.target.checked; stage.classList.toggle('no-markers', !e.target.checked); });
  card.querySelector('[data-role=wire]').addEventListener('change', e => { v.params.wire = e.target.checked; });
  const rot = card.querySelector('[data-act=rotate]');
  v.onAutoRotateChange = on => rot.classList.toggle('on', on);
  rot.addEventListener('click', () => { v.params.autoRotate = !v.params.autoRotate; v.onAutoRotateChange(v.params.autoRotate); });
  card.querySelector('[data-act=reset]').addEventListener('click', () => v.resetView());
  card.querySelector('[data-act=shot]').addEventListener('click', () => v.screenshot(`inspection_${ins.id || 'result'}_3d.png`));
  card.querySelector('[data-act=full]').addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen(); else card.requestFullscreen?.().catch(() => toast('Fullscreen not allowed here.'));
  });
}

/** Small auto-rotating 3D preview of the most recent defect, for the Inspect page hero. */
export async function mountHero(stage) {
  if (!webglAvailable()) { stage.classList.add('no-3d'); return; }
  try {
    const list = await api('/api/inspections?status=defective&limit=1');
    if (!list.items.length) return;
    const ins = await api(`/api/inspections/${list.items[0].id}`);
    const det = ins.result.detection, cls = ins.result.classification;
    const v = new Inspection3D(stage, { mini: true });
    v.params.markers = true;
    v.cam.pitch = 0.7;
    await v.setPart(0, {
      imageUrl: det.visuals.image_url, heatUrl: det.visuals.heat_rgba_url, size: det.image_size,
      regions: (det.regions || []).slice(0, 1).map(r => ({ bbox: r.bbox, label: esc(cls?.defect_label || 'Defect') })),
      tone: 'bad', title: `${esc(det.product.label)} · latest defect`,
    });
    v.setMode('damaged', false);
    stage.classList.add('ready');
  } catch { stage.classList.add('no-3d'); }
}
