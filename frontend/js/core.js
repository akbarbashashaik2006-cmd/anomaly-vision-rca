// Shared helpers: API calls, icons, formatting, tooltip, toast, drawer.

export async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = j.detail || msg; } catch { /* not json */ }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return res.json();
}

const P = {
  dashboard: '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
  scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3.5"/>',
  history: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/>',
  cube: '<path d="M21 16V8l-9-5-9 5v8l9 5 9-5z"/><path d="M3.3 7.5 12 12l8.7-4.5M12 22V12"/>',
  branch: '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="12" r="2"/><path d="M6 7v10M8 5h3a5 5 0 0 1 5 5v0M8 19h3a5 5 0 0 0 5-5"/>',
  tag: '<path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/><circle cx="7.5" cy="7.5" r="1.5"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  wrench: '<path d="M14.7 6.3a4 4 0 0 0 5 5L22 14l-8 8-2.3-2.3a4 4 0 0 0-5-5L2 10l8-8z" transform="scale(.9) translate(1 1)"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h5"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  alert: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
  activity: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
  percent: '<path d="M19 5 5 19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>',
  external: '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6M15 3h6v6M10 14 21 3"/>',
  skip: '<path d="M5 4l10 8-10 8z"/><path d="M19 5v14"/>',
  play: '<path d="M6 4l14 8-14 8z"/>',
  layers: '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
  db: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/>',
  home: '<path d="m3 11 9-8 9 8"/><path d="M5 10v10h14V10"/>',
  camera: '<path d="M4 7h3l2-3h6l2 3h3a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="4"/>',
  expand: '<path d="M8 3H3v5M16 3h5v5M21 16v5h-5M3 16v5h5"/>',
  sparkle: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 17l.7 1.8 1.8.7-1.8.7L19 22l-.7-1.8-1.8-.7 1.8-.7z"/>',
};
export function icon(name, cls = '') {
  return `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${P[name] || ''}</svg>`;
}
export function hydrateIcons(root = document) {
  root.querySelectorAll('[data-icon]').forEach(el => { el.outerHTML = icon(el.dataset.icon); });
}

// Image files the server can read. Windows often gives .heic/.avif files no MIME type, so check the name too.
export const IMAGE_EXT = '.png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.gif,.avif,.heic,.heif';
export const isImageFile = f => f.type.startsWith('image/') || /\.(png|jpe?g|bmp|tiff?|webp|gif|avif|hei[cf])$/i.test(f.name);

export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const pct = (v, d = 0) => v == null ? '-' : `${(v * 100).toFixed(d)}%`;
export const pretty = s => s ? String(s).replace(/_/g, ' ').replace(/^\w/, c => c.toUpperCase()) : '-';
export const fmtDate = iso => iso ? new Date(iso).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '-';
export const fmtNum = n => n == null ? '-' : Number(n).toLocaleString();

const SEV_ICON = { critical: 'alert', high: 'alert', medium: 'alert', low: 'activity', none: 'check' };
export function sevChip(sev) {
  if (!sev || sev === 'none') return `<span class="chip good">${icon('check')}Normal</span>`;
  return `<span class="chip ${sev}">${icon(SEV_ICON[sev])}${pretty(sev)}</span>`;
}
export function statusChip(anom) {
  return anom ? `<span class="chip critical">${icon('x')}Defective</span>` : `<span class="chip good">${icon('check')}Pass</span>`;
}

// tooltip
const tt = () => document.getElementById('tooltip');
export function showTip(e, html) {
  const t = tt(); t.innerHTML = html; t.classList.add('show');
  const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + w > innerWidth - 8) x = e.clientX - w - pad;
  if (y + h > innerHeight - 8) y = e.clientY - h - pad;
  t.style.left = `${x}px`; t.style.top = `${y}px`;
}
export function hideTip() { tt().classList.remove('show'); }
export function bindTips(root) {
  root.querySelectorAll('[data-tip]').forEach(el => {
    el.addEventListener('mousemove', e => showTip(e, el.dataset.tip));
    el.addEventListener('mouseleave', hideTip);
  });
}

let toastTimer;
export function toast(msg, ok = false) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.classList.toggle('ok', ok); t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), 4500);
}

export function openDrawer(title, html) {
  document.getElementById('drawer-title').textContent = title;
  const body = document.getElementById('drawer-body');
  body.innerHTML = html;
  const d = document.getElementById('drawer');
  if (!d.classList.contains('open')) lastFocus = document.activeElement;
  d.classList.add('open'); d.setAttribute('aria-hidden', 'false');
  document.getElementById('drawer-bg').classList.add('open');
  d.scrollTop = 0;
  document.getElementById('drawer-close').focus({ preventScroll: true });
  return body;
}
let lastFocus = null;
export function closeDrawer() {
  const d = document.getElementById('drawer');
  if (!d.classList.contains('open')) return;
  d.classList.remove('open'); d.setAttribute('aria-hidden', 'true');
  document.getElementById('drawer-bg').classList.remove('open');
  if (d.contains(document.activeElement)) document.activeElement.blur();  // never leave focus inside a closed panel
  if (lastFocus && lastFocus !== document.body && document.contains(lastFocus)) lastFocus.focus({ preventScroll: true });  // back to the row that opened it
}

export const prefersReducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

// Count a number up from 0 (KPI tiles). Respects reduced motion.
export function countUp(el, to, { ms = 900, fmt = v => Math.round(v).toLocaleString() } = {}) {
  if (prefersReducedMotion() || !Number.isFinite(to)) { el.textContent = fmt(to); return; }
  const t0 = performance.now();
  const step = t => { const k = Math.min(1, (t - t0) / ms), e = 1 - (1 - k) ** 3; el.textContent = fmt(to * e); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

export const AGENTS = [
  { key: 'detection', name: 'Anomaly Detection', icon: 'scan', desc: 'PatchCore on Wide-ResNet50 features finds abnormal regions and builds the heatmap.' },
  { key: 'classification', name: 'Defect Classification', icon: 'tag', desc: 'Classifier on anomaly-weighted CNN features names the defect type.' },
  { key: 'retrieval', name: 'Similarity & Retrieval', icon: 'search', desc: 'FAISS vector search finds the most similar historical defects.' },
  { key: 'root_cause', name: 'Root Cause Analysis', icon: 'branch', desc: 'Ranks probable causes from defect patterns, metadata and history.' },
  { key: 'recommendation', name: 'Recommendation', icon: 'wrench', desc: 'Disposition, corrective actions and preventive maintenance.' },
  { key: 'report', name: 'Report Generation', icon: 'file', desc: 'Detailed report with confidence scores, downloadable.' },
];
