// App shell: navigation, system status, inspection drawer.
import { api, closeDrawer, esc, hydrateIcons, openDrawer, pretty, toast } from './core.js';
import { initDashboard, load as reloadDashboard } from './dashboard.js';
import { initHistory, load as reloadHistory } from './history.js';
import { initInspect } from './inspect.js';
import { initArchitecture } from './models.js';
import { initData } from './data.js';
import { initAdd } from './addproduct.js';
import { renderResult } from './results.js';

const pages = ['dashboard', 'inspect', 'add', 'data', 'history', 'architecture'];
const inited = {};

async function openInspection(id) {
  const body = openDrawer(`Inspection #${id}`, '<div class="skeleton" style="height:420px"></div>');
  try {
    const ins = await api(`/api/inspections/${id}`);
    document.getElementById('drawer-title').textContent = `Inspection #${id} · ${ins.result?.detection?.product?.label || pretty(ins.category)} · ${ins.filename}`;
    renderResult(body, ins, { onOpenCase: openInspection });
  } catch (e) { body.innerHTML = `<div class="empty"><h2>Could not load</h2><p>${esc(e.message)}</p></div>`; }
}

const ctx = { openInspection, go };

async function go(page) {
  if (page === 'models') page = 'data';
  if (!pages.includes(page)) page = 'dashboard';
  closeDrawer();  // an open inspection used to stay over the next page
  document.querySelectorAll('#nav button').forEach(b => {
    b.classList.toggle('active', b.dataset.page === page);
    if (b.dataset.page === page) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
  });
  pages.forEach(p => document.getElementById(`page-${p}`).classList.toggle('hidden', p !== page));
  if (location.hash !== `#${page}`) history.replaceState(null, '', `#${page}`);
  const el = document.getElementById(`page-${page}`);
  try {
    if (!inited[page]) {
      inited[page] = true;
      const init = { dashboard: initDashboard, inspect: initInspect, history: initHistory, add: initAdd, data: initData, architecture: initArchitecture }[page];
      await init(el, ctx);
    } else if (page === 'dashboard') await reloadDashboard(el, openInspection);
    else if (page === 'history') await reloadHistory(el, openInspection);
    else if (page === 'data') await initData(el);
  } catch (e) { inited[page] = false; toast(`Could not load ${page}: ${e.message}`); }
}

async function pollHealth() {
  try {
    const h = await api('/api/health');
    const st = document.getElementById('sys-status');
    st.innerHTML = h.ready ? '<i class="dot ok"></i>Ready' : h.warmup_error ? '<i class="dot err"></i>Error' : '<i class="dot"></i>Loading models…';
    if (h.warmup_error) st.title = h.warmup_error;
    document.getElementById('sys-device').textContent = h.device ? (h.device.startsWith('cuda') ? 'GPU (CUDA)' : 'CPU') : '-';
    document.getElementById('sys-models').textContent = `${h.categories} products`;
    document.getElementById('sys-workflow').textContent = h.workflow.replace(' StateGraph', '');
    document.getElementById('sys-db').textContent = h.database.startsWith('postgres') ? 'PostgreSQL' : 'SQLite';
    if (!h.ready && !h.warmup_error) setTimeout(pollHealth, 1500);
  } catch {
    document.getElementById('sys-status').innerHTML = '<i class="dot err"></i>Offline';
    setTimeout(pollHealth, 3000);
  }
}

hydrateIcons();
document.querySelectorAll('#nav button').forEach(b => b.addEventListener('click', () => go(b.dataset.page)));
document.getElementById('drawer-close').addEventListener('click', closeDrawer);
document.getElementById('drawer-bg').addEventListener('click', closeDrawer);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
window.addEventListener('hashchange', () => go(location.hash.slice(1)));
// A product was added or deleted: the Inspect and History pages build their product lists once, so rebuild them on next visit.
window.addEventListener('products-changed', () => { inited.inspect = false; inited.history = false; });
pollHealth();
go(location.hash.slice(1) || 'dashboard');
