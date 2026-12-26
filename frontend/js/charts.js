// Small dependency-free SVG charts with hover tooltips.
import { esc, showTip, hideTip } from './core.js';

const niceMax = v => {
  if (v <= 0) return 4;
  const p = 10 ** Math.floor(Math.log10(v)), n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
};

/** Stacked daily bars. series: [{key, label, color}], data: [{date, ...}] */
export function stackedBars(el, data, series, opts = {}) {
  // Redraw when the container width changes (window resize, sidebar collapse) so the chart always fills it.
  el._chartArgs = [data, series, opts];
  if (!el._ro && 'ResizeObserver' in window) {
    let lastW = el.clientWidth;
    el._ro = new ResizeObserver(() => {
      if (Math.abs(el.clientWidth - lastW) > 4 && el.isConnected) { lastW = el.clientWidth; drawStacked(el, ...el._chartArgs); }
    });
    el._ro.observe(el);
  }
  drawStacked(el, data, series, opts);
}

function drawStacked(el, data, series, { height = 230 } = {}) {
  const W = Math.max(el.clientWidth, 320), H = height, m = { l: 34, r: 6, t: 8, b: 24 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const totals = data.map(d => series.reduce((s, x) => s + (d[x.key] || 0), 0));
  const max = niceMax(Math.max(...totals, 1));
  const bw = iw / data.length, gap = Math.max(1, Math.min(4, bw * 0.25));
  const y = v => m.t + ih - (v / max) * ih;
  let g = '';
  const nt = max % 4 === 0 ? 4 : 5;
  for (let i = 0; i <= nt; i++) {
    const v = (max / nt) * i, yy = y(v);
    g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${yy}" y2="${yy}"/><text class="tick" x="${m.l - 6}" y="${yy + 4}" text-anchor="end">${Math.round(v)}</text>`;
  }
  let bars = '', hits = '';
  const every = Math.ceil(data.length / 8);
  data.forEach((d, i) => {
    const x = m.l + i * bw + gap / 2, w = Math.max(1, bw - gap);
    let acc = 0;
    series.forEach((s, si) => {
      const v = d[s.key] || 0;
      if (!v) return;
      const y0 = y(acc), y1 = y(acc + v);
      const top = si === series.length - 1 || series.slice(si + 1).every(n => !(d[n.key] || 0));
      const hgt = Math.max(0, y0 - y1 - (acc > 0 ? 2 : 0));
      const r = top ? Math.min(4, w / 2, hgt) : 0;
      bars += `<path fill="${s.color}" d="M${x},${y0 - (acc > 0 ? 2 : 0)} V${y0 - (acc > 0 ? 2 : 0) - hgt + r} Q${x},${y0 - (acc > 0 ? 2 : 0) - hgt} ${x + r},${y0 - (acc > 0 ? 2 : 0) - hgt} H${x + w - r} Q${x + w},${y0 - (acc > 0 ? 2 : 0) - hgt} ${x + w},${y0 - (acc > 0 ? 2 : 0) - hgt + r} V${y0 - (acc > 0 ? 2 : 0)} Z"/>`;
      acc += v;
    });
    if (i % every === 0) {
      const dt = new Date(d.date + 'T00:00:00');
      bars += `<text class="tick" x="${x + w / 2}" y="${H - 6}" text-anchor="middle">${dt.toLocaleDateString([], { month: 'short', day: 'numeric' })}</text>`;
    }
    hits += `<rect class="hit" data-i="${i}" x="${m.l + i * bw}" y="${m.t}" width="${bw}" height="${ih}"/>`;
  });
  el.innerHTML = `<div class="legend">${series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.label)}</span>`).join('')}</div>
    <svg viewBox="0 0 ${W} ${H}" height="${H}">${g}<line class="baseline" x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}"/>${bars}${hits}</svg>`;
  el.querySelectorAll('.hit').forEach(r => {
    r.addEventListener('mousemove', e => {
      const d = data[+r.dataset.i];
      const dt = new Date(d.date + 'T00:00:00').toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric' });
      showTip(e, `<div class="tt-title">${dt}</div>` + series.map(s => `<div class="tt-row"><span><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${s.color};margin-right:6px"></i>${esc(s.label)}</span><b>${d[s.key] || 0}</b></div>`).join(''));
      r.setAttribute('fill', 'rgba(255,255,255,0.04)');
    });
    r.addEventListener('mouseleave', () => { hideTip(); r.setAttribute('fill', 'transparent'); });
  });
}

/** Horizontal bars. rows: [{label, value, color?, tip?, parts?:[{value,color,label}]}] */
export function hbars(el, rows, { color = 'var(--series-1)', empty = 'No data yet' } = {}) {
  if (!rows.length) { el.innerHTML = `<div class="muted small" style="padding:18px 0">${esc(empty)}</div>`; return; }
  const max = Math.max(...rows.map(r => r.value), 1);
  el.innerHTML = rows.map((r, i) => {
    const parts = r.parts || [{ value: r.value, color: r.color || color }];
    const segs = parts.filter(p => p.value > 0).map((p, j, arr) =>
      `<div class="hbar-seg ${arr.length > 1 && j === 0 ? 'first' : ''}" style="width:calc(${(p.value / max) * 100}% - ${arr.length > 1 ? 1 : 0}px);background:${p.color}"></div>`).join('');
    return `<div class="hbar-row" data-i="${i}"><span class="bl" title="${esc(r.label)}">${esc(r.label)}</span><div class="hbar-track">${segs}</div><span class="bv">${r.value}</span></div>`;
  }).join('');
  el.querySelectorAll('.hbar-row').forEach(row => {
    const r = rows[+row.dataset.i];
    row.addEventListener('mousemove', e => showTip(e, r.tip || `<div class="tt-title">${esc(r.label)}</div><div class="tt-row"><span>Count</span><b>${r.value}</b></div>`));
    row.addEventListener('mouseleave', hideTip);
  });
}
