"""Agent 6 - Report Generation.

Collects every agent's output into a structured report with an overall
confidence score, and renders a self-contained, printable HTML report
(images embedded) that can be downloaded or saved as PDF from the browser.
"""
from __future__ import annotations

import base64
import html
import math
from datetime import datetime

from ..core.config import settings
from .base import InspectionState, agent
from .knowledge import pretty


def overall_confidence(state: InspectionState) -> float:
    parts = [state["detection"]["confidence"]]
    if state["detection"]["is_anomalous"]:
        parts += [state.get("classification", {}).get("confidence", 0.5),
                  state.get("root_cause", {}).get("confidence", 0.5)]
    parts = [max(p or 0.01, 0.01) for p in parts]
    return round(math.exp(sum(math.log(p) for p in parts) / len(parts)), 4)


@agent("report")
def report_agent(state: InspectionState) -> dict:
    det = state["detection"]
    cls = state.get("classification") or {}
    rc = state.get("root_cause") or {}
    rec = state.get("recommendation") or {}
    ret = state.get("retrieval") or {}
    conf = overall_confidence(state)
    verdict = "DEFECTIVE" if det["is_anomalous"] else "PASS"

    if det["is_anomalous"]:
        headline = (f"{det['product']['label']}: {cls.get('defect_label', 'defect')} detected "
                    f"({det['severity']} severity, score {det['anomaly_score']:.2f}). "
                    f"Probable root cause: {rc.get('top_cause', 'n/a')}. Disposition: {rec.get('disposition', '-')}.")
    else:
        headline = f"{det['product']['label']}: no anomaly found (score {det['anomaly_score']:.2f} < 0.50). Part accepted."

    report = {
        "title": f"Visual Inspection Report - {det['product']['label']}",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "verdict": verdict,
        "headline": headline,
        "overall_confidence": conf,
        "confidence_breakdown": {
            "detection": det["confidence"],
            "classification": cls.get("confidence"),
            "retrieval": ret.get("confidence"),
            "root_cause": rc.get("confidence"),
        },
        "confidence": conf,
        "summary": f"Report generated - verdict {verdict}, overall confidence {conf:.0%}.",
    }
    report["html"] = render_html(state, report)
    return {"report": report}


# --------------------------------------------------------------------- HTML
def _img(url: str) -> str:
    path = settings.media_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        return ""
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else "-"


def render_html(state: InspectionState, report: dict) -> str:
    det = state["detection"]
    cls = state.get("classification") or {}
    rc = state.get("root_cause") or {}
    rec = state.get("recommendation") or {}
    ret = state.get("retrieval") or {}
    meta = state.get("metadata") or {}
    v = det["visuals"]
    anom = det["is_anomalous"]
    color = "#dc3c3d" if anom else "#0aac23"

    meta_rows = "".join(f"<tr><th>{_e(pretty(k))}</th><td>{_e(val)}</td></tr>"
                        for k, val in meta.items() if val not in (None, ""))
    region_rows = "".join(
        f"<tr><td>{i + 1}</td><td>{_e(r['location'])}</td><td>{r['area_pct']:.2f}%</td><td>{r['peak']:.2f}</td>"
        f"<td>{r['elongation']}</td><td>{r['bbox']}</td></tr>" for i, r in enumerate(det.get("regions", [])))
    prob_rows = "".join(f"<tr><td>{_e(p['pretty'])}</td><td>{p['p']:.1%}</td></tr>" for p in cls.get("probabilities", [])[:6])
    cause_rows = "".join(
        f"<tr><td>{i + 1}</td><td><b>{_e(c['name'])}</b><br><small>{_e(c['why'])}</small></td><td>{_e(c['stage'])}</td>"
        f"<td>{c['probability']:.0%}</td><td>{'<br>'.join(_e(e['text']) + ' (' + e['effect'] + ')' for e in c['evidence']) or '-'}</td></tr>"
        for i, c in enumerate(rc.get("causes", [])))
    action_rows = "".join(
        f"<tr><td>{_e(a['type'])}</td><td>{_e(a['action'])}</td><td>{_e(a['priority'])}</td><td>{_e(a['owner'])}</td><td>{_e(a['due'])}</td></tr>"
        for a in rec.get("actions", []))
    sim_rows = "".join(
        f"<tr><td>#{c['id']}</td><td>{c['similarity']:.0%}</td><td>{_e(c['defect_label'])}</td><td>{_e(c['root_cause'])}</td>"
        f"<td>{_e(c['source'])}</td></tr>" for c in ret.get("similar_cases", []))
    trace_rows = "".join(
        f"<tr><td>{_e(t['name'])}</td><td>{_e(t['status'])}</td><td>{t['duration_ms']:.0f} ms</td><td>{_e(t['summary'])}</td></tr>"
        for t in state.get("trace", []))
    cb = report["confidence_breakdown"]
    cb_rows = "".join(f"<tr><th>{_e(pretty(k))}</th><td>{'-' if val is None else f'{val:.0%}'}</td></tr>" for k, val in cb.items())

    def section(title, body, show=True):
        return f"<section><h2>{title}</h2>{body}</section>" if show and body else ""

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{_e(report['title'])}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;margin:0;background:#f4f5f7}}
.page{{max-width:980px;margin:24px auto;background:#fff;padding:36px 44px;border-radius:12px;box-shadow:0 2px 12px rgba(0,0,0,.06)}}
header{{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:2px solid #eee;padding-bottom:16px}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:#555;margin:28px 0 10px;border-bottom:1px solid #eee;padding-bottom:6px}}
.verdict{{font-weight:700;font-size:20px;color:#fff;background:{color};padding:8px 16px;border-radius:8px}}
.muted{{color:#666;font-size:13px}} .headline{{font-size:15px;background:#f7f7f9;border-left:4px solid {color};padding:12px 14px;margin-top:16px}}
.kpis{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-top:16px}} .kpi{{background:#f7f7f9;border-radius:8px;padding:10px}}
.kpi b{{display:block;font-size:18px}} .kpi span{{font-size:11px;color:#666;text-transform:uppercase}}
.imgs{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}} .imgs figure{{margin:0}} .imgs img{{width:100%;border-radius:6px;border:1px solid #ddd}}
figcaption{{font-size:12px;color:#666;text-align:center;margin-top:4px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #eee;vertical-align:top}}
th{{color:#555;font-weight:600}} small{{color:#777}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
footer{{margin-top:30px;font-size:11px;color:#888;border-top:1px solid #eee;padding-top:10px}}
@media print{{body{{background:#fff}} .page{{box-shadow:none;margin:0;max-width:none}}}}
</style></head><body><div class="page">
<header><div><h1>{_e(report['title'])}</h1>
<div class="muted">File: {_e(state.get('filename'))} &middot; Generated {report['generated_at']} &middot; {_e(det['category_mode'])} product: {_e(det['category'])}</div></div>
<div class="verdict">{report['verdict']}</div></header>
<div class="headline">{_e(report['headline'])}</div>
<div class="kpis">
<div class="kpi"><span>Anomaly score</span><b>{det['anomaly_score']:.2f}</b></div>
<div class="kpi"><span>Severity</span><b>{_e(det['severity']).title()}</b></div>
<div class="kpi"><span>Defect type</span><b>{_e(cls.get('defect_label', '-'))}</b></div>
<div class="kpi"><span>Affected area</span><b>{det['defect_area_pct']:.2f}%</b></div>
<div class="kpi"><span>Overall confidence</span><b>{report['overall_confidence']:.0%}</b></div></div>
{section('Visual evidence', f'''<div class="imgs"><figure><img src="{_img(v['image_url'])}"><figcaption>Original</figcaption></figure>
<figure><img src="{_img(v['heatmap_url'])}"><figcaption>Anomaly heatmap</figcaption></figure>
<figure><img src="{_img(v['overlay_url'])}"><figcaption>Overlay with defect regions</figcaption></figure></div>''')}
<div class="grid2">{section('Detected regions', f'<table><tr><th>#</th><th>Location</th><th>Area</th><th>Peak</th><th>Elong.</th><th>BBox [x,y,w,h]</th></tr>{region_rows}</table>', anom and region_rows)}
{section('Defect classification', f'<table><tr><th>Defect type</th><th>Probability</th></tr>{prob_rows}</table><p class="muted">{_e(cls.get("method"))}</p>', anom)}</div>
{section('Root cause analysis', f'<p>{_e(rc.get("explanation"))}</p><table><tr><th>#</th><th>Candidate cause</th><th>Stage</th><th>Probability</th><th>Evidence</th></tr>{cause_rows}</table>', anom)}
{section('Recommended actions', f'<p><b>Disposition:</b> {_e(rec.get("disposition"))} - {_e(rec.get("disposition_note"))}</p><table><tr><th>Type</th><th>Action</th><th>Priority</th><th>Owner</th><th>Due</th></tr>{action_rows}</table>')}
{section('Similar historical defects', f'<table><tr><th>Case</th><th>Similarity</th><th>Defect</th><th>Root cause</th><th>Source</th></tr>{sim_rows}</table>', anom and sim_rows)}
<div class="grid2">{section('Inspection context', f'<table>{meta_rows}</table>', bool(meta_rows))}
{section('Confidence breakdown', f'<table>{cb_rows}</table>')}</div>
{section('Agent execution trace', f'<table><tr><th>Agent</th><th>Status</th><th>Time</th><th>Output</th></tr>{trace_rows}</table>')}
<footer>Generated by AnomalyVision RCA - PatchCore anomaly detection (Wide-ResNet50 + FAISS), defect classifier, FAISS similarity search and knowledge-based root cause analysis orchestrated with LangGraph. Model decisions should be verified by a quality engineer.</footer>
</div></body></html>"""
