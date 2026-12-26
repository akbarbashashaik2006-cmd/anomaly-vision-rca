"""Agent 4 - Root Cause Analysis.

Explainable Bayesian-style scoring: every candidate cause of the defect family
starts from a prior weight, is multiplied by the evidence it reacts to
(process metadata, defect geometry, machine recurrence) and gets extra weight
from root causes recorded on the most similar historical cases. Each cause
keeps the list of evidence that moved it, so the ranking can be explained.
"""
from __future__ import annotations

from .base import InspectionState, agent
from .knowledge import FAMILIES

EVIDENCE_TEXT = {
    "humid": "High humidity ({humidity:.0f}% RH > 65%)",
    "hot": "High ambient/process temperature ({temperature:.0f} C > 35 C)",
    "overdue_maint": "Machine overdue for maintenance ({hours:.0f} h since last service > 400 h)",
    "night_shift": "Produced on the night shift",
    "elongated": "Elongated defect shape (aspect ratio {elong:.1f})",
    "large_area": "Large affected area ({area:.1f}% of the image)",
    "small_area": "Small, localised defect ({area:.2f}% of the image)",
    "edge_location": "Defect located near the part edge ({loc})",
    "multi_region": "{n} separate defect regions",
    "recurring_machine": "Machine {machine} produced {count} similar anomalies in the last 7 days",
}


def collect_evidence(state: InspectionState) -> dict[str, str]:
    meta = state.get("metadata") or {}
    det = state["detection"]
    regions = det.get("regions") or []
    ev: dict[str, str] = {}

    def num(key):
        try:
            return float(meta.get(key)) if meta.get(key) not in (None, "") else None
        except (TypeError, ValueError):
            return None

    hum, temp, hours = num("humidity_pct"), num("temperature_c"), num("hours_since_maintenance")
    if hum is not None and hum > 65:
        ev["humid"] = EVIDENCE_TEXT["humid"].format(humidity=hum)
    if temp is not None and temp > 35:
        ev["hot"] = EVIDENCE_TEXT["hot"].format(temperature=temp)
    if hours is not None and hours > 400:
        ev["overdue_maint"] = EVIDENCE_TEXT["overdue_maint"].format(hours=hours)
    if (meta.get("shift") or "").lower() == "night":
        ev["night_shift"] = EVIDENCE_TEXT["night_shift"]
    if regions:
        top = regions[0]
        if top["elongation"] >= 3:
            ev["elongated"] = EVIDENCE_TEXT["elongated"].format(elong=top["elongation"])
        area = det["defect_area_pct"]
        if area >= 5:
            ev["large_area"] = EVIDENCE_TEXT["large_area"].format(area=area)
        elif area < 1:
            ev["small_area"] = EVIDENCE_TEXT["small_area"].format(area=area)
        cx, cy = top["centroid"]
        if min(cx, cy, 1 - cx, 1 - cy) < 0.18:
            ev["edge_location"] = EVIDENCE_TEXT["edge_location"].format(loc=top["location"])
        if len(regions) >= 3:
            ev["multi_region"] = EVIDENCE_TEXT["multi_region"].format(n=len(regions))
    rec = (state.get("retrieval") or {}).get("recurrence")
    if rec and rec.get("anomalies", 0) >= 2:
        ev["recurring_machine"] = EVIDENCE_TEXT["recurring_machine"].format(machine=rec["machine_id"], count=rec["anomalies"])
    return ev


@agent("root_cause")
def root_cause_agent(state: InspectionState) -> dict:
    cls = state["classification"]
    fam = FAMILIES[cls["family"]]
    evidence = collect_evidence(state)
    similar = (state.get("retrieval") or {}).get("similar_cases", [])

    scored = []
    for c in fam["causes"]:
        s = c["weight"]
        reasons = []
        for key, mult in c["boost"].items():
            if key in evidence:
                s *= mult
                reasons.append({"text": evidence[key], "effect": f"x{mult:.1f}", "kind": "process"})
        hist = [h for h in similar if h.get("root_cause_id") == c["id"]]
        if hist:
            w = sum(max(h["similarity"], 0) * (2.0 if h["confirmed"] else 1.0) for h in hist)
            s += 0.12 * w
            reasons.append({"text": f"{len(hist)} similar past case(s) had this root cause"
                                    + (" (engineer-confirmed)" if any(h["confirmed"] for h in hist) else ""),
                            "effect": f"+{0.12 * w:.2f}", "kind": "history"})
        scored.append({**{k: c[k] for k in ("id", "name", "stage", "why")}, "score": s, "evidence": reasons})

    total = sum(c["score"] for c in scored) or 1.0
    for c in scored:
        c["probability"] = round(c["score"] / total, 4)
        del c["score"]
    scored.sort(key=lambda c: -c["probability"])
    top = scored[0]
    # Confidence: how clearly the top cause stands out, tempered by classifier certainty.
    margin = top["probability"] - (scored[1]["probability"] if len(scored) > 1 else 0)
    conf = round(min(0.97, (0.45 + margin) * (0.6 + 0.4 * cls["confidence"])), 4)

    because = "; ".join(e["text"] for e in top["evidence"][:3]) or "the defect-type prior (no strong process evidence supplied)"
    summary = f"Most probable root cause: {top['name']} ({top['probability']:.0%}), based on {because}."
    return {"root_cause": {
        "family": cls["family"],
        "top_id": top["id"],
        "top_cause": top["name"],
        "top_stage": top["stage"],
        "causes": scored,
        "evidence": [{"key": k, "text": t} for k, t in evidence.items()],
        "confidence": conf,
        "explanation": f"{top['why']} Evidence: {because}.",
        "method": "Knowledge-base priors x process/geometry evidence + similar-case votes",
        "summary": summary,
    }}
