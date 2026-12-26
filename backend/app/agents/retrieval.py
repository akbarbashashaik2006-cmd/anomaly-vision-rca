"""Agent 3 - Similarity & Retrieval.

Searches the FAISS index of historical defects of the same product for the
closest cases (cosine similarity of 64-d defect embeddings), reports which
defect types and root causes those cases had, and checks how often the same
machine produced this defect recently.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta

from sqlalchemy import func, select

from ..core.config import settings
from ..core.database import Inspection, SessionLocal, utcnow
from ..vision.vector_store import store
from .base import InspectionState, agent
from .knowledge import pretty

# Embeddings this close are the same photo inspected again, not an independent past defect. Counting them
# let a re-inspected image "find" its own earlier copies at 100% and vote for whatever cause it got last time.
REPEAT_SIMILARITY = 0.995


@agent("retrieval")
def retrieval_agent(state: InspectionState) -> dict:
    det, v = state["detection"], state["vision"]
    cat = det["category"]
    hits = store.search(cat, v["embedding"], k=settings.similar_k * 10)
    meta = state.get("metadata") or {}
    with SessionLocal() as db:
        rows = {r.id: r for r in db.scalars(select(Inspection).where(Inspection.id.in_([i for i, _ in hits])))} if hits else {}
        cases, repeats = [], []
        for rid, sim in hits:
            r = rows.get(rid)
            if r is None or not r.is_anomalous:
                continue
            (repeats if sim >= REPEAT_SIMILARITY else cases).append({
                "id": r.id, "similarity": round(sim, 4), "defect_type": r.true_label or r.defect_type,
                "defect_label": pretty(r.true_label or r.defect_type), "root_cause": r.root_cause,
                "root_cause_id": ((r.result or {}).get("root_cause") or {}).get("top_id"),
                "confirmed": r.confirmed, "severity": r.severity, "source": r.source,
                "machine_id": r.machine_id, "created_at": r.created_at.isoformat() if r.created_at else None,
                "image_url": r.image_url, "overlay_url": r.overlay_url, "filename": r.filename,
            })
            if len(cases) >= settings.similar_k:
                break
        # An engineer's confirmation of this same image is real knowledge: keep one such repeat as evidence.
        confirmed_repeat = next((c for c in repeats if c["confirmed"]), None)
        if confirmed_repeat:
            cases = [{**confirmed_repeat, "repeat": True}] + cases[:settings.similar_k - 1]

        # Recurrence on the same machine in the last 7 days.
        recurrence = None
        machine = meta.get("machine_id")
        if machine:
            since = utcnow() - timedelta(days=7)
            q = select(Inspection.defect_type, func.count()).where(
                Inspection.machine_id == machine, Inspection.category == cat,
                Inspection.is_anomalous.is_(True), Inspection.created_at >= since).group_by(Inspection.defect_type)
            counts = {k: n for k, n in db.execute(q).all()}
            total = sum(counts.values())
            recurrence = {"machine_id": machine, "window_days": 7, "anomalies": total, "by_type": counts}
        hist_total = db.scalar(select(func.count()).select_from(Inspection).where(Inspection.category == cat)) or 0

    votes: dict[str, float] = defaultdict(float)
    for c in cases:
        if c["defect_type"]:
            votes[c["defect_type"]] += max(c["similarity"], 0)
    total_w = sum(votes.values()) or 1.0
    consensus = sorted(({"label": k, "pretty": pretty(k), "weight": round(w / total_w, 4)} for k, w in votes.items()),
                       key=lambda d: -d["weight"])
    cause_counts = Counter(c["root_cause"] for c in cases if c["root_cause"])
    top_sim = cases[0]["similarity"] if cases else 0.0
    conf = round(float(max(0.0, top_sim)), 4) if cases else 0.0

    if cases:
        agree = state.get("classification", {}).get("defect_type")
        summary = (f"Found {len(cases)} similar historical defects (best match {top_sim:.0%} similar). "
                   f"Most similar cases were '{consensus[0]['pretty']}'"
                   + (" - agrees with the classifier." if consensus and consensus[0]["label"] == agree else "."))
    else:
        summary = f"No similar historical defects yet for this product ({hist_total} past inspections)."
    if repeats:
        summary += (f" This image was inspected before ({len(repeats)}x, latest #{max(c['id'] for c in repeats)}); "
                    "those repeats are not counted as separate evidence"
                    + (" except the engineer-confirmed one." if confirmed_repeat else "."))

    return {"retrieval": {
        "similar_cases": cases,
        "repeat_of": sorted(c["id"] for c in repeats),
        "consensus": consensus,
        "historical_root_causes": [{"root_cause": k, "count": n} for k, n in cause_counts.most_common()],
        "recurrence": recurrence,
        "index_size": store.size().get(cat, 0),
        "history_size": hist_total,
        "confidence": conf,
        "method": "FAISS IndexFlatIP (cosine) over 64-d PCA defect embeddings, per product",
        "summary": summary,
    }}
