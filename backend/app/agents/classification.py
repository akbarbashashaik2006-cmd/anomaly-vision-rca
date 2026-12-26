"""Agent 2 - Defect Classification.

Names the defect type with the per-product logistic-regression classifier
(anomaly-weighted CNN features + region shape/colour descriptors) and maps it
to a generic defect family used by the root-cause knowledge base.
"""
from __future__ import annotations

from .base import InspectionState, agent
from .knowledge import FAMILIES, family_of, pretty


@agent("classification")
def classification_agent(state: InspectionState) -> dict:
    det, v = state["detection"], state["vision"]
    clf = v.get("classification")
    if clf is None:
        # No labelled defects for this product: report a generic defect.
        label, conf, scores, method = "defective", det["confidence"], {"defective": 1.0}, "no classifier trained - generic label"
    else:
        label, conf, scores = clf["label"], clf["confidence"], clf["scores"]
        method = clf.get("method", "logistic regression on PatchCore features")

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    family = family_of(label)
    fam = FAMILIES[family]
    uncertain = conf < 0.5
    alt = ranked[1] if len(ranked) > 1 else None
    summary = f"Classified as '{pretty(label)}' ({fam['label'].lower()}) with {conf:.0%} confidence"
    if uncertain and alt:
        summary += f"; low confidence - also possible: {pretty(alt[0])} ({alt[1]:.0%})"
    summary += "."

    return {"classification": {
        "defect_type": label,
        "defect_label": pretty(label),
        "family": family,
        "family_label": fam["label"],
        "criticality": fam["criticality"],
        "confidence": round(float(conf), 4),
        "uncertain": uncertain,
        "probabilities": [{"label": k, "pretty": pretty(k), "p": round(float(p), 4)} for k, p in ranked],
        "known_label": state.get("known_label"),
        "method": method,
        "summary": summary,
    }}
