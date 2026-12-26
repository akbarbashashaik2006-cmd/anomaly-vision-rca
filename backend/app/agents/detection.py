"""Agent 1 - Anomaly Detection.

Identifies the product (or uses the one given), runs PatchCore against that
product's memory bank of normal patches, calibrates the score so 0.5 is the
decision threshold, extracts defective regions and writes the heatmap visuals.
"""
from __future__ import annotations

from ..vision.engine import get_engine, marked_map, save_visuals
from ..vision.zeroshot import get_zeroshot
from .base import InspectionState, agent, margin_confidence
from .knowledge import PRODUCTS

ZERO_SHOT = "zero_shot"
ZS_NOTE = ("Zero-shot (any-part) mode - lower accuracy: this product was never trained, so CLIP compares the image "
           "with text descriptions of good and damaged parts. Add the product with 10+ good photos for reliable results.")


def severity_of(is_anomalous: bool, score01: float, area_pct: float) -> str:
    if not is_anomalous:
        return "none"
    if score01 >= 0.85 or area_pct >= 8:
        return "critical"
    if score01 >= 0.7 or area_pct >= 3:
        return "high"
    if score01 >= 0.58 or area_pct >= 0.8:
        return "medium"
    return "low"


def zero_shot_detection(state: InspectionState, reason: str, recog: dict | None) -> dict:
    zs = get_zeroshot()
    if not zs.available:
        raise ValueError("Zero-shot mode needs the CLIP weights (see README) - choose a trained product instead.")
    img = state["image_bgr"]
    rgb = img[..., ::-1].copy()
    obj, obj_p = zs.guess_object(rgb)
    r = zs.analyze(rgb, obj)
    score = r["score01"]
    is_anom = score >= 0.5
    shown, regions = marked_map(r["map01"], is_anom)
    area = sum(x["area_pct"] for x in regions)
    sev = severity_of(is_anom, score, area)
    urls = save_visuals(img, shown, state["media_stem"], marks=is_anom, regions=regions)
    types = r["defect_types"]
    label, conf = next(iter(types.items()))
    product = {"label": f"Unknown part (looks like: {obj})", "material": "unknown", "process": "unknown"}
    h, w = img.shape[:2]
    v = {"category": ZERO_SHOT, "raw_score": r["raw_score"], "score01": score, "map01": r["map01"],
         "classification": {"label": label, "confidence": conf, "scores": types, "method": "CLIP text prompts (zero-shot)"},
         "embedding": r["embedding"], "regions": regions, "inference_ms": r["inference_ms"],
         "calibration": {"image_threshold": zs.calibration["t"], "mode": "zero-shot"}}
    if is_anom:
        where = ", ".join(x["location"] for x in regions[:3]) or "diffuse"
        summary = (f"Zero-shot: likely damage on this {obj} - score {score:.2f} (threshold 0.50), "
                   f"{len(regions)} region(s) at {where}. Lower accuracy than a trained product.")
    else:
        summary = (f"Zero-shot: no clear damage found on this {obj} - score {score:.2f} < 0.50. "
                   "Lower accuracy than a trained product.")
    return {"vision": v, "detection": {
        "category": ZERO_SHOT, "product": product, "category_mode": "zero-shot (unknown product)",
        "category_confidence": round(obj_p, 4), "category_candidates": {obj: round(obj_p, 4)},
        "zero_shot": {"object_guess": obj, "object_confidence": round(obj_p, 4), "reason": reason,
                      "recognizer": recog, "note": ZS_NOTE, "global_score": round(r["global"], 4)},
        "anomaly_score": round(score, 4), "raw_score": round(r["raw_score"], 4), "threshold": 0.5,
        "raw_threshold": round(zs.calibration["t"], 4), "is_anomalous": is_anom, "severity": sev,
        "defect_area_pct": round(area, 3), "regions": regions, "image_size": [w, h],
        "inference_ms": round(r["inference_ms"], 1), "visuals": urls,
        "confidence": round(margin_confidence(score) * 0.7, 4),  # discounted: zero-shot is less reliable
        "method": "Zero-shot WinCLIP-style: CLIP ViT-B/16 (OpenAI) on 75 multi-scale windows vs good/damaged text prompts",
        "summary": summary,
    }}


@agent("detection")
def detection_agent(state: InspectionState) -> dict:
    engine = get_engine()
    img = state["image_bgr"]
    requested = (state.get("requested_category") or "auto").lower()
    if requested == ZERO_SHOT:
        return zero_shot_detection(state, "not a trained product (you chose any-part mode)", None)
    if requested == "auto":
        category, cat_conf, cat_top, sim = engine.recognise(img[..., ::-1].copy(), with_similarity=True)
        if sim < engine.min_similarity:
            closest = PRODUCTS.get(category, {}).get("label", category)
            why = (f"not one of the {len(engine.categories)} trained products "
                   f"(closest is {closest}, similarity {sim:.3f} < {engine.min_similarity:.3f})")
            if get_zeroshot().available:
                return zero_shot_detection(state, why, {"closest": category, "closest_label": closest,
                                                        "similarity": round(sim, 4), "candidates": cat_top})
            raise ValueError(
                f"Unknown product: this image is {why}. "
                "If it really is one of them, choose the product category manually and run again.")
        cat_mode = "auto-detected"
    else:
        category, cat_conf, cat_top, cat_mode = requested, 1.0, {requested: 1.0}, "user-selected"

    v = engine.analyze(img, category)
    score = v["score01"]
    is_anom = score >= 0.5
    shown, regions = marked_map(v["map01"], is_anom)  # a defective part always gets its defect area marked
    area = sum(r["area_pct"] for r in regions)
    sev = severity_of(is_anom, score, area)
    urls = save_visuals(img, shown, state["media_stem"], marks=is_anom, regions=regions)
    conf = margin_confidence(score)
    product = PRODUCTS.get(category, {"label": category.replace("_", " ").title()})
    h, w = img.shape[:2]

    if is_anom:
        where = ", ".join(r["location"] for r in regions[:3]) or "diffuse"
        summary = (f"Anomaly detected on {product['label'].lower()} - score {score:.2f} "
                   f"(threshold 0.50), {len(regions)} region(s) at {where}, {area:.2f}% of the image.")
    else:
        summary = f"No anomaly - score {score:.2f} is below the 0.50 threshold for {product['label'].lower()}."

    return {
        "vision": v,
        "detection": {
            "category": category,
            "product": product,
            "category_mode": cat_mode,
            "category_confidence": round(cat_conf, 4),
            "category_candidates": cat_top,
            "anomaly_score": round(score, 4),
            "raw_score": round(v["raw_score"], 4),
            "threshold": 0.5,
            "raw_threshold": round(v["calibration"].get("image_threshold", 0.0), 4),
            "is_anomalous": is_anom,
            "severity": sev,
            "defect_area_pct": round(area, 3),
            "regions": regions,
            "image_size": [w, h],
            "inference_ms": round(v["inference_ms"], 1),
            "visuals": urls,
            "confidence": round(conf, 4),
            "method": "PatchCore (Wide-ResNet50 layer2+3 patch features, coreset memory bank, FAISS kNN)",
            "summary": summary,
        },
    }
