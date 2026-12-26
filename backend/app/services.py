"""Application service: run the agent workflow on an image and persist it."""
from __future__ import annotations

import time
import uuid
from datetime import datetime

import cv2
import numpy as np

from .agents.graph import run_workflow
from .core.config import settings
from .core.database import Inspection, SessionLocal
from .vision.imageio import ImageReadError, read_image
from .vision.vector_store import store

META_FIELDS = ("machine_id", "production_line", "shift", "operator", "temperature_c", "humidity_pct",
               "hours_since_maintenance", "notes")


class AnalysisError(Exception):
    pass


def decode_image(data: bytes) -> np.ndarray:
    """Any common photo format (incl. AVIF / iPhone HEIC), upright, at most 2048 px to keep things fast."""
    try:
        return read_image(data, max_side=2048)
    except ImageReadError as exc:
        raise AnalysisError(str(exc)) from None


def _float(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def analyze_image(image_bgr: np.ndarray, filename: str, category: str = "auto", metadata: dict | None = None,
                  source: str = "upload", known_label: str | None = None, created_at: datetime | None = None,
                  confirmed: bool = False) -> dict:
    meta = {k: v for k, v in (metadata or {}).items() if k in META_FIELDS and v not in (None, "")}
    t = time.perf_counter()
    state = run_workflow({
        "image_bgr": image_bgr, "filename": filename, "requested_category": category,
        "metadata": meta, "media_stem": uuid.uuid4().hex[:16], "known_label": known_label,
    })
    det = state.get("detection") or {}
    if "error" in det or not det:
        raise AnalysisError(det.get("error", "Detection failed"))
    cls = state.get("classification") or {}
    rc = state.get("root_cause") or {}
    rep = state.get("report") or {}
    elapsed = (time.perf_counter() - t) * 1000

    result = {k: state.get(k) for k in ("detection", "classification", "retrieval", "root_cause", "recommendation")}
    result["report"] = {k: v for k, v in rep.items() if k != "html"}
    result["trace"] = state.get("trace", [])
    result["metadata"] = meta

    with SessionLocal() as db:
        row = Inspection(
            source=source, filename=filename, category=det["category"],
            category_confidence=det["category_confidence"], anomaly_score=det["anomaly_score"],
            is_anomalous=det["is_anomalous"], severity=det["severity"], defect_area_pct=det["defect_area_pct"],
            defect_type=cls.get("defect_type"), defect_family=cls.get("family"),
            defect_confidence=cls.get("confidence"), true_label=known_label,
            root_cause=rc.get("top_cause"), root_cause_confidence=rc.get("confidence"), confirmed=confirmed,
            machine_id=meta.get("machine_id"), production_line=meta.get("production_line"),
            shift=meta.get("shift"), operator=meta.get("operator"),
            temperature_c=_float(meta.get("temperature_c")), humidity_pct=_float(meta.get("humidity_pct")),
            hours_since_maintenance=_float(meta.get("hours_since_maintenance")), notes=meta.get("notes"),
            embedding=np.asarray(state["vision"]["embedding"], np.float32).tobytes(),
            processing_ms=elapsed, result=result, **det["visuals"],
        )
        if created_at is not None:
            row.created_at = created_at
        db.add(row)
        db.flush()
        if rep.get("html"):
            (settings.reports_dir / f"inspection_{row.id}.html").write_text(rep["html"], encoding="utf-8")
            row.report_url = f"/reports/inspection_{row.id}.html"
        db.commit()
        store.add(row.category, row.id, state["vision"]["embedding"])
        out = row.summary()
    out.update({"result": result, "processing_ms": round(elapsed, 1)})
    return out
