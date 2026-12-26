"""Shared state and tracing for the six agents."""
from __future__ import annotations

import functools
import logging
import math
import operator
import time
from typing import Annotated, Any, Callable, TypedDict

log = logging.getLogger("agents")


class InspectionState(TypedDict, total=False):
    # inputs
    image_bgr: Any
    filename: str
    requested_category: str
    metadata: dict
    media_stem: str
    known_label: str | None
    # agent outputs
    vision: dict
    detection: dict
    classification: dict
    retrieval: dict
    root_cause: dict
    recommendation: dict
    report: dict
    trace: Annotated[list, operator.add]


AGENTS = [
    {"key": "detection", "name": "Anomaly Detection Agent", "icon": "scan"},
    {"key": "classification", "name": "Defect Classification Agent", "icon": "tag"},
    {"key": "retrieval", "name": "Similarity & Retrieval Agent", "icon": "search"},
    {"key": "root_cause", "name": "Root Cause Analysis Agent", "icon": "branch"},
    {"key": "recommendation", "name": "Recommendation Agent", "icon": "wrench"},
    {"key": "report", "name": "Report Generation Agent", "icon": "file"},
]
AGENT_NAMES = {a["key"]: a["name"] for a in AGENTS}


def agent(key: str) -> Callable:
    """Wrap an agent node: time it and append a trace entry for the UI."""
    def deco(fn: Callable[[InspectionState], dict]) -> Callable[[InspectionState], dict]:
        @functools.wraps(fn)
        def wrapper(state: InspectionState) -> dict:
            t = time.perf_counter()
            try:
                out = fn(state)
                status = out.pop("_status", "completed")
            except Exception as exc:  # keep the pipeline alive; report the failure
                log.exception("%s failed", key)
                out, status = {key: {"error": str(exc)}}, "failed"
            result = out.get(key, {})
            entry = {
                "agent": key,
                "name": AGENT_NAMES[key],
                "status": status,
                "duration_ms": round((time.perf_counter() - t) * 1000, 1),
                "summary": result.get("summary", "") if isinstance(result, dict) else "",
                "confidence": result.get("confidence") if isinstance(result, dict) else None,
            }
            out["trace"] = [entry]
            return out
        return wrapper
    return deco


def skipped(key: str, reason: str) -> dict:
    return {"trace": [{"agent": key, "name": AGENT_NAMES[key], "status": "skipped",
                       "duration_ms": 0.0, "summary": reason, "confidence": None}]}


def margin_confidence(score01: float, scale: float = 12.0) -> float:
    """How sure the decision is, from the distance to the 0.5 threshold."""
    return 1.0 / (1.0 + math.exp(-abs(score01 - 0.5) * scale)) * 1.0
