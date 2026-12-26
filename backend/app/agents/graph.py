r"""LangGraph workflow wiring the six agents.

    detection --(anomalous)--> classification -> retrieval -> root_cause -> recommendation -> report
              \--(normal)-----------------------------------------------> recommendation -> report
"""
from __future__ import annotations

import logging

from .base import InspectionState, skipped
from .classification import classification_agent
from .detection import detection_agent
from .recommendation import recommendation_agent
from .report import report_agent
from .retrieval import retrieval_agent
from .root_cause import root_cause_agent

log = logging.getLogger("graph")


def _route_after_detection(state: InspectionState) -> str:
    det = state.get("detection") or {}
    if "error" in det:
        return "report"
    return "classification" if det.get("is_anomalous") else "skip_defect_agents"


def _skip_defect_agents(state: InspectionState) -> dict:
    reason = "Skipped - part is normal."
    out = {"trace": []}
    for key in ("classification", "retrieval", "root_cause"):
        out["trace"] += skipped(key, reason)["trace"]
    return out


def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:  # pragma: no cover - fallback keeps the app usable without langgraph
        log.warning("langgraph not installed - using the sequential fallback runner")
        return None
    g = StateGraph(InspectionState)
    g.add_node("detection", detection_agent)
    g.add_node("classification", classification_agent)
    g.add_node("retrieval", retrieval_agent)
    g.add_node("root_cause", root_cause_agent)
    g.add_node("skip_defect_agents", _skip_defect_agents)
    g.add_node("recommendation", recommendation_agent)
    g.add_node("report", report_agent)
    g.add_edge(START, "detection")
    g.add_conditional_edges("detection", _route_after_detection,
                            {"classification": "classification", "skip_defect_agents": "skip_defect_agents",
                             "report": "report"})
    g.add_edge("classification", "retrieval")
    g.add_edge("retrieval", "root_cause")
    g.add_edge("root_cause", "recommendation")
    g.add_edge("skip_defect_agents", "recommendation")
    g.add_edge("recommendation", "report")
    g.add_edge("report", END)
    return g.compile()


def _sequential(state: InspectionState) -> InspectionState:
    def apply(update):
        trace = update.pop("trace", [])
        state.update(update)
        state["trace"] = state.get("trace", []) + trace
    apply(detection_agent(state))
    route = _route_after_detection(state)
    if route == "classification":
        for fn in (classification_agent, retrieval_agent, root_cause_agent):
            apply(fn(state))
    elif route == "skip_defect_agents":
        apply(_skip_defect_agents(state))
    if route != "report":
        apply(recommendation_agent(state))
    apply(report_agent(state))
    return state


_graph = None


def run_workflow(state: InspectionState) -> InspectionState:
    global _graph
    if _graph is None:
        _graph = build_graph() or False
    state.setdefault("trace", [])
    if _graph:
        return _graph.invoke(state)
    return _sequential(state)


def engine_name() -> str:
    global _graph
    if _graph is None:
        _graph = build_graph() or False
    return "LangGraph StateGraph" if _graph else "sequential fallback"
