"""Agent 5 - Recommendation.

Turns the diagnosis into a part disposition, prioritised corrective actions
and preventive-maintenance measures, each with an owner and a time frame.
"""
from __future__ import annotations

from .base import InspectionState, agent
from .knowledge import FAMILIES, NORMAL_ACTIONS

OWNER_BY_STAGE = {
    "Handling": "Production / Logistics", "Thermal process": "Process Engineering", "Raw material": "Quality / Supplier QA",
    "Equipment": "Maintenance", "Forming": "Process Engineering", "Machining": "Manufacturing Engineering",
    "Environment": "Facilities / EHS", "Hygiene": "Production / Sanitation", "Cutting": "Maintenance",
    "Finishing": "Process Engineering", "Process": "Process Engineering", "Assembly": "Manufacturing Engineering",
    "Setup": "Production Supervisor", "Printing": "Maintenance",
}
DISPOSITION = {
    "critical": ("Reject & quarantine lot", "Scrap the part and hold all units since the last good inspection."),
    "high": ("Reject part", "Scrap or send for engineering review; increase sampling on the line."),
    "medium": ("Hold for review", "Quality engineer decides rework vs. scrap."),
    "low": ("Accept with review", "Cosmetic-level finding; record and monitor the trend."),
    "none": ("Accept", "Part passes visual inspection."),
}
DUE = {"critical": "Immediately", "high": "Within 4 hours", "medium": "This shift", "low": "Within 48 hours"}


@agent("recommendation")
def recommendation_agent(state: InspectionState) -> dict:
    det = state["detection"]
    sev = det["severity"]
    disp, disp_note = DISPOSITION[sev]
    meta = state.get("metadata") or {}

    if not det["is_anomalous"]:
        actions = [{"type": "corrective", "action": a, "priority": "info", "owner": "Quality", "due": "-"}
                   for a in NORMAL_ACTIONS["corrective"]]
        actions += [{"type": "preventive", "action": a, "priority": "routine", "owner": "Production", "due": "Ongoing"}
                    for a in NORMAL_ACTIONS["preventive"]]
        return {"recommendation": {"disposition": disp, "disposition_note": disp_note, "actions": actions,
                                   "maintenance": None, "confidence": det["confidence"],
                                   "summary": "Part accepted - no corrective action needed."}}

    rc = state["root_cause"]
    fam = FAMILIES[state["classification"]["family"]]
    owner = OWNER_BY_STAGE.get(rc["top_stage"], "Quality")
    due = DUE[sev]
    prio = {"critical": "P1", "high": "P1", "medium": "P2", "low": "P3"}[sev]

    actions = [{"type": "corrective", "action": f"Investigate the probable root cause first: {rc['top_cause']}.",
                "priority": prio, "owner": owner, "due": due}]
    actions += [{"type": "corrective", "action": a, "priority": prio, "owner": owner if i else "Quality", "due": due}
                for i, a in enumerate(fam["corrective"])]
    second = rc["causes"][1] if len(rc["causes"]) > 1 else None
    if second and second["probability"] >= 0.2:
        actions.append({"type": "corrective", "action": f"If not confirmed, check the next candidate: {second['name']}.",
                        "priority": "P2", "owner": OWNER_BY_STAGE.get(second["stage"], "Quality"), "due": "This shift"})
    actions += [{"type": "preventive", "action": a, "priority": "P3", "owner": owner, "due": "Next maintenance window"}
                for a in fam["preventive"]]

    maintenance = None
    ev_keys = {e["key"] for e in rc["evidence"]}
    if "overdue_maint" in ev_keys or rc["top_stage"] in ("Equipment", "Cutting", "Machining") or "recurring_machine" in ev_keys:
        machine = meta.get("machine_id") or "the affected machine"
        maintenance = {"machine": machine,
                       "urgency": "Urgent" if sev in ("critical", "high") else "Planned",
                       "task": f"Preventive maintenance on {machine}: inspect wear parts linked to '{rc['top_cause'].lower()}'."}
        actions.insert(1, {"type": "maintenance", "action": maintenance["task"],
                           "priority": "P1" if maintenance["urgency"] == "Urgent" else "P2",
                           "owner": "Maintenance", "due": due if maintenance["urgency"] == "Urgent" else "Next maintenance window"})

    n_corr = sum(a["type"] != "preventive" for a in actions)
    summary = f"{disp}. {n_corr} corrective and {len(actions) - n_corr} preventive actions; first owner: {owner}, due {due.lower()}."
    return {"recommendation": {"disposition": disp, "disposition_note": disp_note, "actions": actions,
                               "maintenance": maintenance, "confidence": rc["confidence"], "summary": summary}}
