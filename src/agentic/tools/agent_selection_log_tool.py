"""
agent_selection_log_tool.py

Purpose:
--------
A CrewAI tool that lets the Weight Advisor agent read its OWN past
recommendations for one client, per network context, together with
whether the guardrail would have accepted each one and -- the part no
other tool provides -- what actually happened when that recommendation
was tested for real (probe_outcome, from probe_live_weight_advisor.py).

This is different from the other three tools, which all describe the
underlying simulation history (what weights the real, deterministic
controller used and what happened). This tool instead answers "what
has this agent itself already tried, and was it any good" -- so a
rerun doesn't repeat an already-caught fabrication, or ignore a past
suggestion that turned out neutral or genuinely helpful.
"""

import json
from pathlib import Path

from crewai.tools import tool

from src.constants import AGENTS_OUTPUT


@tool("Read Recent Agent Selection Log")
def get_recent_agent_selection_log(
    client_id: str, max_entries: int = 20
) -> str:
    """
    Read the most recent agent_selection_log.jsonl entries for one
    client, most recent first. Each entry is one past recommendation
    for one network context ("poor", "moderate", or "good"), and
    reports: the weights that were recommended that time
    (recommended_weights), this agent's own stated reasoning at the
    time (model_reasoning), whether the deterministic guardrail would
    have accepted those values (guardrail_verdict -- including exactly
    which fields, if any, were outside anything ever genuinely tested),
    and the real, measured session outcome when those weights were
    actually applied and run (probe_outcome -- total_qoe,
    total_energy_penalty, stall_count, quality_switch_count,
    deadline_miss_count).

    Use this to avoid repeating a mistake this agent already made: if a
    past recommendation for a context was rejected by the guardrail for
    a specific field being out of range, do not propose a similarly
    out-of-range value for that same field again. If a past
    recommendation was tested and its probe_outcome was worse than or
    equal to the baseline, that specific change did not help and should
    not simply be repeated. Returns an empty list if this client has no
    prior entries yet -- that is normal for a first-ever recommendation
    and is not itself something to flag as missing data.
    """

    log_path = (
        Path(AGENTS_OUTPUT) / "shared_memory" / "agent_selection_log.jsonl"
    )

    if not log_path.exists():
        return json.dumps([])

    matching_entries = []

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("client_id") == client_id:
                matching_entries.append(record)

    recent_entries = matching_entries[-max_entries:]
    recent_entries.reverse()  # most recent first

    summarized = [
        {
            "timestamp": entry.get("timestamp"),
            "context": entry.get("context"),
            "recommended_weights": entry.get("recommended_weights"),
            "model_reasoning": entry.get("model_reasoning"),
            "guardrail_verdict": entry.get("guardrail_verdict"),
            "probe_outcome": entry.get("probe_outcome"),
        }
        for entry in recent_entries
    ]

    return json.dumps(summarized)
