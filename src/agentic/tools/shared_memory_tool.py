"""
shared_memory_tool.py

Purpose:
--------
A CrewAI tool that lets the Weight Advisor agent read recent session
records from the Traffic Optimization shared-memory log.
"""

import json
from pathlib import Path

from crewai.tools import tool

from src.constants import AGENTS_OUTPUT


@tool("Read Recent Traffic Optimization Sessions")
def get_recent_sessions(client_id: str, max_sessions: int = 10) -> str:
    """
    Read the most recent shared-memory session records for one client,
    most recent first. Each record includes the weights used that
    session (switch_cost_weight, stall_weight, energy_weight,
    marginal_utility_threshold), what happened (stall_count,
    total_rebuffer_time_sec, quality_switch_count, upward/downward
    switch counts, average_selected_quality, deadline_miss_count,
    forced_downgrade_count), and the network conditions for that
    session (average_measured_throughput_kbps). Returns an empty list
    if no sessions have been recorded yet for this client.
    """

    shared_memory_path = (
        Path(AGENTS_OUTPUT) / "shared_memory" / "traffic_optimization_sessions.jsonl"
    )

    if not shared_memory_path.exists():
        return json.dumps([])

    matching_sessions = []

    with shared_memory_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["client_id"] == client_id:
                matching_sessions.append(record)

    recent_sessions = matching_sessions[-max_sessions:]

    return json.dumps(recent_sessions, indent=2)
