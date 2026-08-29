"""
quality_control_memory_tool.py

Purpose:
--------
A CrewAI tool that lets the Weight Advisor agent read recent session
records from the Quality Control (caching/prefetch) shared-memory log.
"""

import json
from pathlib import Path

from crewai.tools import tool

from src.constants import AGENTS_OUTPUT


@tool("Read Recent Quality Control Sessions")
def get_recent_quality_control_sessions(
    client_id: str, max_sessions: int = 10
) -> str:
    """
    Read the most recent Quality Control (caching/prefetch)
    shared-memory session records for one client, most recent first.
    Each record includes max_cached_segments (the cache-capacity knob,
    fixed for this simulation -- not something the Weight Advisor
    recommends a value for), cache_hits, cache_misses, cache_hit_ratio,
    prefetch_requests_issued, and cache_full_stop_count. Returns an
    empty list if no sessions have been recorded yet for this client.
    """

    shared_memory_path = (
        Path(AGENTS_OUTPUT) / "shared_memory" / "quality_control_sessions.jsonl"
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
