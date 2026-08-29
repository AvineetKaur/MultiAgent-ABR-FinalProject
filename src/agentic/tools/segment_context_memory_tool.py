"""
segment_context_memory_tool.py

Purpose:
--------
A CrewAI tool that lets the Weight Advisor agent read per-segment
shared-memory records (output/shared_memory/segment_decisions.jsonl) and
see, for one client, how different weight-sets have actually performed
under different network contexts (poor / moderate / good throughput).

This is what makes context-dependent recommendations possible: the two
older tools (get_recent_sessions, get_recent_quality_control_sessions)
only ever show one row per whole session, so the agent could never see
anything finer-grained than "this session, overall, went fine." This
tool instead groups by (network_context, weight-set actually used), so
the agent can compare, e.g., "under poor conditions, weight-set A was
used for 12 segments and averaged this QoE; weight-set B was used for 8
segments and averaged that QoE" -- the actual comparison needed to
recommend a *different* weight-set per context, rather than one flat
recommendation for the whole client.

Deliberately returns pre-aggregated summaries, not raw per-segment rows
-- the local LLM this project uses has already shown it does better with
compact, already-summarized numbers than with large raw JSON payloads to
parse itself.
"""

import json
from pathlib import Path

from crewai.tools import tool

from src.constants import AGENTS_OUTPUT


@tool("Read Recent Segment Decisions By Context")
def get_recent_segment_decisions_by_context(
    client_id: str, max_segments: int = 200
) -> str:
    """
    Read the most recent per-segment shared-memory records for one
    client and summarize them grouped by (network_context, weight-set
    used). Each summary row reports how many segments used that exact
    weight-set under that context, and the resulting average QoE
    contribution, average energy penalty, and deadline-miss rate.

    network_context is one of "poor", "moderate", or "good" (based on
    throughput at decision time). Segments with an unknown context
    (e.g. the very first decision of a session, before any throughput
    estimate exists) are excluded, since there's no context to compare
    them against.

    Use this to recommend DIFFERENT weights for different contexts,
    instead of one flat recommendation -- compare rows with the same
    network_context but different weight-sets to see which one actually
    performed better under that specific condition. Returns an empty
    list if no per-segment records exist yet for this client.
    """

    shared_memory_path = (
        Path(AGENTS_OUTPUT) / "shared_memory" / "segment_decisions.jsonl"
    )

    if not shared_memory_path.exists():
        return json.dumps([])

    matching_segments = []

    with shared_memory_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["client_id"] == client_id:
                matching_segments.append(record)

    recent_segments = matching_segments[-max_segments:]

    weight_fields = (
        "switch_cost_weight",
        "stall_weight",
        "energy_weight",
        "marginal_utility_threshold",
        "low_buffer_scale_factor",
        "medium_buffer_scale_factor",
        "high_buffer_scale_factor",
    )

    groups = {}

    for record in recent_segments:
        network_context = record.get("network_context")

        if network_context is None:
            continue

        group_key = (network_context,) + tuple(
            record.get(field_name) for field_name in weight_fields
        )

        if group_key not in groups:
            groups[group_key] = {
                "segment_count": 0,
                "qoe_contribution_sum": 0.0,
                "energy_penalty_sum": 0.0,
                "deadline_missed_count": 0,
            }

        bucket = groups[group_key]
        bucket["segment_count"] += 1
        bucket["qoe_contribution_sum"] += record["qoe_contribution"]
        bucket["energy_penalty_sum"] += record["energy_penalty"]
        bucket["deadline_missed_count"] += int(
            bool(record["deadline_missed"])
        )

    summary = []

    for group_key, bucket in groups.items():
        network_context = group_key[0]
        weight_values = group_key[1:]
        segment_count = bucket["segment_count"]

        # Deliberately nested into two separate objects, not one flat
        # dict. "weights_used" holds the 7 small numbers (always
        # roughly 0.05-10) that this tool exists to help recommend new
        # values for. "outcome" holds measurements on a completely
        # different, unrelated numeric scale (QoE/energy can be in the
        # hundreds or thousands). Flattening these together into one
        # object previously let the small local LLM confuse the two
        # scales -- e.g. proposing stall_weight=300 after reading an
        # average_qoe_contribution of 350.0 sitting right next to it in
        # the same row. Keeping them structurally separate removes that
        # ambiguity instead of relying on the model to infer it from
        # field names alone.
        summary_row = {
            "network_context": network_context,
            "segment_count": segment_count,
            "weights_used": dict(zip(weight_fields, weight_values)),
            "outcome": {
                "average_qoe_contribution": (
                    bucket["qoe_contribution_sum"] / segment_count
                ),
                "average_energy_penalty": (
                    bucket["energy_penalty_sum"] / segment_count
                ),
                "deadline_miss_rate": (
                    bucket["deadline_missed_count"] / segment_count
                ),
            },
        }

        summary.append(summary_row)

    summary.sort(
        key=lambda row: (row["network_context"], -row["segment_count"])
    )

    return json.dumps(summary, indent=2)
