


import argparse
import datetime
import json
from pathlib import Path

from event_driven_runner import (
    ClientConfig,
    MultiClientConfig,
    MultiClientEventDrivenRunner,
)
from src.agentic.crew import WeightAdvisorCrew
from src.agentic.main import (
    CONTEXTS,
    WEIGHT_FIELDS,
    append_agentic_run_log_entry,
    compute_observed_weight_ranges_per_context,
    count_distinct_weight_sets_per_context,
    strip_markdown_json_fence,
    validate_recommendation_shape,
)
from src.constants import AGENTS_OUTPUT

RECOMMENDED_WEIGHTS_DIR = Path(AGENTS_OUTPUT) / "recommended_weights"
AGENT_SELECTION_LOG_PATH = (
    Path(AGENTS_OUTPUT) / "shared_memory" / "agent_selection_log.jsonl"
)


def build_clients():
    return [
        # "Struggling" -- severe: 10 stalls, 2 switches, ~1.7 Mbps avg
        # in the smoke test. The clearest case for showing agentic
        # weights actually doing something a static config can't.
        ClientConfig(
            client_id="client_1", video_name="video_1_v2",
            bandwidth_file="dataset/bandwidth/5g_real_3_test3.csv",
            bandwidth_dataset_label="5g_real_3_test3_struggling",
            client_port=6000, virtual_client_id="virtual_client_1",
            virtual_client_port=7000,
        ),
        # "Struggling" -- moderate: 3 stalls, 5 switches (3 up, 2
        # down), ~5 Mbps avg. A less extreme struggling case.
        ClientConfig(
            client_id="client_2", video_name="video_2_v2",
            bandwidth_file="dataset/bandwidth/5g_real_2_test2.csv",
            bandwidth_dataset_label="5g_real_2_test2_struggling",
            client_port=6001, virtual_client_id="virtual_client_2",
            virtual_client_port=7001,
        ),
      
        ClientConfig(
            client_id="client_3", video_name="video_3_v2",
            bandwidth_file="dataset/bandwidth/5g_real_1.csv",
            bandwidth_dataset_label="5g_real_1_good",
            client_port=6002, virtual_client_id="virtual_client_3",
            virtual_client_port=7002,
        ),
    ]


def _paths_for_client(client_id):
    paths = [RECOMMENDED_WEIGHTS_DIR / f"{client_id}.json"]
    for context in CONTEXTS:
        paths.append(RECOMMENDED_WEIGHTS_DIR / f"{client_id}_{context}.json")
    return paths


def backup_client_files(client_id):
    backup = {}
    for path in _paths_for_client(client_id):
        backup[path] = path.read_text(encoding="utf-8") if path.exists() else None
    return backup


def restore_client_files(backup):
    for path, original_text in backup.items():
        if original_text is None:
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    path.write_text(
                        json.dumps({
                            "switch_cost_weight": None, "stall_weight": None,
                            "energy_weight": None,
                            "marginal_utility_threshold": None,
                            "max_cached_segments": None, "changed": False,
                            "reasoning": (
                                "Restored after probe_live_weight_advisor.py "
                                "-- no file existed before this probe and "
                                "deletion is blocked in this environment, so "
                                "this null placeholder stands in for \"no "
                                "file\", which VirtualClient treats "
                                "identically."
                            ),
                        }, indent=2),
                        encoding="utf-8",
                    )
        else:
            path.write_text(original_text, encoding="utf-8")


def evaluate_against_guardrail(client_id, recommendation):
    """
    Independently compute what the real guardrail (in
    src/agentic/main.py) would have decided for this recommendation,
    without enforcing it. Returns {context: {"count_ok": bool,
    "distinct_count": int, "out_of_range_fields": [...]}}.
    """

    distinct_weight_set_counts = count_distinct_weight_sets_per_context(
        client_id
    )
    observed_weight_ranges = compute_observed_weight_ranges_per_context(
        client_id
    )

    verdicts = {}

    for context in CONTEXTS:
        if context not in recommendation:
            continue

        distinct_count = distinct_weight_set_counts.get(context, 0)
        count_ok = distinct_count >= 2

        context_ranges = observed_weight_ranges.get(context, {})
        out_of_range_fields = []
        for field_name in WEIGHT_FIELDS:
            value = recommendation[context].get(field_name)
            if value is None:
                continue
            field_range = context_ranges.get(field_name)
            if field_range is None:
                continue
            observed_min, observed_max = field_range
            if value < observed_min or value > observed_max:
                out_of_range_fields.append(
                    (field_name, value, observed_min, observed_max)
                )

        verdicts[context] = {
            "count_ok": count_ok,
            "distinct_count": distinct_count,
            "out_of_range_fields": out_of_range_fields,
            "would_pass_guardrail": count_ok and not out_of_range_fields,
        }

    return verdicts


def write_recommendation_unvalidated(client_id, recommendation):
    """
    Write this recommendation to the real recommended_weights files so
    the upcoming simulation actually uses it -- UNLESS the model itself
    flagged a context with changed=false (its own "not enough data,
    don't change this" signal, e.g. reasoning="Insufficient data to
    compare weight-sets"). A changed=false context is skipped entirely:
    no file is written for it, so VirtualClient falls back to its
    hardcoded defaults for that context, exactly as if no
    recommendation existed at all.

    Added 2026-08-21, after test8 round 2 for client_2: the model
    correctly returned changed=false for all three contexts, but this
    function was previously force-setting changed=True and applying
    the numbers anyway, regardless of what the model actually said.
    That produced a real collapse (total_qoe -78%) from a
    recommendation the model itself had declined to make -- a bug in
    this harness, not evidence the model can't learn from its own
    track record. This probe still deliberately bypasses the
    deterministic guardrail's range/count checks (that's its whole
    purpose) -- this fix is a separate, narrower thing: respecting the
    model's OWN stated intent, not re-adding guardrail validation.

    Returns the set of contexts actually written (applied), so the
    caller can report accurately on what really happened instead of
    assuming every context in `recommendation` was applied.
    """

    RECOMMENDED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    applied_contexts = set()

    for context in CONTEXTS:
        if context not in recommendation:
            continue

        if not recommendation[context].get("changed"):
            continue

        record = {
            field: recommendation[context].get(field)
            for field in WEIGHT_FIELDS
        }
        record["changed"] = True
        record["reasoning"] = (
            "LIVE PROBE -- guardrail deliberately bypassed to test this "
            f"recommendation directly. Original model reasoning: "
            f"{recommendation[context].get('reasoning', '')}"
        )
        path = RECOMMENDED_WEIGHTS_DIR / f"{client_id}_{context}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        applied_contexts.add(context)

    if "moderate" in applied_contexts:
        record = {
            field: recommendation["moderate"].get(field)
            for field in WEIGHT_FIELDS
        }
        record["changed"] = True
        record["reasoning"] = (
            "LIVE PROBE -- session-start default mirrors the moderate-"
            "context probe value above."
        )
        path = RECOMMENDED_WEIGHTS_DIR / f"{client_id}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    return applied_contexts


def get_latest_baseline(client_id):
    """
    Read this client's most recent run_type="baseline" entry from
    AGENTS_OUTPUT's run_registry.jsonl, to compare the probe against.
    Returns None if no baseline exists yet for this client.
    """

    registry_path = Path(AGENTS_OUTPUT) / "run_registry.jsonl"
    if not registry_path.exists():
        return None

    latest = None
    with registry_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record["client_id"] == client_id
                and record["run_type"] == "baseline"
            ):
                latest = record

    return latest


def append_agent_selection_log_entries(
    client_id, session_id, recommendation, verdicts, probe_outcome,
    applied_contexts,
):
    """
    Append one line per network context the agent produced a
    recommendation for, to output/.../shared_memory/agent_selection_log.jsonl
    -- the permanent, queryable record of what the agent recommended and
    what actually happened when that recommendation was applied.
    Distinct from agentic_run_log.jsonl (which only records the raw call
    and the guardrail's data) because this file is the first place a
    real, measured *outcome* is attached to a recommendation at all.

    Deliberately agent-only: no baseline numbers are stored here (that
    comparison is still shown live in the printed report, and baseline
    values already have their own home in run_registry.jsonl) -- this
    file's job is to be a clean record of the agent's own
    recommendations and their real effect, nothing else.

    probe_outcome is session-level (the whole 3-client run, since all of
    this client's recommended contexts are applied together in one real
    session) -- not isolated per context, since a single session
    naturally passes through multiple network contexts. This is noted
    explicitly in every row so it's never mistaken for a
    context-isolated measurement.
    """

    AGENT_SELECTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with AGENT_SELECTION_LOG_PATH.open("a", encoding="utf-8") as f:
        for context in CONTEXTS:
            if context not in recommendation:
                continue

            entry = {
                "timestamp": datetime.datetime.now().isoformat(),
                "client_id": client_id,
                "session_id": session_id,
                "context": context,
                "recommended_weights": {
                    field: recommendation[context].get(field)
                    for field in WEIGHT_FIELDS
                },
                "model_reasoning": recommendation[context].get("reasoning"),
                "guardrail_verdict": verdicts.get(context),
                "applied": context in applied_contexts,
                "probe_outcome": (
                    probe_outcome if context in applied_contexts else None
                ),
                "outcome_scope": (
                    "session-level -- this client's whole run with all "
                    "APPLIED contexts (see 'applied' above) run together, "
                    "not this context in isolation. probe_outcome is null "
                    "when 'applied' is false -- the model itself said "
                    "changed=false for this context, so it was never "
                    "written or run; whatever real outcome exists this "
                    "session belongs to a different, applied context, not "
                    "this one."
                ),
            }
            f.write(json.dumps(entry) + "\n")


def print_report(
    client_id, recommendation, verdicts, probe_outcome, baseline_entry,
    applied_contexts,
):
    print()
    print("=" * 70)
    print(f"LIVE PROBE REPORT -- {client_id}")
    print("=" * 70)

    for context in CONTEXTS:
        if context not in recommendation:
            continue
        verdict = verdicts.get(context, {})
        was_applied = context in applied_contexts
        print(f"\n[{context}]")
        print(f"  Model said: {recommendation[context]}")
        if was_applied:
            print("  APPLIED -- model said changed=true, weights were written and run.")
        else:
            print(
                "  NOT APPLIED -- model said changed=false (its own "
                "\"not enough data\" signal), so this context's file was "
                "never written and the real simulation used defaults for "
                "it instead."
            )
        if verdict:
            status = "WOULD PASS" if verdict["would_pass_guardrail"] else "WOULD BE REJECTED"
            print(f"  Guardrail verdict (informational only): {status}")
            print(f"    distinct weight-sets on record: {verdict['distinct_count']}")
            if verdict["out_of_range_fields"]:
                for field_name, value, lo, hi in verdict["out_of_range_fields"]:
                    print(f"    OUT OF RANGE: {field_name}={value} (observed {lo}-{hi})")

    if not applied_contexts:
        print(
            "\nNo context was applied this probe -- the model declined "
            "(changed=false) for every context it answered. The "
            "simulation below ran entirely on hardcoded defaults, so "
            "comparing it against baseline is expected to show no "
            "difference; that is correct behavior, not a bug."
        )

    print("\n--- Measured effect (applied, ignoring the guardrail) ---")
    if baseline_entry is None:
        print("  No baseline on record for this client -- cannot compare.")
    else:
        b = baseline_entry["outcome"]
        o = probe_outcome
        print(f"  {'metric':22s} {'baseline':>16s} {'probe (live rec)':>18s}")
        for label, key in (
            ("Total QoE", "total_qoe"),
            ("Total Energy Penalty", "total_energy_penalty"),
            ("Stall Count", "stall_count"),
            ("Quality Switches", "quality_switch_count"),
            ("Deadline Misses", "deadline_miss_count"),
        ):
            print(f"  {label:22s} {b[key]:>16,.3f} {o[key]:>18,.3f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Call the Weight Advisor live for one client, apply its "
            "recommendation immediately (bypassing the guardrail), run "
            "the real simulation, and report the measured effect "
            "against that client's baseline."
        )
    )
    parser.add_argument("--client_id", required=True)
    args = parser.parse_args()
    client_id = args.client_id

    print(f"Calling the Weight Advisor live for {client_id} ...")
    crew = WeightAdvisorCrew().crew()
    result = crew.kickoff(inputs={"client_id": client_id})

    try:
        recommendation = json.loads(strip_markdown_json_fence(result.raw))
    except (json.JSONDecodeError, TypeError) as error:
        print("Could not parse the agent's output as JSON -- aborting probe.")
        print("Raw output:")
        print(result.raw)
        append_agentic_run_log_entry(
            client_id=client_id, raw_response=result.raw,
            recommendation=None, distinct_weight_set_counts=None,
            parse_error=str(error),
        )
        return

    shape_error = validate_recommendation_shape(recommendation)
    if shape_error:
        print(
            "Agent output was valid JSON but not a usable recommendation "
            "-- aborting probe."
        )
        print(f"Reason: {shape_error}")
        print("Raw output:")
        print(result.raw)
        append_agentic_run_log_entry(
            client_id=client_id, raw_response=result.raw,
            recommendation=None, distinct_weight_set_counts=None,
            parse_error=shape_error,
        )
        return

    distinct_weight_set_counts = count_distinct_weight_sets_per_context(client_id)
    append_agentic_run_log_entry(
        client_id=client_id, raw_response=result.raw,
        recommendation=recommendation,
        distinct_weight_set_counts=distinct_weight_set_counts,
    )

    verdicts = evaluate_against_guardrail(client_id, recommendation)
    baseline_entry = get_latest_baseline(client_id)

    backup = backup_client_files(client_id)
    try:
        applied_contexts = write_recommendation_unvalidated(
            client_id, recommendation
        )

        config = MultiClientConfig(
            debug=False,
            apply_recommended_weights=True,
            live_llm_adaptation=False,
            run_type=f"live_probe_unvalidated__{client_id}",
            clients=build_clients(),
        )
        runner = MultiClientEventDrivenRunner(config)
        combined_summary = runner.run()
        session_id = combined_summary["run_started_at"]

        registry_path = Path(AGENTS_OUTPUT) / "run_registry.jsonl"
        probe_outcome = None
        with registry_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record["session_id"] == session_id
                    and record["client_id"] == client_id
                ):
                    probe_outcome = record["outcome"]

        append_agent_selection_log_entries(
            client_id, session_id, recommendation, verdicts, probe_outcome,
            applied_contexts,
        )
        print_report(
            client_id, recommendation, verdicts, probe_outcome,
            baseline_entry, applied_contexts,
        )
        print(f"\nProbe session_id: {session_id} (run_type=live_probe_unvalidated__{client_id})")
        print(f"Logged to: {AGENT_SELECTION_LOG_PATH}")
    finally:
        restore_client_files(backup)
        print(f"Restored {client_id}'s recommendation files to their prior state.")


if __name__ == "__main__":
    main()
