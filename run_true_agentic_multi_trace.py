
import json
import sys
from dataclasses import replace
from pathlib import Path

import src.constants as constants

if len(sys.argv) != 2:
    print("Usage: python3 run_true_agentic_multi_trace.py <persona>")
    sys.exit(1)

PERSONA = sys.argv[1]

OUTPUT_ROOT = f"output/finaltestv3/{PERSONA}"
RUN_TYPE_LABEL = f"true_agentic_{PERSONA}_multi_trace"
constants.AGENTS_OUTPUT = OUTPUT_ROOT

from src.agentic.crew import WeightAdvisorCrew  # noqa: E402
from src.agentic.main import (  # noqa: E402
    strip_markdown_json_fence,
    validate_recommendation_shape,
)
from event_driven_runner import (  # noqa: E402
    MultiClientConfig,
    MultiClientEventDrivenRunner,
)
from probe_live_weight_advisor import (  # noqa: E402
    append_agent_selection_log_entries,
    build_clients,
    evaluate_against_guardrail,
    write_recommendation_unvalidated,
)

CLIENT_IDS = ["client_1", "client_2", "client_3"]
NUM_RUNS = 10


FINAL_TRACE_DIR = Path("dataset/final_test/bandwidth")


def traces_for_run(run_index: int) -> dict:
    """
    Returns {client_id: {"path": ..., "label": ...}}. run_index 0 uses
    test1_client*.csv, run_index 1 uses test2_client*.csv, etc, up to
    run_index 9 -> test10_client*.csv -- the same fixed files for every
    persona this script is run with.
    """
    test_number = run_index + 1
    result = {}
    for i, client_id in enumerate(CLIENT_IDS, start=1):
        path = FINAL_TRACE_DIR / f"test{test_number}_client{i}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found -- run generate_final_traces.py first "
                "to create the shared, fixed 30-file trace set."
            )
        result[client_id] = {
            "path": str(path),
            "label": f"test{test_number}_client{i}",
        }
    return result


def get_live_recommendation(client_id: str) -> dict:
    crew = WeightAdvisorCrew(persona=PERSONA).crew()
    result = crew.kickoff(inputs={"client_id": client_id})

    try:
        recommendation = json.loads(strip_markdown_json_fence(result.raw))
    except (json.JSONDecodeError, TypeError) as error:
        print(f"  {client_id}: could not parse JSON -- {error}. Raw: {result.raw}")
        return None

    shape_error = validate_recommendation_shape(recommendation)
    if shape_error:
        print(f"  {client_id}: shape validation failed -- {shape_error}")
        return None

    return recommendation


BASELINE_RUN_TYPE_LABEL = f"baseline_{PERSONA}_seed_run"


def build_config_for_run(run_index: int) -> MultiClientConfig:
    base_clients = build_clients()
    trace_by_client_id = traces_for_run(run_index)

    new_clients = []
    for client in base_clients:
        trace_info = trace_by_client_id[client.client_id]
        new_clients.append(
            replace(
                client,
                bandwidth_file=trace_info["path"],
                bandwidth_dataset_label=trace_info["label"],
            )
        )

    is_baseline_seed_run = run_index == 0

    return MultiClientConfig(
        debug=False,
        apply_recommended_weights=not is_baseline_seed_run,
        live_llm_adaptation=False,
        run_type=(
            BASELINE_RUN_TYPE_LABEL if is_baseline_seed_run else RUN_TYPE_LABEL
        ),
        clients=new_clients,
    )


def main() -> None:
    print(f"TRUE agentic multi-trace run -- persona={PERSONA}")
    print(f"Output root (isolated, self-contained -- no data copied in): {OUTPUT_ROOT}")
    print(
        f"Run 1 is a real baseline session (no LLM) to generate this "
        f"folder's own genuine evidence from scratch. Runs 2-10 are "
        f"true agentic ({(NUM_RUNS - 1) * len(CLIENT_IDS)} live LLM "
        f"calls total).\n"
    )

    all_recommendations = []

    for run_index in range(NUM_RUNS):
        is_baseline_seed_run = run_index == 0
        label = "BASELINE (seed)" if is_baseline_seed_run else "TRUE AGENTIC"
        print(f"\n{'=' * 70}\nRun {run_index + 1} of {NUM_RUNS} -- {label}\n{'=' * 70}")

        run_recommendations = {}
        applied_by_client = {}
        verdicts_by_client = {}

        if not is_baseline_seed_run:
            for client_id in CLIENT_IDS:
                print(f"\nCalling Weight Advisor live -- client={client_id}")
                recommendation = get_live_recommendation(client_id)
                if recommendation is None:
                    print(f"  {client_id}: skipping this run's application (invalid response).")
                    continue
                # Verdicts computed BEFORE writing this run's recommendation,
                # so "distinct weight-sets on record" reflects real history
                # up to (not including) this run -- same timing as
                # probe_live_weight_advisor.py.
                verdicts_by_client[client_id] = evaluate_against_guardrail(
                    client_id, recommendation
                )
                applied = write_recommendation_unvalidated(client_id, recommendation)
                print(f"  {client_id}: applied contexts {sorted(applied)}")
                run_recommendations[client_id] = recommendation
                applied_by_client[client_id] = applied

        config = build_config_for_run(run_index)
        traces_used = {c.client_id: c.bandwidth_dataset_label for c in config.clients}
        print(f"\nRunning simulation -- traces: {traces_used}")
        runner = MultiClientEventDrivenRunner(config)
        combined_summary = runner.run()

        # Log this run's real, measured outcome against each client's
        # recommendation to shared_memory/agent_selection_log.jsonl -- the
        # permanent record. Without this, the file is never created (this
        # was the bug Ninja found: the script wrote recommendations and ran
        # the simulation, but never logged the pairing of recommendation +
        # real outcome anywhere).
        if run_recommendations:
            session_id = combined_summary["run_started_at"]
            registry_path = Path(OUTPUT_ROOT) / "run_registry.jsonl"
            outcome_by_client = {}
            with registry_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record["session_id"] == session_id:
                        outcome_by_client[record["client_id"]] = record["outcome"]

            for client_id, recommendation in run_recommendations.items():
                append_agent_selection_log_entries(
                    client_id,
                    session_id,
                    recommendation,
                    verdicts_by_client.get(client_id, {}),
                    outcome_by_client.get(client_id),
                    applied_by_client.get(client_id, set()),
                )
            print(
                f"\nLogged {len(run_recommendations)} client(s) to "
                f"{Path(OUTPUT_ROOT) / 'shared_memory' / 'agent_selection_log.jsonl'}"
            )

        all_recommendations.append(
            {
                "run_index": run_index,
                "is_baseline_seed_run": is_baseline_seed_run,
                "traces": traces_used,
                "recommendations": run_recommendations,
            }
        )

    output_path = Path(OUTPUT_ROOT) / "all_run_recommendations.json"
    output_path.write_text(json.dumps(all_recommendations, indent=2), encoding="utf-8")
    print(
        f"\nDone -- 1 baseline seed run + {NUM_RUNS - 1} true agentic runs "
        f"x {len(CLIENT_IDS)} clients = {NUM_RUNS * len(CLIENT_IDS)} total "
        f"sessions written to {OUTPUT_ROOT}/ "
        f"(run_type='{BASELINE_RUN_TYPE_LABEL}' for run 1, "
        f"'{RUN_TYPE_LABEL}' for runs 2-10)."
    )
    print(f"Per-run recommendations saved to: {output_path}")


if __name__ == "__main__":
    main()
