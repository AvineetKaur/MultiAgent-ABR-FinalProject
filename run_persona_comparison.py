

import json
from pathlib import Path

import src.constants as constants

PERSONA_COMPARISON_OUTPUT = "output/persona_comparison"
constants.AGENTS_OUTPUT = PERSONA_COMPARISON_OUTPUT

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
    AGENTS_OUTPUT,
    build_clients,
    backup_client_files,
    restore_client_files,
    write_recommendation_unvalidated,
)

TARGET_CLIENT_ID = "client_3"
PERSONAS = ["energy_focused", "qoe_focused", "balanced"]


def run_one_persona(persona: str, client_id: str) -> dict:

    print(
        f"\n{'=' * 70}\n"
        f"Calling Weight Advisor live -- persona={persona}, "
        f"client={client_id}\n{'=' * 70}"
    )

    crew = WeightAdvisorCrew(persona=persona).crew()
    result = crew.kickoff(inputs={"client_id": client_id})

    try:
        recommendation = json.loads(strip_markdown_json_fence(result.raw))
    except (json.JSONDecodeError, TypeError) as error:
        print(f"Could not parse {persona}'s output as JSON -- skipping.")
        print("Raw output:", result.raw)
        return {"persona": persona, "client_id": client_id, "error": str(error)}

    shape_error = validate_recommendation_shape(recommendation)
    if shape_error:
        print(f"{persona}'s output failed shape validation: {shape_error}")
        print("Raw output:", result.raw)
        return {"persona": persona, "client_id": client_id, "error": shape_error}

    backup = backup_client_files(client_id)
    try:
        applied_contexts = write_recommendation_unvalidated(
            client_id, recommendation
        )

        config = MultiClientConfig(
            debug=False,
            apply_recommended_weights=True,
            live_llm_adaptation=False,
            run_type=f"persona_comparison__{persona}",
            clients=build_clients(),
        )
        runner = MultiClientEventDrivenRunner(config)
        combined_summary = runner.run()
        session_id = combined_summary["run_started_at"]

        registry_path = Path(AGENTS_OUTPUT) / "run_registry.jsonl"
        outcome = None
        with registry_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    record["session_id"] == session_id
                    and record["client_id"] == client_id
                ):
                    outcome = record["outcome"]

        return {
            "persona": persona,
            "client_id": client_id,
            "applied_contexts": sorted(applied_contexts),
            "recommendation": recommendation,
            "outcome": outcome,
            "session_id": session_id,
        }
    finally:
        restore_client_files(backup)
        print(f"Restored {client_id}'s recommendation files to their prior state.")


def print_comparison_table(results: list) -> None:

    print("\n" + "=" * 100)
    print(f"PERSONA COMPARISON -- client={TARGET_CLIENT_ID}")
    print("=" * 100)
    print(
        f"{'persona':<16}{'applied contexts':<26}{'total_qoe':>14}"
        f"{'energy':>10}{'stalls':>8}{'switches':>10}{'avg_quality':>13}"
    )
    print("-" * 100)

    for r in results:
        if r.get("error"):
            print(f"{r['persona']:<16}ERROR: {r['error']}")
            continue

        outcome = r["outcome"] or {}
        applied = ", ".join(r["applied_contexts"]) or "none (declined)"

        print(
            f"{r['persona']:<16}{applied:<26}"
            f"{outcome.get('total_qoe', float('nan')):>14,.1f}"
            f"{outcome.get('total_energy_penalty', float('nan')):>10.2f}"
            f"{outcome.get('stall_count', -1):>8}"
            f"{outcome.get('quality_switch_count', -1):>10}"
            f"{outcome.get('average_selected_quality', float('nan')):>13.2f}"
        )

    print("=" * 100)


def main() -> None:

    results = [
        run_one_persona(persona, TARGET_CLIENT_ID) for persona in PERSONAS
    ]

    print_comparison_table(results)

    output_path = Path(PERSONA_COMPARISON_OUTPUT) / "persona_comparison_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nFull results (including raw recommendations) saved to: {output_path}")


if __name__ == "__main__":
    main()
