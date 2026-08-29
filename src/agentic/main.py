"""
main.py

Purpose:
--------
Entry point that runs the Weight Advisor crew for one client and saves
its recommended weights to disk.

Usage:
------
python -m src.agentic.main --client_id client_1
"""

import argparse
import datetime
import json
from pathlib import Path

from src.agentic.crew import WeightAdvisorCrew
from src.agentic.tools.segment_context_memory_tool import (
    get_recent_segment_decisions_by_context,
)
from src.constants import AGENTS_OUTPUT


AGENTIC_RUN_LOG_PATH = Path(AGENTS_OUTPUT) / "agentic_run_log.jsonl"


def append_agentic_run_log_entry(
    client_id: str,
    raw_response: str,
    recommendation,
    distinct_weight_set_counts,
    parse_error: str = None,
) -> None:
    """
    Append one line per Weight Advisor invocation to a permanent,
    append-only audit log. Unlike output/recommended_weights/
    <client_id>_<context>.json -- which is overwritten every time the
    advisor is rerun, keeping only the single latest recommendation --
    this file keeps every call ever made: the full raw model response
    (before any guardrail override), what got parsed out of it, and the
    distinct-weight-set counts the guardrail used that run.

    Logged BEFORE the guardrail loop in run_weight_advisor() mutates
    `recommendation` in place, so `parsed_recommendation` here reflects
    exactly what the model itself claimed -- including any context the
    guardrail went on to override -- rather than the already-overridden
    version that ends up on disk. Combined with
    `distinct_weight_set_counts`, that's enough to reconstruct, after
    the fact, exactly which contexts were overridden and why.

    Needed because recommendation variability across repeated live
    calls is itself something the thesis's methodology (Section 4.5,
    Validity) requires being able to inspect -- without this, rerunning
    the advisor for the same client silently destroys the evidence of
    what it said the previous time.
    """

    AGENTIC_RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "client_id": client_id,
        "raw_response": raw_response,
        "parsed_recommendation": recommendation,
        "distinct_weight_set_counts": distinct_weight_set_counts,
        "parse_error": parse_error,
    }

    with AGENTIC_RUN_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def strip_markdown_json_fence(text: str) -> str:
    """
    Local models often wrap JSON answers in a markdown code fence
    (```json ... ```) even when explicitly told to return raw JSON.
    Strip that fence off, if present, before parsing.
    """

    stripped = text.strip()

    if not stripped.startswith("```"):
        return stripped

    lines = stripped.split("\n")

    # Drop the opening fence line (``` or ```json).
    lines = lines[1:]

    # Drop the closing fence line, if present.
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


CONTEXTS = ("poor", "moderate", "good")


def validate_recommendation_shape(recommendation) -> str:
    """
    Check that a parsed model response actually has the shape a real
    recommendation needs: a dict, with at least one of "poor",
    "moderate", "good" as a top-level key. json.loads() succeeding only
    proves the text was valid JSON -- it says nothing about whether it
    was the RIGHT JSON.

    Found necessary on 2026-08-21 (test8, probe_live_weight_advisor.py,
    client_2 round 3): the model returned a syntactically valid JSON
    ARRAY of its own planned tool calls (a list of {"name": ...,
    "arguments": ...} dicts) instead of an actual recommendation. That
    parsed without error, so it slipped past the existing
    JSONDecodeError check entirely. Every downstream "context not in
    recommendation" check then silently treated every context as
    missing, and the probe quietly applied nothing and logged nothing
    -- no crash, no loud warning, just a wasted run that looked like it
    completed normally.

    Returns an empty string if the shape is valid. Returns a
    human-readable reason if it's not -- callers should treat a
    non-empty return exactly like a JSONDecodeError: log it via
    append_agentic_run_log_entry(parse_error=...) and stop, rather than
    silently continuing with something that isn't usable.
    """

    if not isinstance(recommendation, dict):
        return (
            f"Parsed JSON was a {type(recommendation).__name__}, not an "
            "object -- a real recommendation must be a JSON object with "
            "\"poor\"/\"moderate\"/\"good\" keys."
        )

    if not any(context in recommendation for context in CONTEXTS):
        return (
            "Parsed JSON was an object, but none of \"poor\", "
            "\"moderate\", \"good\" were present as top-level keys -- "
            f"got keys: {list(recommendation.keys())}"
        )

    return ""

# A context only has something to compare if at least two distinct
# weight-sets have actually been tried under it. This mirrors the
# "don't speculate without enough data" rule already given to the
# agent in tasks.yaml -- but enforced here in code, not just asked for
# in the prompt. The local model has already been observed ignoring
# this exact kind of instruction once before (see the guardrail
# violation noted during the first real Weight Advisor test run) and
# did it again for this per-context version, inventing changes for
# contexts with zero or one weight-set on record. A soft instruction
# clearly isn't reliable enough on its own for a 7B local model, so
# this makes the rule non-optional instead of trusting the model to
# police itself.
MIN_DISTINCT_WEIGHT_SETS_TO_COMPARE = 2


def count_distinct_weight_sets_per_context(
    client_id: str, max_segments: int = 200
) -> dict:
    """
    Independently recompute, from the same underlying shared-memory
    data the agent's third tool reads, how many distinct weight-sets
    have actually been tried under each network context. Used to check
    the agent's own "changed" claims against real evidence, rather than
    trusting them.
    """

    raw = get_recent_segment_decisions_by_context.func(
        client_id, max_segments
    )
    grouped_rows = json.loads(raw)

    counts = {}
    for row in grouped_rows:
        context = row["network_context"]
        counts[context] = counts.get(context, 0) + 1

    return counts


# The same seven fields the model is asked to recommend a value for.
# Kept as one shared tuple so the range-check below and the guardrail
# error messages always refer to exactly the same set of fields.
# agents.yaml / tasks.yaml (the actual LLM prompt text) were rewritten
# to match this same seven-field set, including the three buffer-scale
# fields, and to explicitly tell the model max_cached_segments is fixed
# and should never be recommended.
WEIGHT_FIELDS = (
    "switch_cost_weight",
    "stall_weight",
    "energy_weight",
    "marginal_utility_threshold",
    "low_buffer_scale_factor",
    "medium_buffer_scale_factor",
    "high_buffer_scale_factor",
)


def compute_observed_weight_ranges_per_context(
    client_id: str, max_segments: int = 200
) -> dict:
    """
    For each network context, compute the (min, max) actually observed
    for each of the five weight fields, across every distinct weight-set
    genuinely tried under that context -- read from the exact same
    grouped rows count_distinct_weight_sets_per_context() already uses,
    so this can never disagree with that count about what "the data"
    contains.

    This exists to catch a failure mode the distinct-weight-set-count
    guardrail does not: the local model can genuinely call all three
    tools, see real evidence, and still recommend a number that was
    never actually tried -- e.g. seeing energy_weight values of
    0.4/1.0/1.5/2.5 on record and then recommending 3.0. Counting
    "enough distinct weight-sets exist" does not catch this, because it
    only checks that comparison was *possible*, not that the model's
    answer came *from* that comparison. Returns
    {context: {field_name: (min, max)}}.
    """

    raw = get_recent_segment_decisions_by_context.func(
        client_id, max_segments
    )
    grouped_rows = json.loads(raw)

    ranges: dict = {}

    for row in grouped_rows:
        context = row["network_context"]
        context_ranges = ranges.setdefault(context, {})

        # weights_used is a nested object (see
        # segment_context_memory_tool.py) -- kept structurally separate
        # from the outcome numbers (QoE/energy) on purpose, so read
        # from there rather than from the row's own top level.
        weights_used = row.get("weights_used", {})

        for field_name in WEIGHT_FIELDS:
            value = weights_used.get(field_name)
            if value is None:
                continue

            if field_name not in context_ranges:
                context_ranges[field_name] = [value, value]
            else:
                current_min, current_max = context_ranges[field_name]
                context_ranges[field_name] = [
                    min(current_min, value),
                    max(current_max, value),
                ]

    return ranges


def _clear_stale_recommendation_file(
    output_dir: Path, client_id: str, context: str
) -> None:
    """
    Delete a previously-written recommendation file for this
    client/context, if one exists, when the guardrail blocks a NEW
    recommendation for it. Without this, a file written under an
    earlier, more lenient state (e.g. bypass_guardrail=True) would sit
    on disk indefinitely and keep getting loaded by VirtualClient even
    after the guardrail starts correctly rejecting everything proposed
    for it going forward -- exactly the contamination found in test7
    on 2026-08-20: session 20260820_142243 silently reused
    catastrophic bypass-era weights because the guardrail declined to
    write new ones, but the old unsafe file was still sitting there.

    Deleting it instead makes "guardrail blocked" behave exactly like
    "no recommendation yet". VirtualClient.load_recommended_weights()
    and maybe_adapt_weights_from_context() already treat a missing
    file as a normal, safe no-op that leaves the hardcoded defaults in
    place (see their own docstrings in virtual_client.py) -- so this
    reuses existing, already-tested behavior rather than needing any
    change on the VirtualClient side.

    Also clears the plain <client_id>.json default file when the
    context being cleared is "moderate", since that file is always a
    copy of the "moderate" recommendation (see where it's written,
    further down in run_weight_advisor()) -- an unsafe "moderate"
    file shouldn't keep being used as the session-start default either.
    """

    context_path = output_dir / f"{client_id}_{context}.json"
    if context_path.exists():
        context_path.unlink()
        print(f"Guardrail: removed stale recommendation file {context_path}")

    if context == "moderate":
        default_path = output_dir / f"{client_id}.json"
        if default_path.exists():
            default_path.unlink()
            print(
                "Guardrail: removed stale default recommendation file "
                f"{default_path}"
            )


def run_weight_advisor(
    client_id: str, bypass_guardrail: bool = True
) -> dict:
    """
    bypass_guardrail defaults to True again as of 2026-08-21, by
    Ninja's explicit decision. Context: output/test8 is a brand-new,
    intentionally clean tree (started after test7's guardrail-observed
    ranges and bandwidth-dataset tracking were both found to be
    contaminated). A fresh tree means the same bootstrapping problem
    from test7 is back too -- the guardrail below refuses to write ANY
    recommendation until at least 2 distinct weight-sets are on record
    for a context, and test8 starts with none. Rather than run the
    seeding scripts (seed_weight_variation_runs.py,
    seed_extended_weight_variation_runs.py) first, Ninja chose to
    bypass validation again and test recommendations directly.

    This did NOT go well the last two times it was tried in test7
    (sessions 20260820_012254 and 20260820_141023): both collapsed
    every client to total_qoe -78.11%, frozen at the lowest quality
    tier for the whole session, because the unvalidated weights made
    every quality upgrade score below the switch threshold -- exactly
    the failure mode this guardrail exists to catch. Bypassing again
    carries the same real risk of the same outcome; nothing about the
    guardrail's logic has changed, only the decision to skip it.

    Every recommendation written while bypassed still gets an explicit
    note in its own reasoning field saying so, so it's never silently
    indistinguishable from a real, validated recommendation. Pass
    bypass_guardrail=False explicitly at a call site (or flip this
    default back) once test8 has real seeded weight-set variety and
    validation should resume.
    """

    crew = WeightAdvisorCrew().crew()
    result = crew.kickoff(inputs={"client_id": client_id})

    try:
        recommendation = json.loads(
            strip_markdown_json_fence(result.raw)
        )
    except (json.JSONDecodeError, TypeError) as error:
        print("Warning: could not parse the agent's output as JSON.")
        print("Raw output:")
        print(result.raw)
        append_agentic_run_log_entry(
            client_id=client_id,
            raw_response=result.raw,
            recommendation=None,
            distinct_weight_set_counts=None,
            parse_error=str(error),
        )
        raise

    shape_error = validate_recommendation_shape(recommendation)
    if shape_error:
        print(
            "Warning: agent output was valid JSON but not a usable "
            "recommendation."
        )
        print(f"Reason: {shape_error}")
        print("Raw output:")
        print(result.raw)
        append_agentic_run_log_entry(
            client_id=client_id,
            raw_response=result.raw,
            recommendation=None,
            distinct_weight_set_counts=None,
            parse_error=shape_error,
        )
        raise ValueError(shape_error)

    missing_contexts = [
        context for context in CONTEXTS if context not in recommendation
    ]
    if missing_contexts:
        print(
            "Warning: agent output is missing recommendations for: "
            f"{missing_contexts}. Writing only what was returned."
        )

    distinct_weight_set_counts = count_distinct_weight_sets_per_context(
        client_id
    )
    observed_weight_ranges = compute_observed_weight_ranges_per_context(
        client_id
    )

    # Logged here, before the guardrail loop below mutates
    # `recommendation` in place -- see append_agentic_run_log_entry()'s
    # own docstring for why this ordering matters.
    append_agentic_run_log_entry(
        client_id=client_id,
        raw_response=result.raw,
        recommendation=recommendation,
        distinct_weight_set_counts=distinct_weight_set_counts,
    )

    output_dir = Path(AGENTS_OUTPUT) / "recommended_weights"
    output_dir.mkdir(parents=True, exist_ok=True)

    written_contexts = set()

    for context in CONTEXTS:
        if context not in recommendation:
            continue

        context_row_count = distinct_weight_set_counts.get(context, 0)

        if (
            not bypass_guardrail
            and context_row_count < MIN_DISTINCT_WEIGHT_SETS_TO_COMPARE
        ):
            model_claimed_changed = recommendation[context].get("changed")

            recommendation[context]["changed"] = False
            recommendation[context]["reasoning"] = (
                "Overridden by a deterministic guardrail in main.py: "
                f"only {context_row_count} distinct weight-set(s) on "
                f"record for the '{context}' context (need at least "
                f"{MIN_DISTINCT_WEIGHT_SETS_TO_COMPARE} to actually "
                "compare). No recommendation file was written for this "
                "context, so any existing one is left unchanged. "
                + (
                    "The model itself had claimed changed=true here "
                    "with invented numbers -- exactly the kind of "
                    "unsupported speculation this guardrail exists to "
                    "catch."
                    if model_claimed_changed
                    else "The model correctly avoided recommending a "
                    "change here."
                )
            )

            print(
                f"Guardrail: skipped writing '{context}' for "
                f"{client_id} -- only {context_row_count} weight-set(s) "
                "on record, not enough to compare."
            )
            _clear_stale_recommendation_file(output_dir, client_id, context)
            continue

        # Second guardrail check: even with enough weight-sets to
        # compare, the model can still recommend a number that was
        # never actually tried (e.g. energy_weight=3.0 when only
        # 0.4-2.5 has ever been tried for this context). The first
        # check above only confirms comparison was *possible* -- this
        # one confirms the answer actually came *from* that comparison.
        context_ranges = observed_weight_ranges.get(context, {})
        out_of_range_fields = []

        for field_name in WEIGHT_FIELDS:
            recommended_value = recommendation[context].get(field_name)
            if recommended_value is None:
                continue

            field_range = context_ranges.get(field_name)
            if field_range is None:
                continue

            observed_min, observed_max = field_range
            if (
                recommended_value < observed_min
                or recommended_value > observed_max
            ):
                out_of_range_fields.append(
                    (field_name, recommended_value, observed_min, observed_max)
                )

        if not bypass_guardrail and out_of_range_fields:
            model_claimed_changed = recommendation[context].get("changed")

            details = "; ".join(
                f"{field_name}={value} (observed range for this "
                f"context: {observed_min}-{observed_max})"
                for field_name, value, observed_min, observed_max
                in out_of_range_fields
            )

            recommendation[context]["changed"] = False
            recommendation[context]["reasoning"] = (
                "Overridden by a deterministic guardrail in main.py: "
                f"recommended value(s) for the '{context}' context fall "
                f"outside anything actually tested -- {details}. No "
                "recommendation file was written for this context, so "
                "any existing one is left unchanged. "
                + (
                    "The model itself had claimed changed=true here "
                    "with values never actually tried -- exactly the "
                    "kind of ungrounded speculation this guardrail "
                    "exists to catch."
                    if model_claimed_changed
                    else "The model correctly avoided recommending a "
                    "change here, but still returned out-of-range "
                    "numbers alongside that."
                )
            )

            print(
                f"Guardrail: skipped writing '{context}' for "
                f"{client_id} -- recommended value(s) outside observed "
                f"range: {details}"
            )
            _clear_stale_recommendation_file(output_dir, client_id, context)
            continue

        if bypass_guardrail:
            recommendation[context]["reasoning"] = (
                "[GUARDRAIL BYPASSED -- exploratory run, per Ninja's "
                "request 2026-08-20: run_weight_advisor() was called "
                "with bypass_guardrail=True, so the distinct-weight-set "
                "and out-of-range checks above were skipped for this "
                "context. This recommendation was written to disk "
                "WITHOUT being validated against real prior history -- "
                f"treat it as untested. (context_row_count="
                f"{context_row_count}, out_of_range_fields="
                f"{[f[0] for f in out_of_range_fields]}) Original model "
                "reasoning: "
                + recommendation[context].get("reasoning", "")
            )

        context_path = output_dir / f"{client_id}_{context}.json"

        with context_path.open("w", encoding="utf-8") as f:
            json.dump(recommendation[context], f, indent=2)

        written_contexts.add(context)

    # Also write the plain <client_id>.json VirtualClient.
    # load_recommended_weights() reads once at session start, before
    # any network context has been observed yet -- "moderate" is used
    # as the stand-in default for that brief unknown-context window,
    # since it's the middle-ground context and the least likely of the
    # three to be badly wrong before the real context is known. This is
    # a deliberate default, not a guess -- flag to Avineet if a
    # different fallback is preferred. Only written if "moderate" itself
    # actually passed the guardrail above -- an unsupported "moderate"
    # recommendation shouldn't become the session-start default either.
    if "moderate" in written_contexts:
        default_path = output_dir / f"{client_id}.json"

        with default_path.open("w", encoding="utf-8") as f:
            json.dump(recommendation["moderate"], f, indent=2)

    return recommendation


def main():
    parser = argparse.ArgumentParser(
        description="Run the Weight Advisor crew for one client."
    )
    parser.add_argument(
        "--client_id",
        required=True,
        help="Client ID to fetch shared-memory sessions for, e.g. client_1",
    )
    args = parser.parse_args()

    recommendation = run_weight_advisor(args.client_id)

    print(f"\nRecommendation for {args.client_id}:")
    print(json.dumps(recommendation, indent=2))


if __name__ == "__main__":
    main()
