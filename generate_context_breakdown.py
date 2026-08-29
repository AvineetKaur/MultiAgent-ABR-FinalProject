"""
generate_context_breakdown.py

Breaks the finaltestv3 results down by network context (poor/moderate/
good) instead of only ever looking at whole-session totals. A session's
shuffled trace passes through all three contexts, so a session-level
total (what every other report in this project uses) can hide a policy
that helps one context while quietly hurting another.

Works at SEGMENT granularity, reading segment_decisions.jsonl directly
(not run_registry.jsonl), since network_context is a per-segment
classification, not a per-session one. Two metrics are genuinely
per-segment and get box plots: qoe_contribution and the selected
quality tier. Stalls and switches are discrete events, not continuous
values, so they are reported as a rate (% of segments in that context
where a new stall / a quality switch occurred) in a table instead of a
box plot.

Usage:
    python3 generate_context_breakdown.py
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    PageBreak,
)

TRIAL_FOLDER = "finaltestv3"
PERSONAS = ["energy_focused", "qoe_focused", "balanced"]
PERSONA_LABELS = {
    "energy_focused": "Energy-Focused",
    "qoe_focused": "QoE-Focused",
    "balanced": "Balanced",
}
GROUP_ORDER = ["Baseline", "Energy-Focused", "QoE-Focused", "Balanced"]
GROUP_COLORS = {
    "Baseline": "#c9c9c9",
    "Energy-Focused": "#f4b183",
    "QoE-Focused": "#a9d18e",
    "Balanced": "#9dc3e6",
}
CONTEXTS = ["poor", "moderate", "good"]

CHART_DIR = Path("report_charts") / TRIAL_FOLDER / "context_breakdown"
CHART_DIR.mkdir(parents=True, exist_ok=True)


def quality_tier(selected_quality):
    return int(selected_quality.replace("QualityRate", ""))


def load_segments(persona):
    path = Path(f"output/{TRIAL_FOLDER}/{persona}/shared_memory/segment_decisions.jsonl")
    recs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def split_baseline_agentic_deduped(recs):
    """Same dedup rule as the other finaltestv3 reports: crash-restarts
    can leave more than one baseline session per client -- keep only
    the most recent."""
    baseline = [r for r in recs if r["run_type"].startswith("baseline")]
    agentic = [r for r in recs if r["run_type"].startswith("true_agentic")]

    latest_session_by_client = {}
    for r in baseline:
        cid = r["client_id"]
        if cid not in latest_session_by_client or r["session_id"] > latest_session_by_client[cid]:
            latest_session_by_client[cid] = r["session_id"]
    baseline = [r for r in baseline if r["session_id"] == latest_session_by_client[r["client_id"]]]

    return baseline, agentic


def enrich_with_per_segment_events(recs):
    """
    stall_count and total_rebuffer_time_sec are cumulative running
    totals within a session (verified directly against the raw data).
    There is no explicit 'switch' field. Both a stall event and a
    quality switch are therefore derived by comparing each segment to
    the previous segment for the same (session_id, client_id), sorted
    by segment_id -- a rise in the cumulative stall count, or a change
    in selected_bitrate_kbps, marks that segment as the one the event
    happened on.
    """
    by_session_client = defaultdict(list)
    for r in recs:
        by_session_client[(r["session_id"], r["client_id"])].append(r)

    enriched = []
    for _, group in by_session_client.items():
        group.sort(key=lambda r: r["segment_id"])
        prev_bitrate = None
        prev_stall_count = None
        for r in group:
            switched = prev_bitrate is not None and r["selected_bitrate_kbps"] != prev_bitrate
            stalled = prev_stall_count is not None and r["stall_count"] > prev_stall_count
            enriched.append({
                **r,
                "switched": switched,
                "stalled": stalled,
                "quality_tier": quality_tier(r["selected_quality"]),
            })
            prev_bitrate = r["selected_bitrate_kbps"]
            prev_stall_count = r["stall_count"]
    return enriched


def load_all_groups():
    all_baseline = []
    persona_agentic = {}
    for p in PERSONAS:
        recs = load_segments(p)
        baseline, agentic = split_baseline_agentic_deduped(recs)
        all_baseline.extend(enrich_with_per_segment_events(baseline))
        persona_agentic[p] = enrich_with_per_segment_events(agentic)

    groups = {"Baseline": all_baseline}
    groups.update({PERSONA_LABELS[p]: persona_agentic[p] for p in PERSONAS})
    return groups


def context_subset(records, context):
    return [r for r in records if r["network_context"] == context]


def make_context_boxplot(groups, metric_key, title, unit, dest_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    any_data = False
    for ax, context in zip(axes, CONTEXTS):
        data = []
        labels = []
        colors_list = []
        for group_name in GROUP_ORDER:
            subset = context_subset(groups[group_name], context)
            vals = [r[metric_key] for r in subset]
            if vals:
                any_data = True
            data.append(vals if vals else [0])
            labels.append(f"{group_name}\n(n={len(vals)})")
            colors_list.append(GROUP_COLORS[group_name])
        box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
        for patch, c in zip(box["boxes"], colors_list):
            patch.set_facecolor(c)
        ax.set_title(context.capitalize())
        ax.tick_params(axis="x", labelsize=7, rotation=20)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel(unit if unit else title)
    fig.suptitle(f"{title}, by network context")
    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)
    return any_data


def build_rate_table(groups):
    """
    Stall rate and switch rate (% of segments in that context where the
    event occurred) plus mean energy penalty and segment count, per
    context per group -- the discrete-event counterpart to the box
    plots above.
    """
    header = ["Context", "Group", "n segments", "Stall rate (%)",
              "Switch rate (%)", "Mean energy penalty"]
    rows = [header]
    for context in CONTEXTS:
        for group_name in GROUP_ORDER:
            subset = context_subset(groups[group_name], context)
            n = len(subset)
            if n == 0:
                rows.append([context.capitalize(), group_name, "0", "--", "--", "--"])
                continue
            stall_rate = 100.0 * sum(r["stalled"] for r in subset) / n
            switch_rate = 100.0 * sum(r["switched"] for r in subset) / n
            mean_energy = sum(r["energy_penalty"] for r in subset) / n
            rows.append([
                context.capitalize(), group_name, str(n),
                f"{stall_rate:.2f}", f"{switch_rate:.2f}", f"{mean_energy:.3f}",
            ])
    return rows


def build_pdf(groups, rate_rows):
    pdf_path = Path("context_breakdown_finaltestv3_report.pdf")
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=17)
    body = styles["BodyText"]
    body.fontSize = 10
    story = []

    story.append(Paragraph("Results by Network Context -- finaltestv3", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Every other finaltestv3 report treats a session as one data "
        "point, summed or averaged across the whole session even though "
        "each session's shuffled trace passes through poor, moderate and "
        "good conditions in turn. This report instead works at the "
        "individual-segment level, using each segment's own recorded "
        "network_context, so a policy that helps a struggling network "
        "while quietly hurting a comfortable one cannot hide inside a "
        "single whole-session average.",
        body,
    ))
    story.append(Spacer(1, 8))

    n_poor = sum(len(context_subset(g, "poor")) for g in groups.values())
    n_moderate = sum(len(context_subset(g, "moderate")) for g in groups.values())
    n_good = sum(len(context_subset(g, "good")) for g in groups.values())
    story.append(Paragraph(
        f"<b>Caveat:</b> the fixed 30-trace set is heavily skewed toward "
        f"comfortable network conditions. Across all four groups "
        f"combined, {n_poor} segments were classified poor, {n_moderate} "
        f"moderate, and {n_good} good. The poor-context results below are "
        f"therefore based on a much smaller sample than the good-context "
        f"results, and should be read with that in mind.",
        body,
    ))
    story.append(Spacer(1, 16))

    for key, title, unit in [
        ("qoe_contribution", "Per-Segment QoE Contribution", ""),
        ("quality_tier", "Selected Quality Tier", "tier (1-6)"),
    ]:
        dest = CHART_DIR / f"{key}.png"
        make_context_boxplot(groups, key, title, unit, dest)
        story.append(Image(str(dest), width=6.6 * inch, height=2.7 * inch))
        story.append(Spacer(1, 12))

    story.append(PageBreak())
    story.append(Paragraph("Stall rate, switch rate and mean energy penalty by context", styles["Heading2"]))
    t = Table(rate_rows, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(t)

    doc.build(story)
    return pdf_path


def main():
    groups = load_all_groups()
    for name in GROUP_ORDER:
        counts = {c: len(context_subset(groups[name], c)) for c in CONTEXTS}
        print(f"{name}: {counts}")

    rate_rows = build_rate_table(groups)
    pdf_path = build_pdf(groups, rate_rows)
    print(f"\nPDF report written to: {pdf_path}")


if __name__ == "__main__":
    main()
