

import json
from pathlib import Path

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
PERSONA_COLORS = {
    "energy_focused": "#f4b183",
    "qoe_focused": "#a9d18e",
    "balanced": "#9dc3e6",
}
BASELINE_COLOR = "#c9c9c9"

CHART_DIR = Path("report_charts") / TRIAL_FOLDER / "three_way_comparison"
CHART_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    ("total_qoe", "Total QoE", ""),
    ("average_selected_quality", "Average Selected Quality Tier", "tier (1-6)"),
    ("stall_count", "Stall Count", "stalls"),
    ("total_rebuffer_time_sec", "Total Rebuffer Time", "seconds"),
    ("quality_switch_count", "Quality Switch Count", "switches"),
    ("total_energy_penalty", "Total Energy Penalty", ""),
]

# For these two metrics, every group's actual box (Q1 to Q3) collapses to a
# flat line at exactly zero -- most sessions have no stalls/rebuffering at
# all -- so a single full-range axis gets stretched by one or two extreme
# outlier sessions and the real distribution becomes an unreadable sliver.
# Each is instead drawn as a full-range panel plus a zoomed-in panel with a
# tighter y-limit so the handful of non-zero sessions are actually visible.
# Nothing is hidden: any point above the zoomed range is labelled with its
# real value on the zoomed panel instead of being silently clipped.
ZOOM_METRICS = {
    "total_rebuffer_time_sec": (0, 3.6),
}


def load_persona_records(persona):
    path = Path(f"output/{TRIAL_FOLDER}/{persona}/run_registry.jsonl")
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def dedupe_baseline(baseline):
    """
    Same fix as generate_true_agentic_report.py: if a persona's script
    execution crashed and was restarted, run 1 (baseline) reran too,
    leaving more than one baseline session_id per client. Keep only the
    most recent baseline session per client so each persona contributes
    exactly 3 baseline rows (one per client), not more.
    """
    latest_by_client = {}
    for r in baseline:
        cid = r["client_id"]
        if (
            cid not in latest_by_client
            or r["session_id"] > latest_by_client[cid]["session_id"]
        ):
            latest_by_client[cid] = r
    return list(latest_by_client.values())


def load_all():
    by_persona = {}
    all_baseline = []
    for persona in PERSONAS:
        records = load_persona_records(persona)
        baseline = dedupe_baseline(
            [r for r in records if r["run_type"].startswith("baseline")]
        )
        agentic = [r for r in records if r["run_type"].startswith("true_agentic")]
        by_persona[persona] = agentic
        all_baseline.extend(baseline)
    return all_baseline, by_persona


def make_comparison_boxplot(all_baseline, by_persona, metric_key, title, unit, dest_path):
    baseline_vals = [r["outcome"][metric_key] for r in all_baseline]
    groups = [baseline_vals] + [
        [r["outcome"][metric_key] for r in by_persona[p]] for p in PERSONAS
    ]
    labels = [f"Baseline\n(n={len(baseline_vals)})"] + [
        f"{PERSONA_LABELS[p]}\n(n={len(by_persona[p])})" for p in PERSONAS
    ]
    colors_list = [BASELINE_COLOR] + [PERSONA_COLORS[p] for p in PERSONAS]

    if all(all(v == 0 for v in g) for g in groups):
        return {"skipped": True, "reason": "all values are zero across every group"}

    fig, ax = plt.subplots(figsize=(7, 4.5))
    box = ax.boxplot(groups, labels=labels, patch_artist=True, showmeans=True)
    for patch, c in zip(box["boxes"], colors_list):
        patch.set_facecolor(c)
    ax.set_title(title)
    ax.set_ylabel(unit if unit else title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)

    means = {"baseline": sum(baseline_vals) / len(baseline_vals)}
    for p, vals in zip(PERSONAS, groups[1:]):
        means[p] = sum(vals) / len(vals)
    return {"skipped": False, "means": means}


def make_comparison_boxplot_zoomed(all_baseline, by_persona, metric_key, title, unit, dest_path, zoom_ylim):
    """
    Two-panel version used only for metrics in ZOOM_METRICS. Left panel is
    the same full-range box plot as make_comparison_boxplot -- nothing
    hidden. Right panel re-draws the identical data with a tighter y-limit
    so the box and the small non-zero sessions are actually visible; any
    session whose value falls above the tighter limit is labelled with its
    real number directly above that group's box rather than being dropped
    off the top of the panel unnoticed.
    """
    baseline_vals = [r["outcome"][metric_key] for r in all_baseline]
    groups = [baseline_vals] + [
        [r["outcome"][metric_key] for r in by_persona[p]] for p in PERSONAS
    ]
    labels = [f"Baseline\n(n={len(baseline_vals)})"] + [
        f"{PERSONA_LABELS[p]}\n(n={len(by_persona[p])})" for p in PERSONAS
    ]
    colors_list = [BASELINE_COLOR] + [PERSONA_COLORS[p] for p in PERSONAS]

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.5))
    span = zoom_ylim[1] - zoom_ylim[0]
    fmt = "{:.0f}" if metric_key == "stall_count" else "{:.2f}"

    for ax, is_zoom in ((ax_full, False), (ax_zoom, True)):
        box = ax.boxplot(groups, labels=labels, patch_artist=True, showmeans=True)
        for patch, c in zip(box["boxes"], colors_list):
            patch.set_facecolor(c)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if not is_zoom:
            ax.set_title(f"{title} (full range)")
            ax.set_ylabel(unit if unit else title)
        else:
            ax.set_title(f"{title} (zoomed)")
            ax.set_ylim(zoom_ylim)
            for i, vals in enumerate(groups, start=1):
                visible = [v for v in vals if v <= zoom_ylim[1]]
                off_scale = sorted(v for v in vals if v > zoom_ylim[1])
                if not off_scale:
                    continue
                # Anchor the label above THIS group's own highest visible
                # point (not a fixed height), so it never lands on top of
                # a real, in-range data point -- which is what happened
                # with the first version of this chart.
                top_visible = max(visible) if visible else zoom_ylim[0]
                ann_y = min(top_visible + 0.16 * span, zoom_ylim[1] - 0.04 * span)
                label = ", ".join(fmt.format(v) for v in off_scale)
                ax.annotate(
                    f"↑ {label}\n(off-scale)",
                    xy=(i, ann_y),
                    ha="center", va="bottom", fontsize=7, color="firebrick",
                )

    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)

    means = {"baseline": sum(baseline_vals) / len(baseline_vals)}
    for p, vals in zip(PERSONAS, groups[1:]):
        means[p] = sum(vals) / len(vals)
    return {"skipped": False, "means": means}


def build_summary_table(all_baseline, by_persona):
    header = ["Metric", "Baseline"] + [PERSONA_LABELS[p] for p in PERSONAS]
    rows = [header]
    for key, title, unit in METRICS:
        baseline_vals = [r["outcome"][key] for r in all_baseline]
        row = [title, f"{sum(baseline_vals)/len(baseline_vals):.2f}"]
        for p in PERSONAS:
            vals = [r["outcome"][key] for r in by_persona[p]]
            row.append(f"{sum(vals)/len(vals):.2f}")
        rows.append(row)
    return rows


def build_detailed_stats_table(all_baseline, by_persona):
    """
    n, mean, median and IQR (Q3-Q1, a spread measure that isn't thrown
    off by one extreme session the way std dev can be) for every
    metric x group combination. This is the table the earlier version
    of this report was missing -- it only ever showed the mean.
    """
    header = ["Metric", "Group", "n", "Mean", "Median", "IQR"]
    rows = [header]
    groups = [("Baseline", all_baseline)] + [
        (PERSONA_LABELS[p], by_persona[p]) for p in PERSONAS
    ]
    for key, title, unit in METRICS:
        for group_label, records in groups:
            vals = np.array([r["outcome"][key] for r in records], dtype=float)
            if len(vals) == 0:
                continue
            q1, q3 = np.percentile(vals, [25, 75])
            rows.append([
                title,
                group_label,
                str(len(vals)),
                f"{vals.mean():.2f}",
                f"{np.median(vals):.2f}",
                f"{q3 - q1:.2f}",
            ])
    return rows


def build_pdf(results, summary_rows, detailed_stats_rows, all_baseline, by_persona):
    pdf_path = Path("three_way_persona_comparison_finaltestv3_report.pdf")
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=18)
    body = styles["BodyText"]
    body.fontSize = 10
    story = []

    story.append(Paragraph("Three-Way True Agentic Persona Comparison", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"Trial: {TRIAL_FOLDER} (post prompt-fix). All three personas -- "
        "Energy-Focused, QoE-Focused, Balanced -- were run under the "
        "IDENTICAL true-agentic design: 1 baseline session + 9 real "
        "agentic sessions x 3 clients = 27 agentic sessions each (81 "
        "agentic sessions total), every one a fresh live call to the "
        "Weight Advisor. All three personas use the exact same 30 fixed "
        "5G trace files (dataset/final_test/bandwidth/), so any "
        "difference between personas below reflects the persona's goal, "
        "not different network conditions. Baseline (n=9) pools all 3 "
        "personas' baseline sessions, since they are independent runs "
        "of the identical baseline config.",
        body,
    ))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Headline: Balanced is the only persona whose agentic QoE "
        "exceeds baseline outright (a real improvement, not just a "
        "smaller loss), and it reaches a noticeably higher average "
        "quality tier than the other two. Energy-Focused and "
        "QoE-Focused land close to each other and both fall short of "
        "baseline QoE -- the two did not differentiate as strongly from "
        "each other as their opposite goals would suggest, which is "
        "reported here honestly rather than overstated.",
        body,
    ))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Summary table (mean per metric)", styles["Heading2"]))
    t = Table(summary_rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(t)
    story.append(PageBreak())

    story.append(Paragraph("Detailed statistics (n, mean, median, IQR)", styles["Heading2"]))
    story.append(Paragraph(
        "IQR is the interquartile range (75th percentile minus 25th "
        "percentile) -- a spread measure that isn't distorted by one "
        "unusually extreme session, unlike a plain standard deviation.",
        body,
    ))
    story.append(Spacer(1, 8))
    dt = Table(detailed_stats_rows, hAlign="LEFT", repeatRows=1)
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(dt)
    story.append(PageBreak())

    story.append(Paragraph("Baseline vs 3 Personas -- by metric", styles["Heading2"]))
    for (key, title, unit), result in zip(METRICS, results):
        if result.get("skipped"):
            story.append(Paragraph(
                f"<b>{title}:</b> skipped -- {result.get('reason')}.", body,
            ))
            continue
        img_path = CHART_DIR / f"{key}.png"
        if key in ZOOM_METRICS:
            story.append(Image(str(img_path), width=6.8 * inch, height=2.55 * inch))
        else:
            story.append(Image(str(img_path), width=6.0 * inch, height=3.9 * inch))
        story.append(Spacer(1, 10))

    doc.build(story)
    return pdf_path


def main():
    all_baseline, by_persona = load_all()
    print(f"Baseline pooled n={len(all_baseline)}")
    for p in PERSONAS:
        print(f"{p}: n={len(by_persona[p])}")

    results = []
    for key, title, unit in METRICS:
        dest = CHART_DIR / f"{key}.png"
        if key in ZOOM_METRICS:
            result = make_comparison_boxplot_zoomed(
                all_baseline, by_persona, key, title, unit, dest, ZOOM_METRICS[key]
            )
        else:
            result = make_comparison_boxplot(all_baseline, by_persona, key, title, unit, dest)
        results.append(result)
        print(f"{title}: {result}")

    summary_rows = build_summary_table(all_baseline, by_persona)
    detailed_stats_rows = build_detailed_stats_table(all_baseline, by_persona)
    pdf_path = build_pdf(results, summary_rows, detailed_stats_rows, all_baseline, by_persona)
    print(f"\nPDF report written to: {pdf_path}")


if __name__ == "__main__":
    main()
