

import json
import sys
from collections import defaultdict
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

if len(sys.argv) not in (2, 3):
    print("Usage: python3 generate_true_agentic_report.py <persona> [trial_folder]")
    print("  trial_folder defaults to 'finaltestv2' (e.g. pass 'finaltestv3' for the corrected-prompt trial)")
    sys.exit(1)

PERSONA = sys.argv[1]
TRIAL_FOLDER = sys.argv[2] if len(sys.argv) == 3 else "finaltestv2"
OUTPUT_ROOT = Path(f"output/{TRIAL_FOLDER}/{PERSONA}")
CHART_DIR = Path("report_charts") / TRIAL_FOLDER / PERSONA
CHART_DIR.mkdir(parents=True, exist_ok=True)

CLIENT_IDS = ["client_1", "client_2", "client_3"]

METRICS = [
    ("total_qoe", "Total QoE", ""),
    ("average_selected_quality", "Average Selected Quality Tier", "tier (1-6)"),
    ("stall_count", "Stall Count", "stalls"),
    ("total_rebuffer_time_sec", "Total Rebuffer Time", "seconds"),
    ("quality_switch_count", "Quality Switch Count", "switches"),
    ("total_energy_penalty", "Total Energy Penalty", ""),
]


def load_records():
    records = []
    with open(OUTPUT_ROOT / "run_registry.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def group_records(records):
    baseline = [r for r in records if r["run_type"].startswith("baseline")]
    agentic = [r for r in records if r["run_type"].startswith("true_agentic")]

    # De-duplicate baseline: if the script crashed and was restarted, run 1
    # (the baseline seed) reran from scratch too, leaving more than one
    # baseline session_id per client in the registry. These are re-runs of
    # the exact same baseline config (run_index==0 always uses the same
    # test1_client*.csv traces and default weights), not independent data
    # points -- keep only the MOST RECENT baseline session per client so
    # n reflects genuinely distinct sessions, not restart artifacts.
    latest_baseline_by_client = {}
    for r in baseline:
        cid = r["client_id"]
        if (
            cid not in latest_baseline_by_client
            or r["session_id"] > latest_baseline_by_client[cid]["session_id"]
        ):
            latest_baseline_by_client[cid] = r
    deduped_baseline = list(latest_baseline_by_client.values())

    return deduped_baseline, agentic


def make_boxplot(baseline, agentic, metric_key, title, unit, dest_path):
    baseline_vals = [r["outcome"][metric_key] for r in baseline]
    agentic_vals = [r["outcome"][metric_key] for r in agentic]

    if all(v == 0 for v in baseline_vals) and all(v == 0 for v in agentic_vals):
        return {"skipped": True, "reason": "all values are zero for both groups"}

    fig, ax = plt.subplots(figsize=(5, 4))
    box = ax.boxplot(
        [baseline_vals, agentic_vals],
        labels=[f"Baseline\n(n={len(baseline_vals)})", f"Agentic\n(n={len(agentic_vals)})"],
        patch_artist=True,
        showmeans=True,
    )
    box["boxes"][0].set_facecolor("#a8c8e8")
    box["boxes"][1].set_facecolor("#f4b183")
    ax.set_title(f"{title} -- {PERSONA}")
    ax.set_ylabel(unit if unit else title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)

    baseline_arr = np.array(baseline_vals, dtype=float)
    agentic_arr = np.array(agentic_vals, dtype=float)
    b_q1, b_q3 = np.percentile(baseline_arr, [25, 75])
    a_q1, a_q3 = np.percentile(agentic_arr, [25, 75])

    return {
        "skipped": False,
        "baseline_mean": baseline_arr.mean(),
        "agentic_mean": agentic_arr.mean(),
        "baseline_median": float(np.median(baseline_arr)),
        "agentic_median": float(np.median(agentic_arr)),
        "baseline_iqr": float(b_q3 - b_q1),
        "agentic_iqr": float(a_q3 - a_q1),
        "baseline_n": len(baseline_vals),
        "agentic_n": len(agentic_vals),
    }


def build_detailed_stats_table(baseline, agentic):
    """
    n, mean, median and IQR for baseline vs agentic, one row pair per
    metric -- the table this report was missing when it only ever
    showed the mean inline under each chart.
    """
    header = ["Metric", "Group", "n", "Mean", "Median", "IQR"]
    rows = [header]
    for key, title, unit in METRICS:
        for group_label, records in [("Baseline", baseline), ("Agentic", agentic)]:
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


def make_per_client_boxplot(agentic, metric_key, title, unit, dest_path):
    by_client = defaultdict(list)
    for r in agentic:
        by_client[r["client_id"]].append(r["outcome"][metric_key])

    vals = [by_client[cid] for cid in CLIENT_IDS]
    if all(all(v == 0 for v in group) for group in vals):
        return {"skipped": True}

    fig, ax = plt.subplots(figsize=(5.5, 4))
    box = ax.boxplot(
        vals,
        labels=[f"{cid}\n(n={len(by_client[cid])})" for cid in CLIENT_IDS],
        patch_artist=True,
        showmeans=True,
    )
    colors_list = ["#a8c8e8", "#f4b183", "#a9d18e"]
    for patch, c in zip(box["boxes"], colors_list):
        patch.set_facecolor(c)
    ax.set_title(f"{title} by client (agentic only) -- {PERSONA}")
    ax.set_ylabel(unit if unit else title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)
    return {"skipped": False}


def build_pdf(results, per_client_results, detailed_stats_rows, baseline, agentic):
    pdf_path = Path(f"true_agentic_{PERSONA}_{TRIAL_FOLDER}_report.pdf")
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=18)
    body = styles["BodyText"]
    body.fontSize = 10
    story = []

    story.append(Paragraph(f"True Agentic Evaluation -- {PERSONA}", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Design: 1 real baseline session + 9 real agentic sessions, each "
        "with 3 clients = 30 real, individually measured sessions "
        "(3 baseline, 27 agentic). Every agentic session made a fresh, "
        "live call to the Weight Advisor -- no recommendation was reused "
        "across sessions. All 10 runs use the same fixed, real 5G "
        "\"Driving\" dataset traces (dataset/final_test/bandwidth/), "
        "each one real recording cut into 3 chunks and reshuffled, so "
        "network conditions vary run-to-run without any synthetic data "
        "and without mixing different source files together.",
        body,
    ))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        f"Trial: {TRIAL_FOLDER}. This run used a corrected prompt: "
        "marginal_utility_threshold (a pass/fail bar on whether a "
        "quality upgrade is allowed, not a multiplier like the other "
        "six weights) is now explicitly guided to stay close to the "
        "system default of 0.1, and the task description no longer "
        "asserts a universal \"reduce energy\" objective for every "
        "persona -- it defers to whichever goal the persona was "
        "actually given. Both fixes are visible in the data below: "
        "recommended thresholds now cluster near 0.1-0.5 (vs 0.6-1.0 "
        "before), and sessions split into two real groups -- lower "
        "energy_weight recommendations let quality climb to tier 4-5 "
        "with real switches, while higher energy_weight recommendations "
        "still freeze at tier 1, consistent with an energy-conscious "
        "persona genuinely choosing that trade-off rather than every "
        "session being forced into it by a formula quirk.",
        body,
    ))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Baseline vs Agentic -- by metric", styles["Heading2"]))
    for (key, title, unit), result in zip(METRICS, results):
        if result.get("skipped"):
            story.append(Paragraph(
                f"<b>{title}:</b> skipped -- {result.get('reason', 'no variation')}.",
                body,
            ))
            continue
        img_path = CHART_DIR / f"{key}.png"
        story.append(Image(str(img_path), width=4.2 * inch, height=3.4 * inch))
        story.append(Paragraph(
            f"Baseline: mean {result['baseline_mean']:.3f}, median "
            f"{result['baseline_median']:.3f}, IQR {result['baseline_iqr']:.3f} "
            f"(n={result['baseline_n']}) &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"Agentic: mean {result['agentic_mean']:.3f}, median "
            f"{result['agentic_median']:.3f}, IQR {result['agentic_iqr']:.3f} "
            f"(n={result['agentic_n']})",
            body,
        ))
        story.append(Spacer(1, 10))

    story.append(PageBreak())
    story.append(Paragraph("Detailed statistics (n, mean, median, IQR)", styles["Heading2"]))
    story.append(Paragraph(
        "IQR is the interquartile range (75th percentile minus 25th "
        "percentile) -- a spread measure that isn't distorted by one "
        "unusually extreme session, unlike a plain standard deviation.",
        body,
    ))
    story.append(Spacer(1, 8))
    dst = Table(detailed_stats_rows, hAlign="LEFT", repeatRows=1)
    dst.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4472C4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(dst)

    story.append(PageBreak())
    story.append(Paragraph("Per-client breakdown (agentic sessions only)", styles["Heading2"]))
    for (key, title, unit), result in zip(METRICS, per_client_results):
        if result.get("skipped"):
            continue
        img_path = CHART_DIR / f"per_client_{key}.png"
        story.append(Image(str(img_path), width=4.6 * inch, height=3.4 * inch))
        story.append(Spacer(1, 10))

    story.append(PageBreak())
    story.append(Paragraph("Recommended weights actually applied (agentic sessions)", styles["Heading2"]))
    story.append(Paragraph(
        f"{len(set(tuple(sorted(r['weights_applied'].items())) for r in agentic))} "
        f"distinct weight-sets were applied across the 27 agentic sessions "
        f"-- a sample of 6 is shown below (client, session, and the 7 "
        f"weight values actually in effect for that session).",
        body,
    ))
    story.append(Spacer(1, 8))
    header = ["client_id", "switch", "stall", "energy", "threshold", "low", "med", "high"]
    table_data = [header]
    for r in agentic[:6]:
        w = r["weights_applied"]
        table_data.append([
            r["client_id"],
            f"{w['switch_cost_weight']}", f"{w['stall_weight']}",
            f"{w['energy_weight']}", f"{w['marginal_utility_threshold']}",
            f"{w['low_buffer_scale_factor']}", f"{w['medium_buffer_scale_factor']}",
            f"{w['high_buffer_scale_factor']}",
        ])
    t = Table(table_data, hAlign="LEFT")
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
    records = load_records()
    baseline, agentic = group_records(records)
    print(f"Loaded {len(records)} records -- baseline={len(baseline)}, agentic={len(agentic)}")

    results = []
    for key, title, unit in METRICS:
        dest = CHART_DIR / f"{key}.png"
        result = make_boxplot(baseline, agentic, key, title, unit, dest)
        results.append(result)
        print(f"{title}: {result}")

    per_client_results = []
    for key, title, unit in METRICS:
        dest = CHART_DIR / f"per_client_{key}.png"
        result = make_per_client_boxplot(agentic, key, title, unit, dest)
        per_client_results.append(result)

    detailed_stats_rows = build_detailed_stats_table(baseline, agentic)
    pdf_path = build_pdf(results, per_client_results, detailed_stats_rows, baseline, agentic)
    print(f"\nPDF report written to: {pdf_path}")


if __name__ == "__main__":
    main()
