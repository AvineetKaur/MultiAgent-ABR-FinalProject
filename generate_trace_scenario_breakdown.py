"""
generate_trace_scenario_breakdown.py

Breaks the finaltestv3 agentic results down by which of the ten fixed
trace scenarios (test1-test10) each session actually used, instead of
pooling all nine agentic runs per persona into one group. This checks
whether the headline results are broadly consistent across scenarios,
or whether one or two particular trace scenarios are doing most of the
work.

Each (test_number, persona) combination only has 3 client sessions, so
a box plot would be too thin to be meaningful -- this uses a scatter
plot instead, one point per client session, jittered slightly on the
x-axis so three overlapping points are visible.

Reads output/finaltestv3/<persona>/run_registry.jsonl directly.

Usage:
    python3 generate_trace_scenario_breakdown.py
"""

import json
import re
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
PERSONA_COLORS = {
    "energy_focused": "#e07b39",
    "qoe_focused": "#4e9a51",
    "balanced": "#2f6fab",
}
BASELINE_COLOR = "#888888"

CHART_DIR = Path("report_charts") / TRIAL_FOLDER / "trace_scenario_breakdown"
CHART_DIR.mkdir(parents=True, exist_ok=True)

METRICS = [
    ("total_qoe", "Total QoE", ""),
    ("average_selected_quality", "Average Selected Quality Tier", "tier (1-6)"),
    ("stall_count", "Stall Count", "stalls"),
    ("total_rebuffer_time_sec", "Total Rebuffer Time", "seconds"),
    ("quality_switch_count", "Quality Switch Count", "switches"),
    ("total_energy_penalty", "Total Energy Penalty", ""),
]

TEST_NUMBER_RE = re.compile(r"^test(\d+)_client\d+$")


def test_number_of(bandwidth_dataset_label):
    m = TEST_NUMBER_RE.match(bandwidth_dataset_label)
    if not m:
        return None
    return int(m.group(1))


def load_records(persona):
    path = Path(f"output/{TRIAL_FOLDER}/{persona}/run_registry.jsonl")
    recs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def dedupe_baseline(records):
    baseline = [r for r in records if r["run_type"].startswith("baseline")]
    agentic = [r for r in records if r["run_type"].startswith("true_agentic")]
    latest = {}
    for r in baseline:
        cid = r["client_id"]
        if cid not in latest or r["session_id"] > latest[cid]:
            latest[cid] = r["session_id"]
    baseline = [r for r in baseline if r["session_id"] == latest[r["client_id"]]]
    return baseline, agentic


def load_all():
    baseline_by_persona = {}
    agentic_by_persona = {}
    for p in PERSONAS:
        recs = load_records(p)
        baseline, agentic = dedupe_baseline(recs)
        baseline_by_persona[p] = baseline
        agentic_by_persona[p] = agentic
    return baseline_by_persona, agentic_by_persona


def make_scenario_scatter(baseline_by_persona, agentic_by_persona, metric_key, title, unit, dest_path):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Baseline reference: mean across the 9 baseline sessions (3 clients
    # x 3 personas, all on test1), shown as a horizontal dashed line
    # since baseline never varies by trace scenario in this design.
    baseline_vals = [
        r["outcome"][metric_key]
        for p in PERSONAS
        for r in baseline_by_persona[p]
    ]
    baseline_mean = sum(baseline_vals) / len(baseline_vals)
    ax.axhline(baseline_mean, color=BASELINE_COLOR, linestyle="--", linewidth=1,
               label=f"Baseline mean (n={len(baseline_vals)})")

    for i, p in enumerate(PERSONAS):
        offset = (i - 1) * 0.15
        xs, ys = [], []
        for r in agentic_by_persona[p]:
            tn = test_number_of(r["bandwidth_dataset"])
            if tn is None:
                continue
            xs.append(tn + offset)
            ys.append(r["outcome"][metric_key])
        ax.scatter(xs, ys, color=PERSONA_COLORS[p], label=PERSONA_LABELS[p],
                   alpha=0.75, s=28)

    ax.set_xticks(range(2, 11))
    ax.set_xlabel("Trace scenario (test number)")
    ax.set_ylabel(unit if unit else title)
    ax.set_title(f"{title}, by trace scenario")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(dest_path, dpi=150)
    plt.close(fig)


def build_scenario_table(agentic_by_persona, metric_key):
    """Mean per (test_number, persona) -- lets a reader spot whether one
    scenario is an outlier for a given persona."""
    header = ["Test scenario"] + [PERSONA_LABELS[p] for p in PERSONAS]
    rows = [header]
    for tn in range(2, 11):
        row = [f"test{tn}"]
        for p in PERSONAS:
            vals = [
                r["outcome"][metric_key] for r in agentic_by_persona[p]
                if test_number_of(r["bandwidth_dataset"]) == tn
            ]
            row.append(f"{sum(vals)/len(vals):.2f}" if vals else "--")
        rows.append(row)
    return rows


def build_pdf(baseline_by_persona, agentic_by_persona):
    pdf_path = Path("trace_scenario_breakdown_finaltestv3_report.pdf")
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=17)
    body = styles["BodyText"]
    body.fontSize = 10
    story = []

    story.append(Paragraph("Results by Trace Scenario -- finaltestv3", title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Every other finaltestv3 report pools all nine agentic runs per "
        "persona into one group. This report instead shows each of the "
        "nine trace scenarios (test2 through test10) separately, one "
        "point per client session, to check whether the headline result "
        "for a persona is broadly consistent across scenarios or driven "
        "by one or two unusual ones. Each (scenario, persona) "
        "combination has only 3 client sessions, so points are shown "
        "individually rather than as box plots.",
        body,
    ))
    story.append(Spacer(1, 16))

    for key, title, unit in METRICS:
        dest = CHART_DIR / f"{key}.png"
        make_scenario_scatter(baseline_by_persona, agentic_by_persona, key, title, unit, dest)
        story.append(Image(str(dest), width=6.6 * inch, height=3.3 * inch))
        story.append(Spacer(1, 10))

    story.append(PageBreak())
    story.append(Paragraph("Mean per trace scenario (Total QoE)", styles["Heading2"]))
    rows = build_scenario_table(agentic_by_persona, "total_qoe")
    t = Table(rows, hAlign="LEFT", repeatRows=1)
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
    baseline_by_persona, agentic_by_persona = load_all()
    for p in PERSONAS:
        print(f"{p}: baseline n={len(baseline_by_persona[p])}, agentic n={len(agentic_by_persona[p])}")

    pdf_path = build_pdf(baseline_by_persona, agentic_by_persona)
    print(f"\nPDF report written to: {pdf_path}")


if __name__ == "__main__":
    main()
