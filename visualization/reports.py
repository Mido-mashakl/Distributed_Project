"""
Experiment reports (Screen 6): CSV export and PDF performance report.

    from visualization.reports import export_csv, build_report

    export_csv(results_df, "results/experiment.csv")
    build_report(results_df, "results/report.pdf")                  # charts + tables
    build_report(results_df, "results/report.pdf",
                 load_reports=compare_strategies(engine, fn, chunks))  # + load balancing

`results` is a DataFrame (one row per run, see visualization/charts.py), a list of
dicts, or the path of a CSV file. The PDF always contains the numbers as tables
next to the charts, so nothing in the report is readable from color alone.
"""

from __future__ import annotations

import io
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from scheduling.load_balancer import improvement, recommendation
from visualization.charts import (MODE_LABELS, MODE_ORDER, add_speedup_efficiency, figure_to_png,
                                  load_balance_comparison_chart, standard_charts)

_MARGIN = 18 * mm
_CONTENT_WIDTH = A4[0] - 2 * _MARGIN

_CHART_CAPTIONS = {
    "execution_time": "Lower is better. The axis is logarithmic: each gridline is 10x the one below.",
    "speedup": "Above the 1x line a run is faster than sequential; the dashed line is the ideal.",
    "efficiency": "100% means every worker was busy all the time.",
    "scalability": "A flatter line means the setup copes better as the dataset grows.",
    "memory": "Peak memory of each setup, from the monitoring samples.",
}

_COLUMN_TITLES = {
    "n": "Points", "k": "k", "mode": "Mode", "workers": "Workers", "chunk_size": "Chunk size",
    "iterations": "Iterations", "time": "Time (s)", "speedup": "Speedup",
    "efficiency": "Eff. (%)", "memory_mb": "Memory (MB)", "inertia": "Inertia",
}
_RAW_COLUMNS = ("n", "k", "mode", "workers", "chunk_size", "iterations", "time", "speedup",
                "efficiency", "memory_mb")
_INTEGER_COLUMNS = {"n", "k", "workers", "chunk_size", "iterations", "runs"}


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
def _as_frame(results: Any) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        return results.copy()
    if isinstance(results, (str, Path)):
        return pd.read_csv(results)
    return pd.DataFrame(list(results))


def _with_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add speedup / efficiency when a sequential baseline exists; otherwise leave df as is."""
    try:
        return add_speedup_efficiency(df)
    except ValueError:
        return df


# ----------------------------------------------------------------------------
# CSV
# ----------------------------------------------------------------------------
def export_csv(results: Any, path: str | Path) -> Path:
    """Write the results table to a CSV file (parent folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _as_frame(results).to_csv(path, index=False)
    return path


# ----------------------------------------------------------------------------
# Tables of numbers
# ----------------------------------------------------------------------------
def summarize(results: Any) -> pd.DataFrame:
    """One row per (mode, workers): number of runs and the mean time / speedup / efficiency."""
    df = _with_metrics(_as_frame(results))
    if not {"mode", "workers", "time"} <= set(df.columns):
        raise ValueError("The results table needs the columns mode, workers and time.")
    aggregates = {"time": ["count", "mean"]}
    for column in ("speedup", "efficiency", "memory_mb"):
        if column in df.columns:
            aggregates[column] = ["mean"]
    out = df.groupby(["mode", "workers"]).agg(aggregates)
    out.columns = ["runs" if a == "count" else f"mean_{c}" for c, a in out.columns]
    out = out.reset_index()
    out["_order"] = out["mode"].map(lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else len(MODE_ORDER))
    return out.sort_values(["_order", "workers"]).drop(columns="_order").reset_index(drop=True)


def key_findings(results: Any) -> list[str]:
    """Plain-language facts read directly from the numbers (no guessing about causes)."""
    df = _with_metrics(_as_frame(results))
    findings = [f"{len(df)} runs were analysed."]
    if "speedup" not in df.columns or "mode" not in df.columns:
        return findings

    parallel = df[(df["mode"] != "sequential")].dropna(subset=["speedup"])
    if parallel.empty:
        return findings
    best = parallel.loc[parallel["speedup"].idxmax()]
    where = ", ".join(f"{c} = {int(best[c]):,}" for c in ("n", "k") if c in parallel.columns)
    findings.append(
        f"Best speedup: {MODE_LABELS.get(best['mode'], best['mode'])} with {int(best['workers'])} "
        f"workers reached {best['speedup']:.2f}x"
        + (f" ({where})." if where else ".")
    )
    slower = int((parallel["speedup"] < 1).sum())
    findings.append(
        f"{slower} of {len(parallel)} parallel runs were slower than sequential "
        "(the cost of starting workers and moving data was larger than the gain)."
    )
    if "efficiency" in parallel.columns:
        findings.append(f"Mean parallel efficiency: {parallel['efficiency'].mean():.0f}%.")
    return findings


def _format_cell(value: Any, column: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if column == "mode":
        return MODE_LABELS.get(value, str(value))
    if isinstance(value, bool):
        return "yes" if value else "no"
    if column in _INTEGER_COLUMNS:
        return f"{int(value):,}"
    if isinstance(value, (int, float)):  # includes numpy numbers
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3f}"
    return str(value)


def _table(df: pd.DataFrame, titles: Mapping[str, str] | None = None, font: float = 7.5) -> Table:
    titles = {**_COLUMN_TITLES, **(titles or {})}
    header = [titles.get(c, c) for c in df.columns]
    body = [[_format_cell(row[c], c) for c in df.columns] for _, row in df.iterrows()]
    table = Table([header] + body, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efefef")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#191919")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#c2c2c2")),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return table


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    ink = colors.HexColor("#191919")
    return {
        "title": ParagraphStyle("t", parent=base["Title"], alignment=0, fontSize=20, leading=24,
                                textColor=ink, spaceAfter=4),
        "meta": ParagraphStyle("m", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor("#666666"),
                               spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=13, leading=16, textColor=ink,
                             spaceBefore=12, spaceAfter=6, keepWithNext=1),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=9.5, leading=13, textColor=ink),
        "bullet": ParagraphStyle("bl", parent=base["Normal"], fontSize=9.5, leading=13, textColor=ink,
                                 leftIndent=10, bulletIndent=0),
        "caption": ParagraphStyle("c", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor("#666666"),
                                  spaceBefore=2, spaceAfter=8),
    }


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(A4[0] - _MARGIN, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _figure_flowable(fig, caption: str, styles) -> KeepTogether:
    width_in, height_in = fig.get_size_inches()
    image = Image(io.BytesIO(figure_to_png(fig, dpi=170)), width=_CONTENT_WIDTH,
                  height=_CONTENT_WIDTH * height_in / width_in)
    return KeepTogether([image, Paragraph(escape(caption), styles["caption"])])


def _load_balancing_section(load_reports: Sequence[Any], styles) -> list:
    rows = []
    for r in load_reports:
        rows.append({
            "strategy": r.strategy,
            "wall_time": r.wall_time,
            "imbalance_ratio": r.imbalance_ratio,
            "balance_pct": r.balance_efficiency * 100,
            "util_pct": None if r.mean_utilization is None else r.mean_utilization * 100,
        })
    table = _table(pd.DataFrame(rows), titles={
        "strategy": "Strategy", "wall_time": "Time (s)", "imbalance_ratio": "Imbalance (max/mean)",
        "balance_pct": "Balance (%)", "util_pct": "Mean utilization (%)"})

    flow: list = [Paragraph("Load balancing", styles["h2"]), table, Spacer(1, 6)]
    if len(load_reports) >= 2:
        gain = improvement(load_reports[0], load_reports[-1])
        flow.append(Paragraph(
            escape(f"{load_reports[0].strategy} -> {load_reports[-1].strategy}: "
                   f"{gain['time_saved_pct']:.0f}% less execution time; imbalance ratio "
                   f"{gain['imbalance_before']:.2f} -> {gain['imbalance_after']:.2f}."),
            styles["body"]))
    flow.append(Paragraph(escape(recommendation(load_reports[-1])), styles["body"]))
    flow.append(Spacer(1, 6))
    flow.append(_figure_flowable(load_balance_comparison_chart(load_reports),
                                 "Load balancing: before and after", styles))
    return flow


def export_pdf(
    results: Any,
    path: str | Path,
    *,
    title: str = "Distributed Processing: Performance Report",
    figures: Sequence[tuple[str, Any]] | None = None,
    load_reports: Sequence[Any] | None = None,
    notes: Sequence[str] | None = None,
    max_rows: int = 60,
) -> Path:
    """Write a PDF with key findings, a summary table, the charts and the raw results.

    figures       list of (caption, matplotlib Figure), drawn in the given order
    load_reports  the list from scheduling.load_balancer.compare_strategies (optional)
    notes         extra paragraphs shown under the title (experiment setup, remarks)
    max_rows      the raw table is cut after this many rows (the CSV has all of them)
    """
    df = _with_metrics(_as_frame(results))
    styles = _styles()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    story: list = [
        Paragraph(escape(title), styles["title"]),
        Paragraph(escape(f"Generated {datetime.now():%Y-%m-%d %H:%M} · {os.cpu_count()} CPU cores · "
                         f"{platform.system()} · Python {platform.python_version()}"), styles["meta"]),
    ]
    for note in notes or ():
        story.append(Paragraph(escape(note), styles["body"]))
        story.append(Spacer(1, 4))

    story.append(Paragraph("Key findings", styles["h2"]))
    for line in key_findings(df):
        story.append(Paragraph(escape(line), styles["bullet"], bulletText="•"))

    try:
        story += [Paragraph("Summary by configuration", styles["h2"]),
                  _table(summarize(df), titles={"runs": "Runs", "mean_time": "Mean time (s)",
                                                "mean_speedup": "Mean speedup",
                                                "mean_efficiency": "Mean eff. (%)",
                                                "mean_memory_mb": "Mean memory (MB)"})]
    except ValueError:
        pass  # results without mode/workers/time: skip the summary

    if figures:
        story.append(Paragraph("Charts", styles["h2"]))
        for caption, fig in figures:
            story.append(_figure_flowable(fig, caption, styles))

    if load_reports:
        story += _load_balancing_section(load_reports, styles)

    columns = [c for c in _RAW_COLUMNS if c in df.columns] or list(df.columns[:10])
    shown = df[columns].head(max_rows)
    story.append(Paragraph("Experiment results", styles["h2"]))
    if len(df) > len(shown):
        story.append(Paragraph(escape(f"Showing the first {len(shown)} of {len(df)} runs; "
                                      "the CSV export has all of them."), styles["caption"]))
    story.append(_table(shown))

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=_MARGIN, rightMargin=_MARGIN,
                      topMargin=_MARGIN, bottomMargin=16 * mm, title=title,
                      author="Distributed Processing Project").build(
        story, onFirstPage=_footer, onLaterPages=_footer)
    return path


def build_report(
    results: Any,
    path: str | Path,
    *,
    where: Mapping[str, Any] | None = None,
    load_reports: Sequence[Any] | None = None,
    title: str = "Distributed Processing: Performance Report",
    notes: Sequence[str] | None = None,
) -> Path:
    """The one-call version: draw every chart the data supports, then write the PDF."""
    df = _as_frame(results)
    charts = standard_charts(df, theme="light", where=where)
    figures = [(_CHART_CAPTIONS.get(name, name), fig) for name, fig in charts.items()]
    return export_pdf(df, path, title=title, figures=figures, load_reports=load_reports, notes=notes)
