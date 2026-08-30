"""
Build a single PDF report from per-query evaluation outputs.

Requires: pip install matplotlib pandas

Example:
  python 5_Evaluation_Annotated/export_report_pdf.py ^
    --query_dir 5_Evaluation_Annotated/outputs/M2 ^
    --output_pdf 5_Evaluation_Annotated/outputs/M2/M2_evaluation_summary.pdf
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


PLOT_ORDER = [
    "curve_mean_overall.png",
    "curve_success_rate.png",
    "curve_ndcg_overall.png",
    "bar_mean_overall_top5.png",
    "bar_mean_overall_top10.png",
    "bar_mean_overall_top20.png",
    "heatmap_top20.png",
    "cumulative_success_rate.png",
    "cumulative_success_count.png",
]


def add_table_page(pdf: PdfPages, title: str, df: pd.DataFrame, max_rows: int = 25) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(title, fontsize=14, pad=12)

    show = df.head(max_rows)
    cell_text = show.astype(str).values.tolist()
    col_labels = list(show.columns)

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.2)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf: PdfPages, image_path: Path, title: str) -> None:
    img = plt.imread(image_path)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_text_page(pdf: PdfPages, title: str, body: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis("off")
    ax.set_title(title, fontsize=14, pad=12)
    wrapped = "\n".join(textwrap.fill(line, width=100) if line.strip() else "" for line in body.splitlines())
    ax.text(0.05, 0.95, wrapped, transform=ax.transAxes, va="top", ha="left", fontsize=10, family="monospace")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_pdf(query_dir: Path, output_pdf: Path) -> None:
    query_dir = query_dir.resolve()
    plot_dir = query_dir / "plots"
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    meta_path = query_dir / "run_metadata.csv"
    cutoff_path = query_dir / "cutoff_metrics_long.csv"

    meta_line = ""
    if meta_path.is_file():
        meta = pd.read_csv(meta_path).iloc[0].to_dict()
        meta_line = "\n".join(f"{k}: {v}" for k, v in meta.items())

    with PdfPages(output_pdf) as pdf:
        intro = (
            "M2 Evaluation Summary (generated from annotated responses)\n\n"
            f"Source folder: {query_dir}\n"
            f"{meta_line}\n\n"
            "Metrics: success = overall_match >= 3; nDCG uses overall_match as graded relevance."
        )
        add_text_page(pdf, "Evaluation report", intro)

        for k in (5, 10, 20):
            p = query_dir / f"single_query_eval_top{k}.csv"
            if p.is_file():
                df = pd.read_csv(p)
                cols = [c for c in df.columns if c in {
                    "method", "eval_at_k", "k", "mean_overall", "success_rate",
                    "strong_success_rate", "ndcg_overall", "mean_physical", "mean_affective",
                } or c == "method"]
                cols = [c for c in ["method", "eval_at_k", "k", "mean_overall", "success_rate",
                                    "strong_success_rate", "ndcg_overall"] if c in df.columns]
                add_table_page(pdf, f"Top-{k} method metrics", df[cols])

        if cutoff_path.is_file():
            df = pd.read_csv(cutoff_path)
            add_table_page(pdf, "All cutoffs (long)", df, max_rows=30)

        if plot_dir.is_dir():
            for name in PLOT_ORDER:
                img = plot_dir / name
                if img.is_file():
                    add_image_page(pdf, img, name.replace("_", " ").replace(".png", ""))
            for img in sorted(plot_dir.glob("*.png")):
                if img.name not in PLOT_ORDER:
                    add_image_page(pdf, img, img.stem.replace("_", " "))

    print(f"[OK] PDF saved: {output_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export evaluation outputs to one PDF.")
    parser.add_argument("--query_dir", required=True, help="e.g. 5_Evaluation_Annotated/outputs/M2")
    parser.add_argument(
        "--output_pdf",
        default=None,
        help="Output PDF path (default: <query_dir>/evaluation_summary.pdf)",
    )
    args = parser.parse_args()

    query_dir = Path(args.query_dir)
    if not query_dir.is_dir():
        raise FileNotFoundError(query_dir)

    output_pdf = Path(args.output_pdf) if args.output_pdf else query_dir / "evaluation_summary.pdf"
    build_pdf(query_dir, output_pdf)


if __name__ == "__main__":
    main()
