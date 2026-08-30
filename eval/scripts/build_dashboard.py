"""
Build paper-ready summary tables and a static dashboard from annotated evaluations.

Run after `run_evaluation.py` has generated per-query outputs:

  python 5_Evaluation_Annotated/build_dashboard.py `
    --out_root 5_Evaluation_Annotated/outputs/ZQ `
    --dashboard_dir 5_Evaluation_Annotated/outputs/ZQ_dashboard
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_METHOD_ORDER = [
    "M1 CLIP",
    "M2 Finetuned CLIP",
    "B1 SigLIP",
    "M3 Qwen Rerank",
    "Placeseek Physical M5",
    "Placeseek Physical Affective M5",
]

SHORT_METHOD_LABELS = {
    "M1 CLIP": "M1 CLIP",
    "M2 Finetuned CLIP": "M2 FT-CLIP",
    "B1 SigLIP": "B1 SigLIP",
    "M3 Qwen Rerank": "M3 Qwen",
    "Placeseek Physical M5": "PlaceSeek-P",
    "Placeseek Physical Affective M5": "PlaceSeek-P+A",
}

METRIC_LABELS = {
    "mean_overall": "Mean Overall",
    "success_rate": "Precision / Hit Rate",
    "strong_success_rate": "Perfect Rate",
    "ndcg_overall": "NDCG",
    "mean_physical": "Mean Physical",
    "mean_affective": "Mean Affective",
}


def method_order(methods: pd.Series) -> list[str]:
    known = [m for m in DEFAULT_METHOD_ORDER if m in set(methods)]
    extras = sorted(set(methods) - set(known))
    return known + extras


def short_method(method: str) -> str:
    return SHORT_METHOD_LABELS.get(method, method)


def load_cutoff_table(out_root: Path) -> pd.DataFrame:
    all_path = out_root / "all_queries_cutoff_long.csv"
    if all_path.is_file():
        return pd.read_csv(all_path)

    parts = []
    for path in sorted(out_root.glob("*/cutoff_metrics_long.csv")):
        parts.append(pd.read_csv(path))
    if not parts:
        raise FileNotFoundError(f"No cutoff_metrics_long.csv files found under {out_root}")
    df = pd.concat(parts, ignore_index=True)
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(all_path, index=False, encoding="utf-8-sig")
    return df


def load_cumulative_table(out_root: Path) -> pd.DataFrame:
    parts = []
    for path in sorted(out_root.glob("*/cumulative_success_long.csv")):
        df = pd.read_csv(path)
        if "query_id" not in df.columns:
            df["query_id"] = path.parent.name
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"No cumulative_success_long.csv files found under {out_root}")
    return pd.concat(parts, ignore_index=True)


def summarize_main_table(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "mean_overall",
        "success_rate",
        "strong_success_rate",
        "ndcg_overall",
        "mean_physical",
        "mean_affective",
    ]
    grouped = (
        df.groupby(["method", "eval_at_k"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["eval_at_k", "method"])
    )
    grouped["method_short"] = grouped["method"].map(short_method)
    return grouped


def summarize_task_method(df: pd.DataFrame, eval_at_k: int) -> pd.DataFrame:
    sub = df[df["eval_at_k"] == eval_at_k].copy()
    cols = [
        "query_id",
        "query_type",
        "method",
        "mean_overall",
        "success_rate",
        "strong_success_rate",
        "ndcg_overall",
        "mean_physical",
        "mean_affective",
    ]
    sub = sub[[c for c in cols if c in sub.columns]]
    sub["method_short"] = sub["method"].map(short_method)
    return sub.sort_values(["query_id", "method_short"])


def summarize_cumulative(cum_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["cumulative_success_count", "cumulative_success_rate"]
    grouped = (
        cum_df.groupby(["method", "rank"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["method", "rank"])
    )
    grouped["method_short"] = grouped["method"].map(short_method)
    return grouped


def write_csvs(df: pd.DataFrame, cumulative_df: pd.DataFrame, dashboard_dir: Path) -> dict[str, Path]:
    tables_dir = dashboard_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    main = summarize_main_table(df)
    cumulative = summarize_cumulative(cumulative_df)
    paths = {
        "main_all_cutoffs": tables_dir / "main_metrics_all_cutoffs.csv",
        "main_top5": tables_dir / "main_metrics_top5.csv",
        "main_top10": tables_dir / "main_metrics_top10.csv",
        "main_top20": tables_dir / "main_metrics_top20.csv",
        "cumulative": tables_dir / "aggregate_cumulative_success.csv",
    }
    main.to_csv(paths["main_all_cutoffs"], index=False, encoding="utf-8-sig")
    for k in [5, 10, 20]:
        main[main["eval_at_k"] == k].to_csv(paths[f"main_top{k}"], index=False, encoding="utf-8-sig")
        summarize_task_method(df, k).to_csv(
            tables_dir / f"task_method_metrics_top{k}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    cumulative.to_csv(paths["cumulative"], index=False, encoding="utf-8-sig")
    return paths


def plot_cutoff_curve(
    main: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: Path,
    value_scale: float = 1.0,
    value_suffix: str = "",
) -> None:
    order = method_order(main["method"])
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    for method in order:
        sub = main[main["method"] == method].sort_values("eval_at_k")
        ax.plot(
            sub["eval_at_k"],
            sub[metric] * value_scale,
            marker="o",
            linewidth=2,
            label=short_method(method),
        )
    ax.set_xlabel("Top-k cutoff")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(main["eval_at_k"].unique()))
    ax.set_title(f"{ylabel} averaged across annotated tasks")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    if value_suffix == "%":
        ax.set_ylim(0, 105)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_curve(cumulative: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    order = method_order(cumulative["method"])
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    for method in order:
        sub = cumulative[cumulative["method"] == method].sort_values("rank")
        ax.plot(sub["rank"], sub[metric], marker="o", markersize=3, linewidth=2, label=short_method(method))
    ax.set_xlabel("Rank k")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, int(cumulative["rank"].max()) + 1))
    ax.set_title(f"{ylabel} up to rank k, averaged across annotated tasks")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_task_heatmap(df: pd.DataFrame, eval_at_k: int, metric: str, out_path: Path) -> None:
    sub = df[df["eval_at_k"] == eval_at_k].copy()
    order = method_order(sub["method"])
    tasks = sorted(sub["query_id"].dropna().unique())
    mat = sub.pivot(index="method", columns="query_id", values=metric).reindex(index=order, columns=tasks)

    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    im = ax.imshow(mat.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short_method(m) for m in order], fontsize=8)
    ax.set_xlabel("Task")
    ax.set_ylabel("Method")
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} by task @ Top-{eval_at_k}")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            if pd.notna(val):
                text = f"{val * 100:.0f}" if "rate" in metric else f"{val:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_radar(df: pd.DataFrame, eval_at_k: int, metric: str, out_path: Path) -> None:
    sub = df[df["eval_at_k"] == eval_at_k].copy()
    tasks = sorted(sub["query_id"].dropna().unique())
    order = method_order(sub["method"])
    values = sub.pivot(index="method", columns="query_id", values=metric).reindex(index=order, columns=tasks)

    angles = np.linspace(0, 2 * np.pi, len(tasks), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.2, 7.2), subplot_kw={"polar": True})
    for method in order:
        row = values.loc[method].astype(float).tolist()
        row += row[:1]
        ax.plot(angles, row, linewidth=2, label=short_method(method))
        if method == "Placeseek Physical Affective M5":
            ax.fill(angles, row, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(tasks)
    if "rate" in metric or "ndcg" in metric:
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_ylim(1, 4)
        ax.set_yticks([1, 2, 3, 4])
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} task profile @ Top-{eval_at_k}", pad=20)
    ax.legend(loc="center left", bbox_to_anchor=(1.15, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_outputs(df: pd.DataFrame, cumulative_df: pd.DataFrame, dashboard_dir: Path) -> dict[str, Path]:
    plots_dir = dashboard_dir / "plots"
    main = summarize_main_table(df)
    cumulative = summarize_cumulative(cumulative_df)

    paths = {
        "curve_ndcg": plots_dir / "aggregate_ndcg_at_k.png",
        "curve_precision": plots_dir / "aggregate_precision_at_k.png",
        "curve_mean": plots_dir / "aggregate_mean_overall_at_k.png",
        "cumulative_hits": plots_dir / "aggregate_cumulative_hits.png",
        "cumulative_precision": plots_dir / "aggregate_cumulative_precision.png",
        "heatmap_ndcg_top5": plots_dir / "heatmap_ndcg_top5.png",
        "heatmap_precision_top5": plots_dir / "heatmap_precision_top5.png",
        "radar_ndcg_top20": plots_dir / "radar_ndcg_top20.png",
        "radar_precision_top5": plots_dir / "radar_precision_top5.png",
    }

    plot_cutoff_curve(main, "ndcg_overall", "Mean NDCG@K", paths["curve_ndcg"])
    plot_cutoff_curve(main, "success_rate", "Mean Precision@K (%)", paths["curve_precision"], 100, "%")
    plot_cutoff_curve(main, "mean_overall", "Mean human relevance@K (1-4)", paths["curve_mean"])
    plot_cumulative_curve(cumulative, "cumulative_success_count", "Cumulative successful matches", paths["cumulative_hits"])
    plot_cumulative_curve(cumulative, "cumulative_success_rate", "Cumulative Precision@K", paths["cumulative_precision"])
    plot_task_heatmap(df, 5, "ndcg_overall", paths["heatmap_ndcg_top5"])
    plot_task_heatmap(df, 5, "success_rate", paths["heatmap_precision_top5"])
    plot_radar(df, 20, "ndcg_overall", paths["radar_ndcg_top20"])
    plot_radar(df, 5, "success_rate", paths["radar_precision_top5"])
    return paths


def format_metric(value: float, metric: str) -> str:
    if pd.isna(value):
        return ""
    if "rate" in metric:
        return f"{100 * value:.1f}%"
    if "ndcg" in metric:
        return f"{value:.3f}"
    return f"{value:.2f}"


def html_table_main(main: pd.DataFrame, eval_at_k: int) -> str:
    sub = main[main["eval_at_k"] == eval_at_k].copy()
    sub = sub.sort_values("ndcg_overall", ascending=False)
    headers = [
        "Method",
        "NDCG",
        "Precision / Hit",
        "Perfect",
        "Mean Overall",
        "Mean Physical",
        "Mean Affective",
    ]
    rows = []
    for _, row in sub.iterrows():
        cells = [
            html.escape(row["method_short"]),
            format_metric(row["ndcg_overall"], "ndcg_overall"),
            format_metric(row["success_rate"], "success_rate"),
            format_metric(row["strong_success_rate"], "strong_success_rate"),
            format_metric(row["mean_overall"], "mean_overall"),
            format_metric(row["mean_physical"], "mean_physical"),
            format_metric(row["mean_affective"], "mean_affective"),
        ]
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    return (
        f"<h2>Main Table @ Top-{eval_at_k}</h2>"
        "<table><thead><tr>"
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def build_html(df: pd.DataFrame, dashboard_dir: Path, plot_paths: dict[str, Path]) -> Path:
    main = summarize_main_table(df)
    n_tasks = df["query_id"].nunique()
    n_methods = df["method"].nunique()
    top5 = main[main["eval_at_k"] == 5].sort_values("ndcg_overall", ascending=False).iloc[0]

    rel = {name: path.relative_to(dashboard_dir).as_posix() for name, path in plot_paths.items()}
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Annotated Retrieval Evaluation Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; color: #222; background: #fafafa; }}
    h1 {{ margin-bottom: 0; }}
    h2 {{ margin-top: 34px; }}
    .sub {{ color: #555; margin-top: 8px; }}
    .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 24px 0; }}
    .stat {{ background: white; border: 1px solid #ddd; padding: 14px; border-radius: 8px; }}
    .stat strong {{ display: block; font-size: 24px; margin-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; background: white; margin: 12px 0 24px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f1f1f1; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 22px; }}
    figure {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin: 0; }}
    img {{ max-width: 100%; display: block; }}
    figcaption {{ color: #555; font-size: 13px; margin-top: 8px; }}
    code {{ background: #eee; padding: 1px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>Annotated Retrieval Evaluation Dashboard</h1>
  <p class="sub">Source: ZQ human annotations. Success is <code>overall_match &gt;= 3</code>; Perfect is <code>overall_match == 4</code>. Metrics are averaged across tasks unless stated otherwise.</p>

  <section class="stats">
    <div class="stat"><strong>{n_tasks}</strong>Annotated tasks</div>
    <div class="stat"><strong>{n_methods}</strong>Compared methods</div>
    <div class="stat"><strong>{html.escape(top5['method_short'])}</strong>Best Top-5 NDCG</div>
    <div class="stat"><strong>{top5['ndcg_overall']:.3f}</strong>Best mean NDCG@5</div>
  </section>

  {html_table_main(main, 5)}
  {html_table_main(main, 10)}
  {html_table_main(main, 20)}

  <h2>Top-k Curves</h2>
  <div class="grid">
    <figure><img src="{rel['curve_ndcg']}"><figcaption>NDCG@K averaged across tasks. Higher values indicate better graded ranking quality.</figcaption></figure>
    <figure><img src="{rel['curve_precision']}"><figcaption>Precision@K / Hit Rate using <code>overall_match &gt;= 3</code>.</figcaption></figure>
    <figure><img src="{rel['curve_mean']}"><figcaption>Mean human relevance@K on the 1-4 annotation scale.</figcaption></figure>
    <figure><img src="{rel['cumulative_hits']}"><figcaption>Cumulative number of successful matches up to each rank k.</figcaption></figure>
  </div>

  <h2>Task-wise Views</h2>
  <div class="grid">
    <figure><img src="{rel['heatmap_ndcg_top5']}"><figcaption>Task x method NDCG@5 heatmap.</figcaption></figure>
    <figure><img src="{rel['heatmap_precision_top5']}"><figcaption>Task x method Precision@5 heatmap.</figcaption></figure>
    <figure><img src="{rel['radar_ndcg_top20']}"><figcaption>Radar profile over tasks using NDCG@20.</figcaption></figure>
    <figure><img src="{rel['radar_precision_top5']}"><figcaption>Radar profile over tasks using Precision@5.</figcaption></figure>
  </div>
</body>
</html>
"""
    out_path = dashboard_dir / "index.html"
    out_path.write_text(html_text, encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build aggregate annotated-evaluation dashboard.")
    parser.add_argument(
        "--out_root",
        type=str,
        default="5_Evaluation_Annotated/outputs",
        help="Evaluation output root containing all_queries_cutoff_long.csv and query subfolders.",
    )
    parser.add_argument(
        "--dashboard_dir",
        type=str,
        default="5_Evaluation_Annotated/outputs/dashboard",
        help="Directory for summary tables, plots, and index.html.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    dashboard_dir = Path(args.dashboard_dir)
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    cutoff_df = load_cutoff_table(out_root)
    cumulative_df = load_cumulative_table(out_root)
    write_csvs(cutoff_df, cumulative_df, dashboard_dir)
    plot_paths = plot_outputs(cutoff_df, cumulative_df, dashboard_dir)
    html_path = build_html(cutoff_df, dashboard_dir, plot_paths)
    print(f"[OK] dashboard -> {html_path}")


if __name__ == "__main__":
    main()
