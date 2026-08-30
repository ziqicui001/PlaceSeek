

"""Matplotlib plots for annotated retrieval evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _method_order(df: pd.DataFrame) -> list[str]:
    if "method" not in df.columns:
        return []
    latest = df[df["eval_at_k"] == df["eval_at_k"].max()] if "eval_at_k" in df.columns else df
    return latest.sort_values("mean_overall", ascending=False)["method"].tolist()


def plot_metric_curve(
    df_long: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: Path,
    method_order: list[str] | None = None,
) -> None:
    plt.figure(figsize=(8, 5.5))
    order = method_order or _method_order(df_long)
    ks = sorted(df_long["eval_at_k"].dropna().unique())

    for method in order:
        sub = df_long[df_long["method"] == method].sort_values("eval_at_k")
        if len(sub) == 0:
            continue
        plt.plot(sub["eval_at_k"], sub[metric], marker="o", linewidth=2, label=method)

    plt.xlabel("Top-k (eval_at_k)")
    plt.ylabel(ylabel)
    plt.xticks(ks)
    plt.title(ylabel)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8)
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_metric_bar_at_k(
    df_long: pd.DataFrame,
    metric: str,
    ylabel: str,
    eval_at_k: int,
    out_path: Path,
    value_is_percent: bool = False,
) -> None:
    sub = df_long[df_long["eval_at_k"] == eval_at_k].sort_values(metric, ascending=False)
    if len(sub) == 0:
        return

    labels = sub["method"].tolist()
    values = sub[metric].tolist()
    if value_is_percent:
        values = [v * 100 for v in values]

    plt.figure(figsize=(9, 5))
    plt.bar(range(len(labels)), values)
    plt.xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} @ Top-{eval_at_k}")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cumulative_curve(
    cum_df: pd.DataFrame,
    y_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
    method_order: list[str] | None = None,
) -> None:
    plt.figure(figsize=(8, 5.5))
    methods = method_order or cum_df["method"].drop_duplicates().tolist()

    for method in methods:
        sub = cum_df[cum_df["method"] == method].sort_values("rank")
        if len(sub) == 0:
            continue
        plt.plot(sub["rank"], sub[y_col], marker="o", linewidth=2, label=method)

    plt.xlabel("Rank")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8)
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_heatmap_top_k(
    df_long: pd.DataFrame,
    eval_at_k: int,
    out_path: Path,
) -> None:
    sub = df_long[df_long["eval_at_k"] == eval_at_k].copy()
    if len(sub) == 0:
        return

    cols = ["mean_overall", "success_rate", "ndcg_overall"]
    cols = [c for c in cols if c in sub.columns]
    mat = sub.set_index("method")[cols]

    fig, ax = plt.subplots(figsize=(7, max(4, 0.45 * len(mat))))
    im = ax.imshow(mat.values, aspect="auto")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_title(f"Method summary @ Top-{eval_at_k}")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_all_plots(
    out_dir: Path,
    cutoff_long: pd.DataFrame,
    cumulative_long: pd.DataFrame,
    cutoffs: list[int],
    success_threshold: int,
) -> None:
    plot_dir = out_dir / "plots"
    method_order = _method_order(cutoff_long)

    plot_metric_curve(
        cutoff_long,
        metric="mean_overall",
        ylabel="Mean overall match",
        out_path=plot_dir / "curve_mean_overall.png",
        method_order=method_order,
    )
    plot_metric_curve(
        cutoff_long,
        metric="success_rate",
        ylabel="Success rate",
        out_path=plot_dir / "curve_success_rate.png",
        method_order=method_order,
    )
    plot_metric_curve(
        cutoff_long,
        metric="ndcg_overall",
        ylabel="nDCG (overall)",
        out_path=plot_dir / "curve_ndcg_overall.png",
        method_order=method_order,
    )
    plot_metric_curve(
        cutoff_long,
        metric="mean_physical",
        ylabel="Mean physical match",
        out_path=plot_dir / "curve_mean_physical.png",
        method_order=method_order,
    )
    plot_metric_curve(
        cutoff_long,
        metric="mean_affective",
        ylabel="Mean affective match",
        out_path=plot_dir / "curve_mean_affective.png",
        method_order=method_order,
    )

    for k in cutoffs:
        plot_metric_bar_at_k(
            cutoff_long,
            metric="mean_overall",
            ylabel="Mean overall match",
            eval_at_k=k,
            out_path=plot_dir / f"bar_mean_overall_top{k}.png",
        )
        plot_metric_bar_at_k(
            cutoff_long,
            metric="success_rate",
            ylabel="Success rate (%)",
            eval_at_k=k,
            out_path=plot_dir / f"bar_success_rate_top{k}.png",
            value_is_percent=True,
        )
        plot_heatmap_top_k(cutoff_long, eval_at_k=k, out_path=plot_dir / f"heatmap_top{k}.png")

    plot_cumulative_curve(
        cumulative_long,
        y_col="cumulative_success_rate",
        ylabel="Cumulative success rate",
        title=f"Cumulative success (overall at least {success_threshold})",
        out_path=plot_dir / "cumulative_success_rate.png",
        method_order=method_order,
    )
    plot_cumulative_curve(
        cumulative_long,
        y_col="cumulative_success_count",
        ylabel="Cumulative success count",
        title=f"Cumulative success count (overall at least {success_threshold})",
        out_path=plot_dir / "cumulative_success_count.png",
        method_order=method_order,
    )
