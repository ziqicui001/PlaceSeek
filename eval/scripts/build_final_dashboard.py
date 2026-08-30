"""
Build the final annotated-evaluation dashboard from final ranking tables.

This script uses `Final_Ranking_Tables` as the source of ranked lists and joins
human labels from both main and supplement ZQ annotation CSVs by
`(query_id/source_query_id, dedupe_key)`.

Example:
  python 5_Evaluation_Annotated/build_final_dashboard.py `
    --final_root "3_Rerank/Rerank_final/Final_Ranking_Tables" `
    --labels_glob "Results/ZQ/responses_ZQ_*.csv" `
    --dashboard_dir "5_Evaluation_Annotated/outputs/ZQ_final_dashboard"
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    label: str
    rank_col: str
    score_col: str | None
    group: str


METHODS: list[MethodSpec] = [
    MethodSpec("m1_clip", "CLIP", "m1_clip_rank", "m1_clip_score", "main"),
    MethodSpec("m2_finetuned_clip", "FT-CLIP", "m2_finetuned_clip_rank", "m2_finetuned_clip_score", "main"),
    MethodSpec("b1_siglip", "SigLIP", "b1_siglip_rank", "b1_siglip_score", "main"),
    MethodSpec("m3_qwen_rerank", "VQA (Qwen3)", "m3_qwen_rerank_rank", "m3_qwen_rerank_score", "main"),
    MethodSpec(
        "placeseek_physical_affective_m5",
        "PlaceSeek (ours)",
        "placeseek_physical_affective_m5_rank",
        "placeseek_physical_affective_m5_score",
        "main",
    ),
    MethodSpec(
        "placeseek_physical_m5",
        "PlaceSeek w/o AAM",
        "placeseek_physical_m5_rank",
        "placeseek_physical_m5_score",
        "ablation",
    ),
    MethodSpec(
        "placeseek_affective_only",
        "PlaceSeek w/o SGM",
        "placeseek_affective_only_rank",
        "placeseek_affective_only_score",
        "ablation",
    ),
]

MAIN_METHOD_IDS = [
    "b1_siglip",
    "m1_clip",
    "m2_finetuned_clip",
    "m3_qwen_rerank",
    "placeseek_physical_affective_m5",
]
ABLATION_METHOD_IDS = [
    "placeseek_physical_affective_m5",
    "placeseek_physical_m5",
    "placeseek_affective_only",
]
CUTOFFS = [5, 10, 20]
TASK_ORDER = ["A1", "A2", "A3", "A4", "A5", "M2", "M3", "M4", "P2", "P4"]
TASK_VIS_IDS = {qid: qid for qid in TASK_ORDER}


def normalize_query_id(row: dict[str, str]) -> str:
    source = (row.get("source_query_id") or "").strip()
    query = (row.get("query_id") or "").strip()
    qid = source or query
    return qid.replace("_supplement", "")


def normalize_yaw(value: str | float | int | None) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def infer_dedupe_key(row: dict[str, str]) -> str:
    explicit = (row.get("dedupe_key") or "").strip()
    if explicit:
        return explicit.lower()

    pano_id = (row.get("pano_id") or "").strip()
    yaw = normalize_yaw(row.get("yaw") or row.get("best_yaw"))
    if pano_id and yaw:
        return f"{pano_id}::{yaw}".lower()

    image_path = (row.get("best_view_path") or row.get("image_path") or "").strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def load_name_mapping(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = re.split(r"[:：]", line, maxsplit=1)
        if len(parts) != 2:
            continue
        mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def load_task_vis_mapping(path: Path | None) -> None:
    global TASK_ORDER, TASK_VIS_IDS
    if path is None or not path.is_file():
        TASK_VIS_IDS = {qid: qid for qid in TASK_ORDER}
        return
    df = pd.read_csv(path)
    required = {"Query_ID", "Vis_ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Task vis mapping missing columns: {sorted(missing)}")
    df = df.dropna(subset=["Query_ID", "Vis_ID"]).copy()
    TASK_ORDER = [str(qid).strip() for qid in df["Query_ID"].tolist()]
    TASK_VIS_IDS = {
        str(row["Query_ID"]).strip(): str(row["Vis_ID"]).strip()
        for _, row in df.iterrows()
    }


def task_label(qid: str) -> str:
    return TASK_VIS_IDS.get(qid, qid)


def expand_label_globs(labels_glob: str) -> list[Path]:
    paths: list[Path] = []
    patterns = [part.strip() for part in re.split(r"[;,]", labels_glob) if part.strip()]
    for pattern in patterns:
        paths.extend(sorted(Path().glob(pattern)))
    unique = []
    seen = set()
    for path in paths:
        key = str(path.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def load_label_pool(labels_glob: str) -> pd.DataFrame:
    rows = []
    for path in expand_label_globs(labels_glob):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                qid = normalize_query_id(row)
                dedupe_key = infer_dedupe_key(row)
                folder_annotator = path.parent.name.strip()
                annotator_id = (
                    folder_annotator
                    if folder_annotator in {"ML", "una", "ZQ", "Z01", "L01"}
                    else (row.get("annotator_id") or folder_annotator or "").strip()
                )
                if not qid or not dedupe_key:
                    continue
                rows.append(
                    {
                        "annotator_id": annotator_id,
                        "query_id": qid,
                        "dedupe_key": dedupe_key,
                        "source_num_annotators": pd.to_numeric(row.get("num_annotators"), errors="coerce"),
                        "physical_match": pd.to_numeric(row.get("physical_match"), errors="coerce"),
                        "affective_match": pd.to_numeric(row.get("affective_match"), errors="coerce"),
                        "overall_match": pd.to_numeric(row.get("overall_match"), errors="coerce"),
                        "query_text": row.get("query_text"),
                        "query_type": row.get("query_type"),
                        "physical_target_text": row.get("physical_target_text"),
                        "affective_target_text": row.get("affective_target_text"),
                    }
                )
    if not rows:
        raise FileNotFoundError(f"No label rows matched {labels_glob}")

    df = pd.DataFrame(rows)
    label_cols = ["physical_match", "affective_match", "overall_match"]
    metadata_cols = [
        "query_text",
        "query_type",
        "physical_target_text",
        "affective_target_text",
    ]

    # Average across annotators. If only one annotator exists for a candidate
    # (e.g. M4 has ZQ only), that single label is retained unchanged.
    value_df = df.groupby(["query_id", "dedupe_key"], as_index=False)[label_cols].mean()
    count_df = df.groupby(["query_id", "dedupe_key"], as_index=False).agg(
        source_num_annotators=("source_num_annotators", "max"),
        observed_annotators=("annotator_id", "nunique"),
    )
    count_df["num_annotators"] = count_df["source_num_annotators"].fillna(
        count_df["observed_annotators"]
    )
    count_df = count_df[["query_id", "dedupe_key", "num_annotators"]]
    meta_df = df.drop_duplicates(["query_id", "dedupe_key"], keep="first")[
        ["query_id", "dedupe_key", *metadata_cols]
    ]
    return value_df.merge(count_df, on=["query_id", "dedupe_key"], how="left").merge(
        meta_df,
        on=["query_id", "dedupe_key"],
        how="left",
    )


def load_final_rankings(final_root: Path, labels: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for path in sorted(final_root.glob("*/*_m5_final_ranking_top20.csv")):
        df = pd.read_csv(path)
        if "query_id" not in df.columns:
            df["query_id"] = path.parent.name
        df["query_id"] = df["query_id"].astype(str).str.replace("_supplement", "", regex=False)
        parts.append(df)
    if not parts:
        raise FileNotFoundError(f"No final ranking CSVs found under {final_root}")

    rankings = pd.concat(parts, ignore_index=True)
    label_cols = [
        "query_id",
        "dedupe_key",
        "physical_match",
        "affective_match",
        "overall_match",
        "num_annotators",
        "query_text",
        "query_type",
        "physical_target_text",
        "affective_target_text",
    ]
    merged = rankings.merge(labels[label_cols], on=["query_id", "dedupe_key"], how="left")
    missing = merged[merged["overall_match"].isna()]
    if len(missing):
        missing_preview = missing[["query_id", "dedupe_key"]].head(20).to_string(index=False)
        raise ValueError(f"Missing labels for {len(missing)} final ranking rows:\n{missing_preview}")
    return merged


def relevance_gain(values: np.ndarray) -> np.ndarray:
    """Map human scores to retrieval gains: 1/2 -> 0, 3 -> 1, 4 -> 2."""
    rel = np.asarray(values, dtype=float)
    return np.maximum(rel - 2.0, 0.0)


def dcg_at_k(gains: np.ndarray) -> float:
    gain = np.asarray(gains, dtype=float)
    if len(gain) == 0:
        return np.nan
    discounts = np.log2(np.arange(2, len(gain) + 2))
    return float(np.sum(gain / discounts))


def ndcg_at_k(values: np.ndarray) -> float:
    gains = relevance_gain(values)
    if len(gains) == 0:
        return np.nan
    ideal = np.sort(gains)[::-1]
    idcg = dcg_at_k(ideal)
    if idcg == 0:
        return 0.0
    if np.isnan(idcg):
        return np.nan
    return float(dcg_at_k(gains) / idcg)


def evaluate_at_k(rows: pd.DataFrame, spec: MethodSpec, cutoff: int, success_threshold: int) -> dict:
    sub = rows[rows[spec.rank_col].notna()].copy()
    sub[spec.rank_col] = pd.to_numeric(sub[spec.rank_col], errors="coerce")
    sub = sub[sub[spec.rank_col] <= cutoff].sort_values(spec.rank_col)
    overall = sub["overall_match"].astype(float).to_numpy()
    physical = sub["physical_match"].astype(float).to_numpy()
    affective = sub["affective_match"].astype(float).to_numpy()
    return {
        "method_id": spec.method_id,
        "method": spec.label,
        "method_group": spec.group,
        "eval_at_k": cutoff,
        "k": int(len(sub)),
        "mean_overall": float(np.mean(overall)) if len(overall) else np.nan,
        "precision": float(np.mean(overall >= success_threshold)) if len(overall) else np.nan,
        "perfect_rate": float(np.mean(overall == 4)) if len(overall) else np.nan,
        "ndcg": ndcg_at_k(overall),
        "mean_physical": float(np.mean(physical)) if len(physical) else np.nan,
        "mean_affective": float(np.mean(affective)) if len(affective) else np.nan,
    }


def build_metric_tables(rankings: pd.DataFrame, success_threshold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    task_rows = []
    for qid in TASK_ORDER:
        qdf = rankings[rankings["query_id"] == qid]
        if qdf.empty:
            continue
        query_type = qdf["query_type"].dropna().iloc[0] if qdf["query_type"].notna().any() else ""
        query_text = qdf["query_text"].dropna().iloc[0] if qdf["query_text"].notna().any() else ""
        for cutoff in CUTOFFS:
            for spec in METHODS:
                if spec.rank_col not in qdf.columns:
                    continue
                row = evaluate_at_k(qdf, spec, cutoff, success_threshold)
                row["query_id"] = qid
                row["vis_id"] = task_label(qid)
                row["query_type"] = query_type
                row["query_text"] = query_text
                task_rows.append(row)

    task_metrics = pd.DataFrame(task_rows)
    metric_cols = [
        "mean_overall",
        "precision",
        "perfect_rate",
        "ndcg",
        "mean_physical",
        "mean_affective",
    ]
    summary = (
        task_metrics.groupby(["method_id", "method", "method_group", "eval_at_k"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["eval_at_k", "method_id"])
    )
    return task_metrics, summary


def build_cumulative(rankings: pd.DataFrame, success_threshold: int) -> pd.DataFrame:
    rows = []
    for qid in TASK_ORDER:
        qdf = rankings[rankings["query_id"] == qid]
        if qdf.empty:
            continue
        for spec in METHODS:
            if spec.rank_col not in qdf.columns:
                continue
            sub = qdf[qdf[spec.rank_col].notna()].copy()
            sub[spec.rank_col] = pd.to_numeric(sub[spec.rank_col], errors="coerce")
            sub = sub[sub[spec.rank_col] <= 20].sort_values(spec.rank_col)
            rank_to_success = {
                int(row[spec.rank_col]): int(float(row["overall_match"]) >= success_threshold)
                for _, row in sub.iterrows()
            }
            running = 0
            for rank in range(1, 21):
                running += rank_to_success.get(rank, 0)
                rows.append(
                    {
                        "query_id": qid,
                        "vis_id": task_label(qid),
                        "method_id": spec.method_id,
                        "method": spec.label,
                        "method_group": spec.group,
                        "rank": rank,
                        "cumulative_success_count": running,
                        "cumulative_precision": running / rank,
                    }
                )
    return pd.DataFrame(rows)


def method_order(method_ids: list[str] | pd.Series, include_ablations: bool = True) -> list[str]:
    ids = list(method_ids)
    allowed = [m.method_id for m in METHODS if include_ablations or m.method_id in MAIN_METHOD_IDS]
    return [mid for mid in allowed if mid in ids]


def method_label(method_id: str) -> str:
    for spec in METHODS:
        if spec.method_id == method_id:
            return spec.label
    return method_id


def format_metric(value: float, metric: str) -> str:
    if pd.isna(value):
        return ""
    if metric in {"precision", "perfect_rate", "cumulative_precision"}:
        return f"{value * 100:.1f}%"
    if metric == "ndcg":
        return f"{value:.3f}"
    return f"{value:.2f}"


def write_tables(
    task_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    cumulative: pd.DataFrame,
    dashboard_dir: Path,
) -> dict[str, Path]:
    tables_dir = dashboard_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "task_metrics": tables_dir / "task_method_metrics_all_cutoffs.csv",
        "summary": tables_dir / "summary_metrics_all_cutoffs.csv",
        "cumulative": tables_dir / "cumulative_precision_all_methods.csv",
        "main": tables_dir / "main_table_top5_top10_top20.csv",
        "ablation": tables_dir / "ablation_table_top5_top10_top20.csv",
    }
    task_metrics.to_csv(paths["task_metrics"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    cumulative.to_csv(paths["cumulative"], index=False, encoding="utf-8-sig")
    summary[summary["method_id"].isin(MAIN_METHOD_IDS)].to_csv(paths["main"], index=False, encoding="utf-8-sig")
    summary[summary["method_id"].isin(ABLATION_METHOD_IDS)].to_csv(
        paths["ablation"], index=False, encoding="utf-8-sig"
    )
    return paths


def plot_cumulative_main(cumulative: pd.DataFrame, out_path: Path) -> None:
    agg = (
        cumulative[cumulative["method_id"].isin(MAIN_METHOD_IDS)]
        .groupby(["method_id", "method", "rank"], as_index=False)["cumulative_precision"]
        .mean()
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for mid in method_order(agg["method_id"], include_ablations=False):
        sub = agg[agg["method_id"] == mid].sort_values("rank")
        ax.plot(
            sub["rank"],
            sub["cumulative_precision"] * 100,
            marker="o",
            markersize=3,
            linewidth=2,
            label=method_label(mid),
        )
    ax.set_xlabel("Rank k")
    ax.set_ylabel("Cumulative Precision@k (%)")
    ax.set_title("Cumulative Precision Up To Rank k")
    ax.set_xticks(range(1, 21))
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(task_metrics: pd.DataFrame, method_ids: list[str], metric: str, cutoff: int, out_path: Path) -> None:
    sub = task_metrics[(task_metrics["eval_at_k"] == cutoff) & (task_metrics["method_id"].isin(method_ids))]
    mat = sub.pivot(index="method_id", columns="query_id", values=metric).reindex(index=method_ids, columns=TASK_ORDER)
    display_order = [task_label(qid) for qid in TASK_ORDER]
    if metric in {"precision", "perfect_rate", "ndcg"}:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = 1.0, 4.0
    fig, ax = plt.subplots(figsize=(11.5, max(4.2, 0.58 * len(method_ids) + 1.6)))
    im = ax.imshow(mat.values, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(TASK_ORDER)))
    ax.set_xticklabels(display_order, fontsize=10)
    ax.set_yticks(range(len(method_ids)))
    ax.set_yticklabels([method_label(mid) for mid in method_ids], fontsize=10)
    ax.set_xticks(np.arange(-0.5, len(TASK_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(method_ids), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Task")
    ax.set_ylabel("Method")
    ax.set_title(f"{metric.replace('_', ' ').title()} by Method and Task @ Top-{cutoff}")
    text_size = 10 if len(method_ids) <= 5 else 9
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            if pd.notna(val):
                text = f"{val * 100:.0f}" if metric in {"precision", "perfect_rate"} else f"{val:.2f}"
                norm_val = (float(val) - vmin) / (vmax - vmin) if vmax > vmin else 0
                text_color = "white" if norm_val >= 0.58 else "#1a1a1a"
                ax.text(j, i, text, ha="center", va="center", fontsize=text_size, fontweight="bold", color=text_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.ax.tick_params(labelsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_radar(task_metrics: pd.DataFrame, method_ids: list[str], metric: str, cutoff: int, out_path: Path) -> None:
    sub = task_metrics[(task_metrics["eval_at_k"] == cutoff) & (task_metrics["method_id"].isin(method_ids))]
    mat = sub.pivot(index="method_id", columns="query_id", values=metric).reindex(index=method_ids, columns=TASK_ORDER)
    display_order = [task_label(qid) for qid in TASK_ORDER]
    angles = np.linspace(0, 2 * np.pi, len(TASK_ORDER), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7.4, 7.4), subplot_kw={"polar": True})
    for mid in method_ids:
        vals = mat.loc[mid].astype(float).tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=method_label(mid))
        if mid == "placeseek_physical_affective_m5":
            ax.fill(angles, vals, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(display_order)
    if metric in {"precision", "perfect_rate", "ndcg"}:
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    else:
        ax.set_ylim(1, 4)
        ax.set_yticks([1, 2, 3, 4])
    ax.set_title(f"Task Profile: {metric.replace('_', ' ').title()} @ Top-{cutoff}", pad=20)
    ax.legend(loc="center left", bbox_to_anchor=(1.15, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_outputs(task_metrics: pd.DataFrame, cumulative: pd.DataFrame, dashboard_dir: Path) -> dict[str, Path]:
    plots_dir = dashboard_dir / "plots"
    paths = {
        "cumulative_main": plots_dir / "main_cumulative_precision.png",
        "heatmap_main_ndcg_top5": plots_dir / "heatmap_main_ndcg_top5.png",
        "heatmap_main_precision_top5": plots_dir / "heatmap_main_precision_top5.png",
        "heatmap_main_physical_top5": plots_dir / "heatmap_main_physical_top5.png",
        "heatmap_main_affective_top5": plots_dir / "heatmap_main_affective_top5.png",
        "heatmap_all_ndcg_top5": plots_dir / "heatmap_all_ndcg_top5.png",
        "heatmap_all_physical_top5": plots_dir / "heatmap_all_physical_top5.png",
        "heatmap_all_affective_top5": plots_dir / "heatmap_all_affective_top5.png",
        "radar_main_ndcg_top20": plots_dir / "radar_main_ndcg_top20.png",
        "radar_all_precision_top5": plots_dir / "radar_all_precision_top5.png",
    }
    all_ids = [m.method_id for m in METHODS]
    plot_cumulative_main(cumulative, paths["cumulative_main"])
    plot_heatmap(task_metrics, MAIN_METHOD_IDS, "ndcg", 5, paths["heatmap_main_ndcg_top5"])
    plot_heatmap(task_metrics, MAIN_METHOD_IDS, "precision", 5, paths["heatmap_main_precision_top5"])
    plot_heatmap(task_metrics, MAIN_METHOD_IDS, "mean_physical", 5, paths["heatmap_main_physical_top5"])
    plot_heatmap(task_metrics, MAIN_METHOD_IDS, "mean_affective", 5, paths["heatmap_main_affective_top5"])
    plot_heatmap(task_metrics, all_ids, "ndcg", 5, paths["heatmap_all_ndcg_top5"])
    plot_heatmap(task_metrics, all_ids, "mean_physical", 5, paths["heatmap_all_physical_top5"])
    plot_heatmap(task_metrics, all_ids, "mean_affective", 5, paths["heatmap_all_affective_top5"])
    plot_radar(task_metrics, MAIN_METHOD_IDS, "ndcg", 20, paths["radar_main_ndcg_top20"])
    plot_radar(task_metrics, all_ids, "precision", 5, paths["radar_all_precision_top5"])
    return paths


def html_metric_table(summary: pd.DataFrame, method_ids: list[str], title: str) -> str:
    headers = ["Method", "K", "NDCG", "Precision", "Perfect", "Mean Overall", "Mean Physical", "Mean Affective"]
    rows = []
    for cutoff in CUTOFFS:
        sub = summary[(summary["eval_at_k"] == cutoff) & (summary["method_id"].isin(method_ids))].copy()
        sub["order"] = sub["method_id"].map({mid: i for i, mid in enumerate(method_ids)})
        sub = sub.sort_values("order")
        for _, row in sub.iterrows():
            cells = [
                row["method"],
                str(cutoff),
                format_metric(row["ndcg"], "ndcg"),
                format_metric(row["precision"], "precision"),
                format_metric(row["perfect_rate"], "perfect_rate"),
                format_metric(row["mean_overall"], "mean_overall"),
                format_metric(row["mean_physical"], "mean_physical"),
                format_metric(row["mean_affective"], "mean_affective"),
            ]
            rows.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>")
    return (
        f"<h2>{html.escape(title)}</h2><table><thead><tr>"
        + "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def build_html(summary: pd.DataFrame, dashboard_dir: Path, plot_paths: dict[str, Path], labels_glob: str) -> Path:
    generated_at = datetime.now().astimezone()
    generated_label = generated_at.strftime("%Y-%m-%d %H:%M:%S %Z")
    cache_buster = generated_at.strftime("%Y%m%d%H%M%S")
    rel = {
        key: f"{value.relative_to(dashboard_dir).as_posix()}?v={cache_buster}"
        for key, value in plot_paths.items()
    }
    best_top5 = summary[
        (summary["eval_at_k"] == 5) & (summary["method_id"].isin(MAIN_METHOD_IDS))
    ].sort_values("ndcg", ascending=False).iloc[0]
    text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Final Annotated Evaluation Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; color: #222; background: #fafafa; }}
    h1 {{ margin-bottom: 0; }}
    h2 {{ margin-top: 34px; }}
    .sub {{ color: #555; margin-top: 8px; }}
    .generated {{ color: #777; font-size: 13px; margin-top: 6px; }}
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
  <h1>Final Annotated Retrieval Evaluation</h1>
  <p class="sub">Ranking source: <code>Final_Ranking_Tables</code>. Labels: <code>{html.escape(labels_glob)}</code>. Success / Precision uses <code>overall_match &gt;= 3</code>. NDCG uses thresholded gain <code>max(overall_match - 2, 0)</code>, so scores 1/2 contribute zero gain.</p>
  <p class="generated">Last regenerated: <code>{html.escape(generated_label)}</code></p>
  <section class="stats">
    <div class="stat"><strong>{len(TASK_ORDER)}</strong>Annotated tasks</div>
    <div class="stat"><strong>5</strong>Main methods</div>
    <div class="stat"><strong>2</strong>Ablations</div>
    <div class="stat"><strong>{html.escape(best_top5['method'])} ({best_top5['ndcg']:.3f})</strong>Best main NDCG@5</div>
  </section>
  {html_metric_table(summary, MAIN_METHOD_IDS, "Main Table: Top-5 / Top-10 / Top-20")}
  <h2>Cumulative Precision</h2>
  <figure><img src="{rel['cumulative_main']}"><figcaption>Cumulative Precision up to rank k, averaged over {len(TASK_ORDER)} tasks.</figcaption></figure>
  {html_metric_table(summary, ABLATION_METHOD_IDS, "Ablation Table: PlaceSeek Modules")}
  <h2>Method x Task Heatmaps</h2>
  <div class="grid">
    <figure><img src="{rel['heatmap_main_ndcg_top5']}"><figcaption>Main methods: thresholded-gain NDCG@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_main_precision_top5']}"><figcaption>Main methods: Precision@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_main_physical_top5']}"><figcaption>Main methods: Mean Physical Match@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_main_affective_top5']}"><figcaption>Main methods: Mean Affective Match@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_all_ndcg_top5']}"><figcaption>All methods including ablations: thresholded-gain NDCG@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_all_physical_top5']}"><figcaption>All methods including ablations: Mean Physical Match@5 by task.</figcaption></figure>
    <figure><img src="{rel['heatmap_all_affective_top5']}"><figcaption>All methods including ablations: Mean Affective Match@5 by task.</figcaption></figure>
    <figure><img src="{rel['radar_main_ndcg_top20']}"><figcaption>Task profile for main methods using thresholded-gain NDCG@20.</figcaption></figure>
  </div>
</body>
</html>
"""
    out = dashboard_dir / "index.html"
    out.write_text(text, encoding="utf-8")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final annotated evaluation dashboard.")
    parser.add_argument(
        "--final_root",
        type=str,
        default="3_Rerank/Rerank_final/Final_Ranking_Tables",
        help="Root containing final per-query ranking tables.",
    )
    parser.add_argument(
        "--labels_glob",
        type=str,
        default="Results/ZQ/responses_ZQ_*.csv",
        help="Glob(s) for annotation CSVs. Use ';' or ',' to pass multiple patterns.",
    )
    parser.add_argument(
        "--name_file",
        type=str,
        default="Results/name.txt",
        help="Method display-name mapping. Used as documentation check.",
    )
    parser.add_argument(
        "--dashboard_dir",
        type=str,
        default="5_Evaluation_Annotated/outputs/ZQ_final_dashboard",
        help="Output directory for tables, plots, and HTML dashboard.",
    )
    parser.add_argument(
        "--task_vis_file",
        type=str,
        default=None,
        help="Optional CSV mapping Query_ID to Vis_ID for task display in tables and plots.",
    )
    parser.add_argument("--success_threshold", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    final_root = Path(args.final_root)
    dashboard_dir = Path(args.dashboard_dir)
    dashboard_dir.mkdir(parents=True, exist_ok=True)

    # The current method labels intentionally match Results/name.txt.
    load_name_mapping(Path(args.name_file))
    load_task_vis_mapping(Path(args.task_vis_file) if args.task_vis_file else None)
    labels = load_label_pool(args.labels_glob)
    rankings = load_final_rankings(final_root, labels)
    rankings.to_csv(dashboard_dir / "final_rankings_with_labels.csv", index=False, encoding="utf-8-sig")

    task_metrics, summary = build_metric_tables(rankings, args.success_threshold)
    cumulative = build_cumulative(rankings, args.success_threshold)
    write_tables(task_metrics, summary, cumulative, dashboard_dir)
    plot_paths = plot_outputs(task_metrics, cumulative, dashboard_dir)
    html_path = build_html(summary, dashboard_dir, plot_paths, args.labels_glob)
    print(f"[OK] final dashboard -> {html_path}")


if __name__ == "__main__":
    main()
