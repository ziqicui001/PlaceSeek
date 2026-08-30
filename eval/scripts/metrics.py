"""Ranking metrics for human-annotated retrieval evaluation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from method_config import MethodSpec, resolve_label_column


def dcg_at_k(relevances: np.ndarray) -> float:
    rel = np.asarray(relevances, dtype=float)
    if len(rel) == 0:
        return np.nan
    discounts = np.log2(np.arange(2, len(rel) + 2))
    gains = 2**rel - 1
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevances: np.ndarray) -> float:
    rel = np.asarray(relevances, dtype=float)
    if len(rel) == 0:
        return np.nan
    dcg = dcg_at_k(rel)
    idcg = dcg_at_k(np.sort(rel)[::-1])
    if idcg == 0:
        return np.nan
    return float(dcg / idcg)


def bootstrap_ci(
    values: np.ndarray,
    metric_func: Callable[[np.ndarray], float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(random_state)
    stats = []
    n = len(arr)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(metric_func(arr[idx]))
    lower = float(np.percentile(stats, 100 * (alpha / 2)))
    upper = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return lower, upper


def metric_mean(x: np.ndarray) -> float:
    return float(np.mean(x))


def metric_success(x: np.ndarray, threshold: float = 3) -> float:
    return float(np.mean(x >= threshold))


def subset_for_method(
    df: pd.DataFrame,
    spec: MethodSpec,
    eval_at_k: int,
    label_cols: dict[str, str],
) -> pd.DataFrame:
    sub = df[df[spec.rank_col].notna()].copy()
    sub[spec.rank_col] = pd.to_numeric(sub[spec.rank_col], errors="coerce")
    sub = sub[sub[spec.rank_col] <= eval_at_k].copy()
    sub = sub.sort_values(spec.rank_col, ascending=True)
    for col in label_cols.values():
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    return sub


def evaluate_method_at_k(
    sub: pd.DataFrame,
    spec: MethodSpec,
    label_cols: dict[str, str],
    eval_at_k: int,
    success_threshold: int = 3,
    n_boot: int = 5000,
) -> dict:
    overall_col = label_cols["overall"]
    physical_col = label_cols["physical"]
    affective_col = label_cols["affective"]

    overall = sub[overall_col].astype(float).to_numpy()
    physical = sub[physical_col].astype(float).to_numpy()
    affective = sub[affective_col].astype(float).to_numpy()

    result: dict = {
        "method_id": spec.method_id,
        "method": spec.label,
        "rank_col": spec.rank_col,
        "eval_at_k": eval_at_k,
        "k": int(len(sub)),
        "mean_overall": float(np.mean(overall)) if len(overall) else np.nan,
        "success_count": int(np.sum(overall >= success_threshold)),
        "success_rate": float(np.mean(overall >= success_threshold)) if len(overall) else np.nan,
        "strong_success_count": int(np.sum(overall == 4)),
        "strong_success_rate": float(np.mean(overall == 4)) if len(overall) else np.nan,
        "ndcg_overall": float(ndcg_at_k(overall)),
        "mean_physical": float(np.mean(physical)) if len(physical) else np.nan,
        "mean_affective": float(np.mean(affective)) if len(affective) else np.nan,
        "physical_success_rate": float(np.mean(physical >= success_threshold)) if len(physical) else np.nan,
        "affective_success_rate": float(np.mean(affective >= success_threshold)) if len(affective) else np.nan,
        "ndcg_physical": float(ndcg_at_k(physical)),
        "ndcg_affective": float(ndcg_at_k(affective)),
    }

    lo, hi = bootstrap_ci(overall, metric_mean, n_boot=n_boot)
    result["mean_overall_ci_low"] = lo
    result["mean_overall_ci_high"] = hi

    lo, hi = bootstrap_ci(overall, lambda x: metric_success(x, success_threshold), n_boot=n_boot)
    result["success_rate_ci_low"] = lo
    result["success_rate_ci_high"] = hi

    lo, hi = bootstrap_ci(overall, lambda x: metric_success(x, 4), n_boot=n_boot)
    result["strong_success_rate_ci_low"] = lo
    result["strong_success_rate_ci_high"] = hi

    return result


def build_cumulative_table(
    df: pd.DataFrame,
    spec: MethodSpec,
    overall_col: str,
    top_k: int = 20,
    success_threshold: int = 3,
) -> pd.DataFrame:
    sub = df[df[spec.rank_col].notna()].copy()
    sub[spec.rank_col] = pd.to_numeric(sub[spec.rank_col], errors="coerce")
    sub = sub[sub[spec.rank_col] <= top_k].copy()
    sub = sub.sort_values(spec.rank_col, ascending=True)

    if len(sub) == 0:
        return pd.DataFrame(
            columns=[
                "method_id",
                "method",
                "rank",
                "overall_match",
                "success",
                "cumulative_success_count",
                "cumulative_success_rate",
            ]
        )

    sub["overall_match"] = pd.to_numeric(sub[overall_col], errors="coerce")
    sub["success"] = (sub["overall_match"] >= success_threshold).astype(int)
    sub = sub[[spec.rank_col, "overall_match", "success"]].rename(columns={spec.rank_col: "rank"})
    sub["rank"] = sub["rank"].astype(int)

    full = pd.DataFrame({"rank": np.arange(1, top_k + 1)})
    sub = full.merge(sub, on="rank", how="left")
    sub["success"] = sub["success"].fillna(0).astype(int)
    sub["cumulative_success_count"] = sub["success"].cumsum()
    sub["cumulative_success_rate"] = sub["cumulative_success_count"] / sub["rank"]
    sub["method_id"] = spec.method_id
    sub["method"] = spec.label
    return sub[
        [
            "method_id",
            "method",
            "rank",
            "overall_match",
            "success",
            "cumulative_success_count",
            "cumulative_success_rate",
        ]
    ]
