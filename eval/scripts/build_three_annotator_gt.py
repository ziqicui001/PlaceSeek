"""
Build agreement reports and majority-vote GT from multiple annotators.

The primary agreement and aggregation boundary is binary:
  1/2 -> not match
  3/4 -> match

For final graded labels, the binary majority decides the bucket first, then the
score is averaged only within the majority bucket. This preserves 3-vs-4 and
1-vs-2 strength while preventing a minority outlier from crossing the match
boundary by simple averaging.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from build_final_dashboard import (
    expand_label_globs,
    infer_dedupe_key,
    normalize_query_id,
)


ANNOTATORS = ["ML", "una", "ZQ", "Z01", "L01"]
LABEL_COLS = ["overall_match", "physical_match", "affective_match"]
META_COLS = ["query_text", "query_type", "physical_target_text", "affective_target_text"]
TASK_VIS_IDS: dict[str, str] = {}
TASK_ORDER: list[str] = []


def binary_match(value: float) -> int:
    return int(float(value) >= 3.0)


def set_annotators(value: str) -> None:
    global ANNOTATORS
    annotators = [part.strip() for part in value.split(",") if part.strip()]
    if len(annotators) < 2:
        raise ValueError("At least two annotators are required.")
    ANNOTATORS = annotators


def load_raw_annotations(labels_glob: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in expand_label_globs(labels_glob):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                qid = normalize_query_id(row)
                dedupe_key = infer_dedupe_key(row)
                folder_annotator = path.parent.name.strip()
                annotator_id = folder_annotator if folder_annotator in ANNOTATORS else (row.get("annotator_id") or "").strip()
                if not qid or not dedupe_key or not annotator_id:
                    continue
                item = {
                    "annotator_id": annotator_id,
                    "query_id": qid,
                    "dedupe_key": dedupe_key,
                }
                for col in LABEL_COLS:
                    item[col] = pd.to_numeric(row.get(col), errors="coerce")
                for col in META_COLS:
                    item[col] = row.get(col)
                rows.append(item)
    if not rows:
        raise FileNotFoundError(f"No label rows matched {labels_glob}")

    df = pd.DataFrame(rows)
    df = df[df["annotator_id"].isin(ANNOTATORS)].copy()
    if df.empty:
        raise ValueError(f"No rows found for annotators: {', '.join(ANNOTATORS)}")

    duplicate_counts = df.groupby(["query_id", "dedupe_key", "annotator_id"]).size()
    duplicate_counts = duplicate_counts[duplicate_counts > 1]
    if len(duplicate_counts):
        # Duplicate rows should be identical, but average numeric labels to keep
        # the downstream alignment deterministic if a repeated row appears.
        meta = df.drop_duplicates(["query_id", "dedupe_key", "annotator_id"], keep="first")[
            ["query_id", "dedupe_key", "annotator_id", *META_COLS]
        ]
        values = (
            df.groupby(["query_id", "dedupe_key", "annotator_id"], as_index=False)[LABEL_COLS]
            .mean()
        )
        df = values.merge(meta, on=["query_id", "dedupe_key", "annotator_id"], how="left")
    return df


def load_task_vis_mapping(path: Path | None) -> None:
    global TASK_ORDER, TASK_VIS_IDS
    if path is None or not path.is_file():
        TASK_ORDER = []
        TASK_VIS_IDS = {}
        return
    df = pd.read_csv(path)
    required = {"Query_ID", "Vis_ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Task vis mapping missing columns: {sorted(missing)}")
    clean = df.dropna(subset=["Query_ID", "Vis_ID"]).copy()
    TASK_ORDER = [str(qid).strip() for qid in clean["Query_ID"].tolist()]
    TASK_VIS_IDS = {
        str(row["Query_ID"]).strip(): str(row["Vis_ID"]).strip()
        for _, row in clean.iterrows()
    }


def task_label(qid: str) -> str:
    return TASK_VIS_IDS.get(qid, qid)


def fleiss_kappa(binary_matrix: pd.DataFrame) -> float:
    """Compute Fleiss' kappa for complete multi-rater binary labels."""
    values = binary_matrix.dropna().astype(int).to_numpy()
    if values.size == 0:
        return np.nan
    n_items, n_raters = values.shape
    if n_raters < 2:
        return np.nan

    counts = np.column_stack([(values == 0).sum(axis=1), (values == 1).sum(axis=1)])
    p_i = ((counts * counts).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j * p_j))
    if p_e == 1:
        return 1.0
    return float((p_bar - p_e) / (1 - p_e))


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    pairs = pd.concat([a, b], axis=1).dropna().astype(int)
    if pairs.empty:
        return np.nan
    x = pairs.iloc[:, 0].to_numpy()
    y = pairs.iloc[:, 1].to_numpy()
    observed = float(np.mean(x == y))
    p0_x = float(np.mean(x == 0))
    p1_x = float(np.mean(x == 1))
    p0_y = float(np.mean(y == 0))
    p1_y = float(np.mean(y == 1))
    expected = p0_x * p0_y + p1_x * p1_y
    if expected == 1:
        return 1.0
    return float((observed - expected) / (1 - expected))


def metric_matrix(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    tmp = df[["query_id", "dedupe_key", "annotator_id", label_col]].copy()
    tmp[f"{label_col}_binary"] = tmp[label_col].map(binary_match)
    return tmp.pivot_table(
        index=["query_id", "dedupe_key"],
        columns="annotator_id",
        values=f"{label_col}_binary",
        aggfunc="first",
    )


def agreement_for_matrix(matrix: pd.DataFrame, label_col: str, task: str | None = None) -> dict[str, object]:
    complete = matrix.dropna()
    if complete.empty:
        return {
            "scope": task or "all",
            "vis_id": task_label(task) if task else "all",
            "label": label_col,
            "items_total": int(len(matrix)),
            "items_complete": 0,
            "fleiss_kappa_binary": np.nan,
            "unanimous_rate_binary": np.nan,
            "all_match_rate": np.nan,
            "all_not_match_rate": np.nan,
        }

    values = complete.astype(int)
    row_sum = values.sum(axis=1)
    unanimous = (row_sum == 0) | (row_sum == values.shape[1])
    return {
        "scope": task or "all",
        "vis_id": task_label(task) if task else "all",
        "label": label_col,
        "items_total": int(len(matrix)),
        "items_complete": int(len(complete)),
        "fleiss_kappa_binary": fleiss_kappa(values),
        "unanimous_rate_binary": float(unanimous.mean()),
        "all_match_rate": float((row_sum == values.shape[1]).mean()),
        "all_not_match_rate": float((row_sum == 0).mean()),
    }


def build_agreement_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    task_rows = []
    pair_rows = []

    for label_col in LABEL_COLS:
        matrix = metric_matrix(df, label_col)
        summary_rows.append(agreement_for_matrix(matrix, label_col))

        task_order = TASK_ORDER or sorted(df["query_id"].unique())
        for task in task_order:
            task_df = df[df["query_id"] == task]
            if task_df.empty:
                continue
            task_matrix = metric_matrix(task_df, label_col)
            task_rows.append(agreement_for_matrix(task_matrix, label_col, task=task))

        for left, right in combinations(ANNOTATORS, 2):
            if left not in matrix.columns or right not in matrix.columns:
                continue
            pairs = matrix[[left, right]].dropna()
            if pairs.empty:
                continue
            pair_rows.append(
                {
                    "label": label_col,
                    "annotator_a": left,
                    "annotator_b": right,
                    "items": int(len(pairs)),
                    "cohen_kappa_binary": cohen_kappa(pairs[left], pairs[right]),
                    "agreement_rate_binary": float((pairs[left] == pairs[right]).mean()),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(task_rows), pd.DataFrame(pair_rows)


def majority_bucket_score(values: pd.Series) -> tuple[float, int, int, str]:
    scores = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if scores.empty:
        return np.nan, 0, 0, "missing"

    binary = scores.map(binary_match)
    n_match = int(binary.sum())
    n_not_match = int(len(binary) - n_match)
    if n_match > n_not_match:
        majority = 1
        decision = "match"
    elif n_not_match > n_match:
        majority = 0
        decision = "not_match"
    else:
        # If an even number of available annotators causes a binary tie, use the
        # mean bucket as a deterministic fallback and flag it.
        majority = int(scores.mean() >= 3.0)
        decision = "tie_match" if majority else "tie_not_match"

    majority_scores = scores[binary == majority]
    return float(majority_scores.mean()), majority, int(len(scores)), decision


def build_aggregated_gt(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(["query_id", "dedupe_key"], sort=True)
    for (qid, dedupe_key), group in grouped:
        row: dict[str, object] = {
            "annotator_id": "majority_" + "_".join(ANNOTATORS),
            "query_id": qid,
            "dedupe_key": dedupe_key,
            "num_annotators": int(group["annotator_id"].nunique()),
        }
        for label_col in LABEL_COLS:
            score, binary, count, decision = majority_bucket_score(group[label_col])
            row[label_col] = score
            row[f"{label_col}_binary"] = binary
            row[f"{label_col}_num_votes"] = count
            row[f"{label_col}_decision"] = decision

        meta = group.dropna(subset=META_COLS, how="all").head(1)
        if meta.empty:
            meta = group.head(1)
        for col in META_COLS:
            row[col] = meta.iloc[0].get(col)
        rows.append(row)

    return pd.DataFrame(rows)


def write_outputs(
    raw: pd.DataFrame,
    agreement_summary: pd.DataFrame,
    agreement_by_task: pd.DataFrame,
    pairwise: pd.DataFrame,
    aggregated: pd.DataFrame,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "raw_annotator_labels.csv", index=False, encoding="utf-8-sig")
    coverage = raw.groupby(["query_id", "annotator_id"]).size().unstack(fill_value=0)
    if TASK_ORDER:
        coverage = coverage.reindex([qid for qid in TASK_ORDER if qid in coverage.index])
    coverage.insert(0, "vis_id", [task_label(qid) for qid in coverage.index])
    coverage.to_csv(out_dir / "annotation_coverage_by_task.csv", encoding="utf-8-sig")
    agreement_summary.to_csv(out_dir / "annotation_agreement_summary.csv", index=False, encoding="utf-8-sig")
    agreement_by_task.to_csv(out_dir / "annotation_agreement_by_task.csv", index=False, encoding="utf-8-sig")
    pairwise.to_csv(out_dir / "annotation_pairwise_kappa.csv", index=False, encoding="utf-8-sig")
    aggregated.to_csv(out_dir / "aggregated_gt_labels.csv", index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build multi-annotator agreement and majority-vote GT.")
    parser.add_argument(
        "--labels_glob",
        type=str,
        default=(
            "Results/ML/responses_ML_*.csv;"
            "Results/una/responses_una_*.csv;"
            "Results/ZQ/responses_ZQ_*.csv;"
            "Results/Z01/responses_Z01_*.csv;"
            "Results/L01/responses_L01_*.csv"
        ),
        help="Glob(s) for annotation CSVs.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="5_Evaluation_Annotated/outputs/ML_una_ZQ_Z01_L01_majority_dashboard/agreement",
        help="Directory for agreement reports and aggregated GT.",
    )
    parser.add_argument(
        "--annotators",
        type=str,
        default="ML,una,ZQ,Z01,L01",
        help="Comma-separated annotator IDs, normally matching Results subfolder names.",
    )
    parser.add_argument(
        "--task_vis_file",
        type=str,
        default=None,
        help="Optional CSV mapping Query_ID to Vis_ID for task display in agreement tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    set_annotators(args.annotators)
    load_task_vis_mapping(Path(args.task_vis_file) if args.task_vis_file else None)
    raw = load_raw_annotations(args.labels_glob)
    agreement_summary, agreement_by_task, pairwise = build_agreement_tables(raw)
    aggregated = build_aggregated_gt(raw)
    write_outputs(raw, agreement_summary, agreement_by_task, pairwise, aggregated, out_dir)
    print(f"[OK] agreement reports -> {out_dir}")


if __name__ == "__main__":
    main()
