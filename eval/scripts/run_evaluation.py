"""
Evaluate human-annotated pooled response CSVs (Questionnaire_SVI output).

Each input file should contain per-candidate labels and per-method *_rank columns.
Outputs metrics tables, long-format CSVs, and plots under --out_dir.

Examples (PowerShell, from repo root):

  python 5_Evaluation_Annotated/run_evaluation.py `
    --responses_csv Results/responses_CZQ_A1.csv `
    --out_dir 5_Evaluation_Annotated/outputs/A1

  python 5_Evaluation_Annotated/run_evaluation.py `
    --responses_glob "Results/*_responses_*.csv" `
    --out_root 5_Evaluation_Annotated/outputs
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method_config import discover_methods, resolve_label_column  # noqa: E402
from metrics import (  # noqa: E402
    build_cumulative_table,
    evaluate_method_at_k,
    subset_for_method,
)
from plots import generate_all_plots  # noqa: E402

DEFAULT_CUTOFFS = [5, 10, 20]

EVAL_COLUMNS_ORDER = [
    "query_id",
    "query_type",
    "annotator_id",
    "method_id",
    "method",
    "rank_col",
    "eval_at_k",
    "k",
    "mean_overall",
    "mean_overall_ci_low",
    "mean_overall_ci_high",
    "success_count",
    "success_rate",
    "success_rate_ci_low",
    "success_rate_ci_high",
    "strong_success_count",
    "strong_success_rate",
    "strong_success_rate_ci_low",
    "strong_success_rate_ci_high",
    "ndcg_overall",
    "mean_physical",
    "mean_affective",
    "physical_success_rate",
    "affective_success_rate",
    "ndcg_physical",
    "ndcg_affective",
]


def infer_query_id(df: pd.DataFrame, path: Path) -> str:
    if "query_id" in df.columns:
        ids = df["query_id"].dropna().astype(str).str.strip()
        ids = ids[ids != ""]
        if len(ids):
            return ids.iloc[0]
    stem = path.stem
    if "_responses" in stem.lower():
        return stem.split("_responses")[0]
    return stem


def load_responses(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    label_cols = {
        "overall": resolve_label_column(df, "overall"),
        "physical": resolve_label_column(df, "physical"),
        "affective": resolve_label_column(df, "affective"),
    }
    for col in label_cols.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[label_cols["overall"]]).copy()
    return df, label_cols


def run_single_query(
    responses_csv: Path,
    out_dir: Path,
    cutoffs: list[int],
    success_threshold: int = 3,
    cumulative_top_k: int | None = None,
    n_boot: int = 5000,
    make_plots: bool = True,
) -> pd.DataFrame:
    df, label_cols = load_responses(responses_csv)
    query_id = infer_query_id(df, responses_csv)
    query_type = None
    if "query_type" in df.columns and df["query_type"].notna().any():
        query_type = str(df["query_type"].dropna().iloc[0])
    annotator_id = None
    if "annotator_id" in df.columns and df["annotator_id"].notna().any():
        annotator_id = str(df["annotator_id"].dropna().iloc[0])

    methods = discover_methods(df)
    if not methods:
        raise ValueError(f"No *_rank columns found in {responses_csv}")

    for spec in methods:
        df[spec.rank_col] = pd.to_numeric(df[spec.rank_col], errors="coerce")

    out_dir.mkdir(parents=True, exist_ok=True)
    cum_k = cumulative_top_k or max(cutoffs)

    all_eval_rows: list[dict] = []
    per_k_frames: dict[int, list[dict]] = {k: [] for k in cutoffs}

    for eval_at_k in cutoffs:
        for spec in methods:
            sub = subset_for_method(df, spec, eval_at_k, label_cols)
            if len(sub) == 0:
                print(f"[WARN] {query_id} | {spec.label}: no rows at top-{eval_at_k}")
                continue
            metrics = evaluate_method_at_k(
                sub,
                spec,
                label_cols,
                eval_at_k,
                success_threshold=success_threshold,
                n_boot=n_boot,
            )
            metrics["query_id"] = query_id
            metrics["query_type"] = query_type
            metrics["annotator_id"] = annotator_id
            per_k_frames[eval_at_k].append(metrics)
            all_eval_rows.append(metrics)

    for eval_at_k, rows in per_k_frames.items():
        if not rows:
            continue
        k_df = pd.DataFrame(rows)
        k_df = k_df[[c for c in EVAL_COLUMNS_ORDER if c in k_df.columns]]
        k_path = out_dir / f"single_query_eval_top{eval_at_k}.csv"
        k_df.to_csv(k_path, index=False, encoding="utf-8-sig")
        print(f"[OK] {k_path}")

    cutoff_long = pd.DataFrame(all_eval_rows)
    cutoff_long = cutoff_long[[c for c in EVAL_COLUMNS_ORDER if c in cutoff_long.columns]]
    cutoff_path = out_dir / "cutoff_metrics_long.csv"
    cutoff_long.to_csv(cutoff_path, index=False, encoding="utf-8-sig")
    print(f"[OK] {cutoff_path}")

    cum_parts = []
    overall_col = label_cols["overall"]
    for spec in methods:
        cum_parts.append(
            build_cumulative_table(
                df,
                spec,
                overall_col,
                top_k=cum_k,
                success_threshold=success_threshold,
            )
        )
    cumulative_long = pd.concat(cum_parts, ignore_index=True)
    cumulative_long["query_id"] = query_id
    cum_path = out_dir / "cumulative_success_long.csv"
    cumulative_long.to_csv(cum_path, index=False, encoding="utf-8-sig")
    print(f"[OK] {cum_path}")

    meta = pd.DataFrame(
        [
            {
                "query_id": query_id,
                "query_type": query_type,
                "annotator_id": annotator_id,
                "responses_csv": str(responses_csv.resolve()),
                "n_annotated": len(df),
                "n_methods": len(methods),
                "cutoffs": ",".join(str(k) for k in cutoffs),
                "success_threshold": success_threshold,
            }
        ]
    )
    meta.to_csv(out_dir / "run_metadata.csv", index=False, encoding="utf-8-sig")

    if make_plots and len(cutoff_long):
        generate_all_plots(
            out_dir,
            cutoff_long,
            cumulative_long,
            cutoffs=cutoffs,
            success_threshold=success_threshold,
        )
        print(f"[OK] plots -> {out_dir / 'plots'}")

    return cutoff_long


def run_batch(
    paths: list[Path],
    out_root: Path,
    **kwargs,
) -> pd.DataFrame:
    combined = []
    for path in paths:
        query_id = infer_query_id(pd.read_csv(path, nrows=5), path)
        out_dir = out_root / query_id
        print(f"\n=== Evaluating {path.name} -> {out_dir} ===")
        long_df = run_single_query(path, out_dir, **kwargs)
        combined.append(long_df)

    if not combined:
        return pd.DataFrame()

    all_df = pd.concat(combined, ignore_index=True)
    all_path = out_root / "all_queries_cutoff_long.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print(f"\n[OK] combined -> {all_path}")
    return all_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate annotated SVI response CSVs.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--responses_csv", type=str, help="Single annotated responses CSV.")
    src.add_argument(
        "--responses_glob",
        type=str,
        help='Batch glob, e.g. "Results/*_responses_*.csv".',
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        help="Output directory for a single --responses_csv run.",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default=str(ROOT / "outputs"),
        help="Root output directory for --responses_glob (subfolder per query_id).",
    )
    parser.add_argument(
        "--cutoffs",
        type=str,
        default="5,10,20",
        help="Comma-separated top-k cutoffs, e.g. 5,10,20.",
    )
    parser.add_argument(
        "--success_threshold",
        type=int,
        default=3,
        help="overall_match >= threshold counts as success.",
    )
    parser.add_argument(
        "--cumulative_top_k",
        type=int,
        default=None,
        help="Max rank for cumulative curves (default: max cutoff).",
    )
    parser.add_argument("--n_boot", type=int, default=5000, help="Bootstrap iterations.")
    parser.add_argument("--no_plots", action="store_true", help="Skip matplotlib plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cutoffs = [int(x.strip()) for x in args.cutoffs.split(",") if x.strip()]
    if not cutoffs:
        raise ValueError("--cutoffs must list at least one integer.")

    common = dict(
        cutoffs=cutoffs,
        success_threshold=args.success_threshold,
        cumulative_top_k=args.cumulative_top_k,
        n_boot=args.n_boot,
        make_plots=not args.no_plots,
    )

    if args.responses_csv:
        path = Path(args.responses_csv)
        if not path.is_file():
            raise FileNotFoundError(path)
        out_dir = Path(args.out_dir) if args.out_dir else ROOT / "outputs" / infer_query_id(
            pd.read_csv(path, nrows=5), path
        )
        run_single_query(path, out_dir, **common)
        return

    paths = sorted(Path(p) for p in glob.glob(args.responses_glob))
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise FileNotFoundError(f"No files matched: {args.responses_glob}")
    run_batch(paths, Path(args.out_root), **common)


if __name__ == "__main__":
    main()
