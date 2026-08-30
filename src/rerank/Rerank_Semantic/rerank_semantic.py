"""
Generic semantic reranker for PlaceSeek physical-evidence results.

It can be used after the Semantic Grounded Module in either:
  - ablation experiments, e.g. 8_Ablation_SemanticGrounded/results/**/ranking.csv
  - the main PlaceSeek pipeline, after CLIP + DINO + Qwen verification.

The script preserves the original rows, adds comparable rank columns, and writes
the output sorted by the selected final rank.

Examples:
  python 3_Rerank/Rerank_Semantic/rerank_semantic.py ^
    --input_csv 8_Ablation_SemanticGrounded/results/bench/clip_dino_qwen/ranking.csv ^
    --output_csv 8_Ablation_SemanticGrounded/results/bench/clip_dino_qwen/ranking_reranked.csv

  python 3_Rerank/Rerank_Semantic/rerank_semantic.py ^
    --input_root 8_Ablation_SemanticGrounded/results ^
    --output_name ranking_reranked.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


CLIP_SCORE_CANDIDATES = [
    "clip_best_view_score",
    "best_view_score",
    "score_bank_top2mean",
    "score",
]
DINO_SCORE_CANDIDATES = ["dino_max_score", "qwen_main_bbox_score"]
DINO_COUNT_CANDIDATES = ["dino_num_boxes", "dino_count_at_box_threshold"]
QWEN_LABEL_CANDIDATES = ["qwen_is_target", "qwen_is_bench"]
QWEN_CONFIDENCE_CANDIDATES = ["qwen_confidence"]


def detect_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def numeric_series(df: pd.DataFrame, col: str | None, default: float = 0.0) -> pd.Series:
    if col is None:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def normalize_qwen_label(value) -> str:
    if pd.isna(value):
        return "missing"
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1", "target", "match"}:
        return "yes"
    if text in {"uncertain", "maybe", "unknown", "ambiguous"}:
        return "uncertain"
    if text in {"no", "n", "false", "0", "not_target", "not match", "not_match"}:
        return "no"
    return "missing"


def assign_rank(df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> pd.Series:
    sorted_idx = df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index
    return pd.Series(range(1, len(sorted_idx) + 1), index=sorted_idx).reindex(df.index).astype(int)


def choose_final_rank_col(df: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        mapping = {
            "clip": "clip_rank",
            "dino": "dino_rank",
            "qwen": "qwen_rank",
        }
        return mapping[requested]

    if "qwen_rank" in df.columns:
        return "qwen_rank"
    if "dino_rank" in df.columns:
        return "dino_rank"
    return "clip_rank"


def add_semantic_ranks(df: pd.DataFrame, final_mode: str = "auto") -> pd.DataFrame:
    out = df.copy()

    if "rank" in out.columns and "original_rank" not in out.columns:
        out["original_rank"] = out["rank"]

    clip_score_col = detect_col(out, CLIP_SCORE_CANDIDATES)
    dino_score_col = detect_col(out, DINO_SCORE_CANDIDATES)
    dino_count_col = detect_col(out, DINO_COUNT_CANDIDATES)
    qwen_label_col = detect_col(out, QWEN_LABEL_CANDIDATES)
    qwen_conf_col = detect_col(out, QWEN_CONFIDENCE_CANDIDATES)

    out["_clip_score_sort"] = numeric_series(out, clip_score_col, default=0.0)
    out["clip_rank"] = assign_rank(out, ["_clip_score_sort"], [False])

    has_dino = dino_score_col is not None or dino_count_col is not None
    if has_dino:
        out["_dino_score_sort"] = numeric_series(out, dino_score_col, default=0.0)
        out["_dino_count_sort"] = numeric_series(out, dino_count_col, default=0.0)
        out["_has_dino_bbox_sort"] = (out["_dino_count_sort"] > 0).astype(int)
        out["dino_rank"] = assign_rank(
            out,
            ["_has_dino_bbox_sort", "_dino_score_sort", "_dino_count_sort", "_clip_score_sort"],
            [False, False, False, False],
        )

    has_qwen = qwen_label_col is not None or qwen_conf_col is not None
    if has_qwen:
        if qwen_label_col is None:
            out["_qwen_label_norm"] = "missing"
        else:
            out["_qwen_label_norm"] = out[qwen_label_col].apply(normalize_qwen_label)

        # Semantic validity gate: yes > uncertain > no > missing.
        out["_qwen_label_order_sort"] = out["_qwen_label_norm"].map(
            {"yes": 3, "uncertain": 2, "no": 1, "missing": 0}
        ).fillna(0)
        out["_qwen_conf_sort"] = numeric_series(out, qwen_conf_col, default=0.0)

        if "_dino_score_sort" not in out.columns:
            out["_dino_score_sort"] = 0.0
        if "_dino_count_sort" not in out.columns:
            out["_dino_count_sort"] = 0.0

        out["qwen_rank"] = assign_rank(
            out,
            [
                "_qwen_label_order_sort",
                "_qwen_conf_sort",
                "_dino_score_sort",
                "_dino_count_sort",
                "_clip_score_sort",
            ],
            [False, False, False, False, False],
        )

    final_rank_col = choose_final_rank_col(out, final_mode)
    if final_rank_col not in out.columns:
        raise ValueError(f"Requested final rank '{final_rank_col}' cannot be computed from available columns.")

    out["final_rank"] = out[final_rank_col]
    out["semantic_rerank_mode"] = final_rank_col.replace("_rank", "")

    helper_cols = [col for col in out.columns if col.startswith("_")]
    out = out.drop(columns=helper_cols, errors="ignore")
    out = out.sort_values("final_rank", ascending=True, kind="mergesort").reset_index(drop=True)

    leading_cols = [
        col
        for col in ["final_rank", "clip_rank", "dino_rank", "qwen_rank", "original_rank", "semantic_rerank_mode"]
        if col in out.columns
    ]
    remaining_cols = [col for col in out.columns if col not in leading_cols]
    return out[leading_cols + remaining_cols]


def rerank_one(input_csv: Path, output_csv: Path, final_mode: str) -> None:
    df = pd.read_csv(input_csv)
    out = add_semantic_ranks(df, final_mode=final_mode)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] {input_csv} -> {output_csv} ({len(out)} rows)")


def iter_ranking_csvs(input_root: Path, input_name: str, output_name: str) -> list[Path]:
    files = sorted(input_root.rglob(input_name))
    return [path for path in files if path.name != output_name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add CLIP/DINO/Qwen semantic rerank columns to PlaceSeek CSVs.")
    parser.add_argument("--input_csv", help="Single CSV to rerank.")
    parser.add_argument("--output_csv", help="Output CSV for --input_csv.")
    parser.add_argument("--input_root", help="Process every matching CSV under this root.")
    parser.add_argument("--input_name", default="ranking.csv", help="File name to process under --input_root.")
    parser.add_argument("--output_name", default="ranking_reranked.csv", help="Output name for --input_root mode.")
    parser.add_argument(
        "--final_mode",
        default="auto",
        choices=["auto", "clip", "dino", "qwen"],
        help="Which rank becomes final_rank. auto uses qwen if available, else dino, else clip.",
    )
    args = parser.parse_args()

    if bool(args.input_csv) == bool(args.input_root):
        raise ValueError("Pass exactly one of --input_csv or --input_root.")

    if args.input_csv:
        input_csv = Path(args.input_csv)
        output_csv = Path(args.output_csv) if args.output_csv else input_csv.with_name("ranking_reranked.csv")
        rerank_one(input_csv, output_csv, args.final_mode)
        return

    input_root = Path(args.input_root)
    files = iter_ranking_csvs(input_root, args.input_name, args.output_name)
    if not files:
        raise FileNotFoundError(f"No {args.input_name} files found under: {input_root}")

    for input_csv in files:
        rerank_one(input_csv, input_csv.with_name(args.output_name), args.final_mode)


if __name__ == "__main__":
    main()
