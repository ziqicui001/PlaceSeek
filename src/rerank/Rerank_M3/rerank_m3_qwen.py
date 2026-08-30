#python 3_Rerank/Rerank_M3/rerank_m3_qwen.py `
#  --input_csv "0_M3_Qwen3/M3_Results/M4/m4_qwen_judged.csv" `
#  --output_csv "3_Rerank/Rerank_M3/M3_Results/M4/m4_m3_qwen_reranked.csv"

"""
Generic Qwen-based reranker for the M3 baseline.

M3 baseline definition:
  1. CLIP retrieves candidates for the original full query.
  2. Qwen3 judges each candidate image against the same full query.
  3. This script converts Qwen3 judgment fields into a transparent final rank.

Recommended ranking order:
  qwen_match_label desc
  qwen_rankworthiness_score desc
  qwen_combination_match_score desc
  qwen_physical_match_score desc
  qwen_affective_match_score desc
  qwen_overall_score desc
  qwen_certainty_score desc
  qwen_contradiction_score asc
  score_bank_top2mean desc

The original CLIP `rank` is preserved as `m3_clip_rank`; the new Qwen-based rank
is written as both `m3_qwen_rank` and `final_rank`.

Examples:
  python 3_Rerank/Rerank_M3/rerank_m3_qwen.py ^
    --input_csv 0_M3_Qwen3/M3_Results/M2/m2_qwen_judged.csv ^
    --output_csv 3_Rerank/Rerank_M3/M3_Results/M2/m2_m3_qwen_reranked.csv

  python 3_Rerank/Rerank_M3/rerank_m3_qwen.py ^
    --input_root 0_M3_Qwen3/M3_Results ^
    --output_root 3_Rerank/Rerank_M3/M3_Results
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable


MATCH_LABEL_CANDIDATES = ["qwen_match_label", "match_label"]
RANKWORTHINESS_CANDIDATES = ["qwen_rankworthiness_score", "rankworthiness_score"]
COMBINATION_CANDIDATES = ["qwen_combination_match_score", "combination_match_score"]
PHYSICAL_CANDIDATES = ["qwen_physical_match_score", "physical_match_score"]
AFFECTIVE_CANDIDATES = ["qwen_affective_match_score", "affective_match_score"]
ACTIVITY_CANDIDATES = ["qwen_activity_support_score", "activity_support_score"]
OVERALL_CANDIDATES = ["qwen_overall_score", "overall_score"]
CERTAINTY_CANDIDATES = ["qwen_certainty_score", "certainty_score"]
CONTRADICTION_CANDIDATES = ["qwen_contradiction_score", "contradiction_score"]
CLIP_SCORE_CANDIDATES = [
    "score_bank_top2mean",
    "clip_score_bank_top2mean",
    "clip_best_view_score",
    "best_view_score",
    "score_best",
    "score",
]


def detect_col(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
    available = set(fieldnames)
    for col in candidates:
        if col in available:
            return col
    return None


def to_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        number = float(text)
    except Exception:
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def normalize_score(value, default: float = 0.0) -> float:
    """Normalize mixed 0-1 and 0-100 Qwen score fields to 0-1."""
    score = to_float(value, default=default)
    if score > 1.0:
        score = score / 100.0
    return max(0.0, min(1.0, score))


def normalize_match_label(value) -> int:
    if value is None:
        return 0
    text = str(value).strip().lower()
    if text in {"1", "1.0", "yes", "y", "true", "match", "matched", "target"}:
        return 1
    if text in {"0", "0.0", "no", "n", "false", "not_match", "not match", "nonmatch"}:
        return 0
    return 1 if normalize_score(value, default=0.0) >= 0.5 else 0


def add_column_once(fieldnames: list[str], col: str) -> None:
    if col not in fieldnames:
        fieldnames.append(col)


def leading_columns(fieldnames: list[str]) -> list[str]:
    preferred = [
        "final_rank",
        "m3_qwen_rank",
        "m3_clip_rank",
        "m3_rerank_mode",
        "m3_rank_columns_used",
    ]
    return [col for col in preferred if col in fieldnames]


def detect_ranking_columns(fieldnames: list[str]) -> dict[str, str | None]:
    return {
        "match_label": detect_col(fieldnames, MATCH_LABEL_CANDIDATES),
        "rankworthiness": detect_col(fieldnames, RANKWORTHINESS_CANDIDATES),
        "combination": detect_col(fieldnames, COMBINATION_CANDIDATES),
        "physical": detect_col(fieldnames, PHYSICAL_CANDIDATES),
        "affective": detect_col(fieldnames, AFFECTIVE_CANDIDATES),
        "activity": detect_col(fieldnames, ACTIVITY_CANDIDATES),
        "overall": detect_col(fieldnames, OVERALL_CANDIDATES),
        "certainty": detect_col(fieldnames, CERTAINTY_CANDIDATES),
        "contradiction": detect_col(fieldnames, CONTRADICTION_CANDIDATES),
        "clip_score": detect_col(fieldnames, CLIP_SCORE_CANDIDATES),
    }


def sort_key(row: dict[str, str], cols: dict[str, str | None]) -> tuple:
    return (
        -normalize_match_label(row.get(cols["match_label"] or "")),
        -normalize_score(row.get(cols["rankworthiness"] or "")),
        -normalize_score(row.get(cols["combination"] or "")),
        -normalize_score(row.get(cols["physical"] or "")),
        -normalize_score(row.get(cols["affective"] or "")),
        -normalize_score(row.get(cols["overall"] or "")),
        -normalize_score(row.get(cols["certainty"] or "")),
        normalize_score(row.get(cols["contradiction"] or "")),
        -to_float(row.get(cols["clip_score"] or "")),
    )


def describe_columns(cols: dict[str, str | None]) -> str:
    parts = [f"{key}={value or ''}" for key, value in cols.items()]
    return "; ".join(parts)


def rerank_rows(rows: list[dict[str, str]], fieldnames: list[str]) -> tuple[list[dict[str, str]], list[str], dict[str, str | None]]:
    cols = detect_ranking_columns(fieldnames)
    required = ["match_label", "rankworthiness", "combination"]
    missing = [name for name in required if cols[name] is None]
    if missing:
        raise ValueError(f"Missing required M3 Qwen columns: {missing}")

    out_rows = [dict(row) for row in rows]
    out_fieldnames = list(fieldnames)

    for col in ["final_rank", "m3_qwen_rank", "m3_clip_rank", "m3_rerank_mode", "m3_rank_columns_used"]:
        add_column_once(out_fieldnames, col)

    columns_used = describe_columns(cols)
    sorted_rows = sorted(out_rows, key=lambda row: sort_key(row, cols))
    for idx, row in enumerate(sorted_rows, start=1):
        row["final_rank"] = str(idx)
        row["m3_qwen_rank"] = str(idx)
        row["m3_clip_rank"] = row.get("rank", "")
        row["m3_rerank_mode"] = "qwen_gate_rankworthiness"
        row["m3_rank_columns_used"] = columns_used

    front_cols = leading_columns(out_fieldnames)
    ordered_fieldnames = front_cols + [col for col in out_fieldnames if col not in front_cols]
    return sorted_rows, ordered_fieldnames, cols


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rerank_one(input_csv: Path, output_csv: Path) -> None:
    rows, fieldnames = read_csv(input_csv)
    out_rows, out_fieldnames, cols = rerank_rows(rows, fieldnames)
    write_csv(output_csv, out_rows, out_fieldnames)
    print(f"[OK] {input_csv} -> {output_csv} ({len(out_rows)} rows)")
    print(f"[INFO] columns used: {describe_columns(cols)}")


def iter_input_csvs(input_root: Path, input_name: str) -> list[Path]:
    return sorted(input_root.rglob(input_name))


def default_batch_output_path(input_csv: Path, input_root: Path, output_root: Path, output_name: str) -> Path:
    relative = input_csv.relative_to(input_root)
    return output_root / relative.parent / output_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank M3 Qwen3 baseline CSVs using Qwen judgment fields.")
    parser.add_argument("--input_csv", help="Single M3 qwen_judged CSV.")
    parser.add_argument("--output_csv", help="Output CSV for --input_csv.")
    parser.add_argument("--input_root", help="Batch process matching CSVs under this root.")
    parser.add_argument("--output_root", help="Output root for --input_root mode.")
    parser.add_argument("--input_name", default="*_qwen_judged.csv", help="Glob file name for batch mode.")
    parser.add_argument("--output_name", default="m3_qwen_reranked.csv", help="Output file name for batch mode.")
    args = parser.parse_args()

    if bool(args.input_csv) == bool(args.input_root):
        raise ValueError("Pass exactly one of --input_csv or --input_root.")

    if args.input_csv:
        input_csv = Path(args.input_csv)
        output_csv = Path(args.output_csv) if args.output_csv else input_csv.with_name("m3_qwen_reranked.csv")
        rerank_one(input_csv, output_csv)
        return

    input_root = Path(args.input_root)
    output_root = Path(args.output_root) if args.output_root else input_root
    files = iter_input_csvs(input_root, args.input_name)
    if not files:
        raise FileNotFoundError(f"No files matching {args.input_name} under: {input_root}")

    for input_csv in files:
        output_csv = default_batch_output_path(input_csv, input_root, output_root, args.output_name)
        rerank_one(input_csv, output_csv)


if __name__ == "__main__":
    main()
