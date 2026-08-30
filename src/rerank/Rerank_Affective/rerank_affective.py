"""
Generic affective reranker for PlaceSeek results after semantic reranking.

Recommended order:
  1. Qwen semantic validity gate: yes > uncertain > no > missing
  2. Affective alignment: s_affective_final desc
  3. Qwen confidence desc
  4. DINO physical evidence desc
  5. CLIP retrieval score desc

This script uses only the Python standard library. It preserves all input
columns, adds affective ranking columns, and writes rows sorted by the new
affective final rank.

Examples:
  python 3_Rerank/Rerank_Affective/rerank_affective.py ^
    --input_csv 3_Rerank/Rerank_Semantic/M2_m5_skyscraper/m2_m5_skyscraper_semantic_reranked.csv ^
    --output_csv 3_Rerank/Rerank_Affective/M2_m5_skyscraper/m2_m5_skyscraper_affective_reranked.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable


AFFECTIVE_SCORE_CANDIDATES = ["s_affective_final"]
QWEN_LABEL_CANDIDATES = ["qwen_is_target", "qwen_is_bench"]
QWEN_CONFIDENCE_CANDIDATES = ["qwen_confidence"]
DINO_SCORE_CANDIDATES = ["dino_max_score", "qwen_main_bbox_score"]
DINO_COUNT_CANDIDATES = ["dino_num_boxes", "dino_count_at_box_threshold"]
CLIP_SCORE_CANDIDATES = [
    "score_bank_top2mean",
    "clip_score_bank_top2mean",
    "clip_best_view_score",
    "best_view_score",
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


def normalize_qwen_label(value) -> str:
    if value is None:
        return "missing"
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1", "target", "match"}:
        return "yes"
    if text in {"uncertain", "maybe", "unknown", "ambiguous"}:
        return "uncertain"
    if text in {"no", "n", "false", "0", "not_target", "not match", "not_match"}:
        return "no"
    return "missing"


def qwen_label_order(value) -> int:
    return {"yes": 3, "uncertain": 2, "no": 1, "missing": 0}.get(normalize_qwen_label(value), 0)


def sort_key(row: dict[str, str], cols: dict[str, str | None]) -> tuple:
    return (
        -qwen_label_order(row.get(cols["qwen_label"] or "")),
        -to_float(row.get(cols["affective"] or "")),
        -to_float(row.get(cols["qwen_conf"] or "")),
        -to_float(row.get(cols["dino_score"] or "")),
        -to_float(row.get(cols["dino_count"] or "")),
        -to_float(row.get(cols["clip_score"] or "")),
    )


def leading_columns(fieldnames: list[str]) -> list[str]:
    preferred = [
        "final_rank",
        "affective_rank",
        "semantic_final_rank",
        "clip_rank",
        "dino_rank",
        "qwen_rank",
        "original_rank",
        "affective_rerank_mode",
        "previous_rerank_mode",
        "affective_score_col_used",
    ]
    return [col for col in preferred if col in fieldnames]


def add_column_once(fieldnames: list[str], col: str) -> None:
    if col not in fieldnames:
        fieldnames.append(col)


def add_affective_ranks(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    affective_score_col: str | None = None,
) -> tuple[list[dict[str, str]], list[str], dict[str, str | None]]:
    if not rows:
        return rows, fieldnames, {}

    affective_col = affective_score_col or detect_col(fieldnames, AFFECTIVE_SCORE_CANDIDATES)
    if affective_col is None:
        raise ValueError("No affective score column found. Expected s_affective_final or pass --affective_score_col.")
    if affective_col not in fieldnames:
        raise ValueError(f"Affective score column not found in CSV: {affective_col}")

    cols = {
        "affective": affective_col,
        "qwen_label": detect_col(fieldnames, QWEN_LABEL_CANDIDATES),
        "qwen_conf": detect_col(fieldnames, QWEN_CONFIDENCE_CANDIDATES),
        "dino_score": detect_col(fieldnames, DINO_SCORE_CANDIDATES),
        "dino_count": detect_col(fieldnames, DINO_COUNT_CANDIDATES),
        "clip_score": detect_col(fieldnames, CLIP_SCORE_CANDIDATES),
    }
    if cols["qwen_label"] is None and cols["qwen_conf"] is None:
        raise ValueError("No Qwen columns found. Affective rerank expects Qwen semantic-gate columns.")

    out_rows = [dict(row) for row in rows]
    out_fieldnames = list(fieldnames)

    if "final_rank" in out_fieldnames:
        add_column_once(out_fieldnames, "semantic_final_rank")
        for row in out_rows:
            if not row.get("semantic_final_rank"):
                row["semantic_final_rank"] = row.get("final_rank", "")

    if "semantic_rerank_mode" in out_fieldnames:
        add_column_once(out_fieldnames, "previous_rerank_mode")
        for row in out_rows:
            if not row.get("previous_rerank_mode"):
                row["previous_rerank_mode"] = row.get("semantic_rerank_mode", "")

    for col in ["affective_rank", "affective_rerank_mode", "affective_score_col_used"]:
        add_column_once(out_fieldnames, col)
    if "final_rank" not in out_fieldnames:
        out_fieldnames.insert(0, "final_rank")

    sorted_rows = sorted(out_rows, key=lambda row: sort_key(row, cols))
    for idx, row in enumerate(sorted_rows, start=1):
        rank = str(idx)
        row["affective_rank"] = rank
        row["final_rank"] = rank
        row["affective_rerank_mode"] = "qwen_gate_affective"
        row["affective_score_col_used"] = affective_col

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


def rerank_one(input_csv: Path, output_csv: Path, affective_score_col: str | None) -> None:
    rows, fieldnames = read_csv(input_csv)
    out_rows, out_fieldnames, cols = add_affective_ranks(rows, fieldnames, affective_score_col=affective_score_col)
    write_csv(output_csv, out_rows, out_fieldnames)
    print(f"[OK] {input_csv} -> {output_csv} ({len(out_rows)} rows)")
    print(
        "[INFO] columns used: "
        f"qwen_label={cols.get('qwen_label')}, "
        f"affective={cols.get('affective')}, "
        f"qwen_conf={cols.get('qwen_conf')}, "
        f"dino_score={cols.get('dino_score')}, "
        f"dino_count={cols.get('dino_count')}, "
        f"clip_score={cols.get('clip_score')}"
    )


def iter_input_csvs(input_root: Path, input_name: str, output_name: str) -> list[Path]:
    files = sorted(input_root.rglob(input_name))
    return [path for path in files if path.name != output_name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add affective rerank columns to PlaceSeek CSVs.")
    parser.add_argument("--input_csv", help="Single CSV to affectively rerank.")
    parser.add_argument("--output_csv", help="Output CSV for --input_csv.")
    parser.add_argument("--input_root", help="Process every matching CSV under this root.")
    parser.add_argument("--input_name", default="semantic_reranked.csv", help="File name to process under --input_root.")
    parser.add_argument("--output_name", default="affective_reranked.csv", help="Output name for --input_root mode.")
    parser.add_argument("--affective_score_col", help="Override affective score column. Default: s_affective_final.")
    args = parser.parse_args()

    if bool(args.input_csv) == bool(args.input_root):
        raise ValueError("Pass exactly one of --input_csv or --input_root.")

    if args.input_csv:
        input_csv = Path(args.input_csv)
        output_csv = Path(args.output_csv) if args.output_csv else input_csv.with_name("affective_reranked.csv")
        rerank_one(input_csv, output_csv, args.affective_score_col)
        return

    input_root = Path(args.input_root)
    files = iter_input_csvs(input_root, args.input_name, args.output_name)
    if not files:
        raise FileNotFoundError(f"No {args.input_name} files found under: {input_root}")

    for input_csv in files:
        rerank_one(input_csv, input_csv.with_name(args.output_name), args.affective_score_col)


if __name__ == "__main__":
    main()
