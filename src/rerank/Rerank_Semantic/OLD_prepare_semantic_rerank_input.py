# python 3_Rerank/Rerank_Semantic/prepare_semantic_rerank_input.py --input_csv 2.1_PP2CLIP/PP2CLIP_Results/M2/m5/skyscraper/m2_m5_skyscraper_pp2clip_affective_scores.csv --in_place

"""
Prepare pipeline CSVs for rerank_semantic.py without changing the generic reranker.

The semantic reranker detects a small set of canonical score column names. Some
main-pipeline CSVs use more explicit names, such as `clip_score_bank_top2mean`.
This adapter keeps every original column and appends missing canonical aliases
needed by rerank_semantic.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CANONICAL_ALIASES = {
    # rerank_semantic.py recognizes score_bank_top2mean as a CLIP score column.
    "score_bank_top2mean": ["clip_score_bank_top2mean"],
}


def prepare_rows(rows: list[dict[str, str]], fieldnames: list[str]) -> tuple[list[dict[str, str]], list[str], list[str]]:
    out_fieldnames = list(fieldnames)
    added_aliases: list[str] = []

    for canonical_col, source_candidates in CANONICAL_ALIASES.items():
        if canonical_col in out_fieldnames:
            continue

        source_col = next((col for col in source_candidates if col in fieldnames), None)
        if source_col is None:
            continue

        out_fieldnames.append(canonical_col)
        added_aliases.append(f"{canonical_col} <- {source_col}")
        for row in rows:
            row[canonical_col] = row.get(source_col, "")

    return rows, out_fieldnames, added_aliases


def main() -> None:
    parser = argparse.ArgumentParser(description="Add canonical score-column aliases before running rerank_semantic.py.")
    parser.add_argument("--input_csv", required=True, help="Input CSV from the pipeline.")
    parser.add_argument("--output_csv", help="Prepared output CSV. Defaults to *_for_semantic_rerank.csv next to input.")
    parser.add_argument("--in_place", action="store_true", help="Overwrite the input CSV directly.")
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    if args.in_place and args.output_csv:
        raise ValueError("Use either --in_place or --output_csv, not both.")

    output_csv = input_csv if args.in_place else (
        Path(args.output_csv) if args.output_csv else input_csv.with_name(f"{input_csv.stem}_for_semantic_rerank{input_csv.suffix}")
    )

    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {input_csv}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    rows, out_fieldnames, added_aliases = prepare_rows(rows, fieldnames)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] Saved: {output_csv}")
    if added_aliases:
        for alias in added_aliases:
            print(f"[INFO] Added alias: {alias}")
    else:
        print("[INFO] No aliases were needed or no known source columns were found.")


if __name__ == "__main__":
    main()
