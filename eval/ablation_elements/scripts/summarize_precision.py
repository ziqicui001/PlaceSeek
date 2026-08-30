#python 8_Ablation_SemanticGrounded/scripts/summarize_precision.py `
#  --annotations_csv 8_Ablation_SemanticGrounded/annotations/bench_annotation_sheet.xlsx `
#  --output_csv 8_Ablation_SemanticGrounded/metrics/bench_precision_summary.xlsx `
#  --k_values 5 10 20 `
#  --positive_threshold 1

"""
Summarize Precision@K from a filled manual annotation sheet.

By default, labels 3 and 4 are treated as successful matches:
  1 = not match
  2 = may not match
  3 = probably match
  4 = absolutely match

Example:
  python 8_Ablation_SemanticGrounded/scripts/summarize_precision.py --k_values 5 10 20
"""

# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
ABLATION_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_ANNOTATIONS = ABLATION_ROOT / "annotations" / "semantic_grounded_annotation_sheet.csv"
DEFAULT_OUTPUT = ABLATION_ROOT / "metrics" / "precision_summary.csv"


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path, engine="openpyxl")
        except ImportError as exc:
            raise ImportError("Reading Excel requires openpyxl. Install it in this environment first.") from exc
    return pd.read_csv(path)


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            df.to_excel(path, index=False, engine="openpyxl")
        except ImportError as exc:
            raise ImportError("Writing Excel requires openpyxl. Install it in this environment first.") from exc
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Precision@K for Semantic Grounded ablation.")
    parser.add_argument("--annotations_csv", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--output_csv", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--k_values", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--positive_threshold", type=float, default=3.0)
    args = parser.parse_args()

    df = read_table(Path(args.annotations_csv))
    required = {"element", "method", "rank", "human_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df["human_label"] = pd.to_numeric(df["human_label"], errors="coerce")
    df = df.dropna(subset=["rank", "human_label"])
    df["is_match"] = df["human_label"] >= args.positive_threshold

    rows = []
    for (element, method), group in df.groupby(["element", "method"], sort=True):
        group = group.sort_values("rank")
        for k in args.k_values:
            top = group[group["rank"] <= k]
            if len(top) == 0:
                precision = None
                matches = 0
            else:
                matches = int(top["is_match"].sum())
                precision = matches / float(len(top))
            rows.append(
                {
                    "element": element,
                    "method": method,
                    "k": k,
                    "annotated_count": int(len(top)),
                    "matched_count": matches,
                    "precision_at_k": precision,
                }
            )

    out_df = pd.DataFrame(rows)
    output_csv = Path(args.output_csv)
    write_table(out_df, output_csv)
    print(f"[OK] Wrote precision summary: {output_csv}")


if __name__ == "__main__":
    main()
