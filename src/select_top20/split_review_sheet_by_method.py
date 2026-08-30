# python 4_FindTop20/split_review_sheet_by_method.py --review_csv 4_FindTop20/outputs_physical_affective/A3_m5_physical_affective/a3_m5_physical_affective_top20_review_sheet.csv

"""
Split a combined top-k review sheet into per-method top-k CSVs and image folders.

The combined review sheet is produced by scripts such as:
  4_FindTop20/find_top20_for_review_physical_affective.py

For each method with a <method>_rank column, this script:
  - filters rows where that method is present,
  - sorts by that method's rank,
  - writes <method>_topK.csv,
  - copies images into images_by_method/<method>/.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path


def to_float(value, default: float = float("inf")) -> float:
    try:
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except Exception:
        return default


def safe_filename(value: str, max_len: int = 120) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned or "item")[:max_len]


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def detect_methods(fieldnames: list[str]) -> list[str]:
    methods = []
    for col in fieldnames:
        if col.endswith("_rank"):
            method = col[: -len("_rank")]
            if method and method not in methods:
                methods.append(method)
    return methods


def copy_image(row: dict[str, str], method: str, rank_value: str, output_dir: Path) -> str:
    image_text = row.get("image_path", "").strip() or row.get("copied_image_path", "").strip()
    if not image_text:
        return ""

    image_path = Path(image_text)
    if not image_path.exists():
        return ""

    pano_id = row.get("pano_id", "").strip()
    yaw = row.get("yaw", "").strip()
    review_id = row.get("review_id", "").strip()
    stem = safe_filename(f"{int(to_float(rank_value, 0)):03d}_{method}_{review_id}_{pano_id}_{yaw}")
    out_path = output_dir / f"{stem}{image_path.suffix or '.jpg'}"
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, out_path)
    return str(out_path)


def method_rows(rows: list[dict[str, str]], method: str, top_k: int) -> list[dict[str, str]]:
    rank_col = f"{method}_rank"
    selected = [dict(row) for row in rows if str(row.get(rank_col, "")).strip()]
    selected.sort(key=lambda row: to_float(row.get(rank_col)))
    return selected[:top_k]


def split_review_sheet(args: argparse.Namespace) -> None:
    review_csv = Path(args.review_csv)
    rows, fieldnames = read_csv(review_csv)
    methods = args.methods or detect_methods(fieldnames)
    if not methods:
        raise ValueError(f"No <method>_rank columns found in: {review_csv}")

    output_root = Path(args.output_root) if args.output_root else review_csv.parent / "by_method"
    image_root = output_root / "images_by_method"
    summary_rows = []

    for method in methods:
        top_rows = method_rows(rows, method, args.top_k)
        if not top_rows:
            print(f"[WARN] No rows for method: {method}")
            summary_rows.append({"method": method, "top_count": "0", "csv_path": "", "image_dir": ""})
            continue

        copied_col = f"{method}_copied_image_path"
        out_fieldnames = list(fieldnames)
        if copied_col not in out_fieldnames:
            out_fieldnames.append(copied_col)

        image_dir = image_root / method
        copied_count = 0
        if not args.no_copy_images:
            for row in top_rows:
                copied = copy_image(row, method, row.get(f"{method}_rank", ""), image_dir)
                row[copied_col] = copied
                if copied:
                    copied_count += 1

        out_csv = output_root / f"{method}_top{args.top_k}.csv"
        write_csv(out_csv, top_rows, out_fieldnames)
        summary_rows.append(
            {
                "method": method,
                "top_count": str(len(top_rows)),
                "copied_count": str(copied_count),
                "csv_path": str(out_csv),
                "image_dir": "" if args.no_copy_images else str(image_dir),
            }
        )
        print(f"[DONE] {method}: {out_csv} ({len(top_rows)} rows, copied {copied_count})")

    summary_csv = output_root / f"by_method_top{args.top_k}_summary.csv"
    write_csv(summary_csv, summary_rows, ["method", "top_count", "copied_count", "csv_path", "image_dir"])
    print(f"[DONE] Summary: {summary_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a combined review sheet into per-method top-k files and image folders.")
    parser.add_argument("--review_csv", required=True, help="Combined review sheet CSV.")
    parser.add_argument("--output_root", help="Output folder. Default: <review_csv folder>/by_method.")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--methods", nargs="+", help="Optional subset of method names, e.g. m1_clip b1_siglip.")
    parser.add_argument("--no_copy_images", action="store_true")
    args = parser.parse_args()
    split_review_sheet(args)


if __name__ == "__main__":
    main()
