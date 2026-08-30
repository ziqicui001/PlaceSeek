# python 4_FindTop20/find_m3_qwen_top20.py
# python 4_FindTop20/find_m3_qwen_top20.py --query_id M4 --top_k 20

"""
Collect top-k results for each M3 Qwen reranked query.

The script scans:
  3_Rerank/Rerank_M3/M3_Results/<query_id>/<query_lower>_m3_qwen_reranked.csv

For each query, it sorts rows by final_rank ascending, writes the top-k rows to
a query-specific output folder, and copies the top-k images into an images/
subfolder by default.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = REPO_ROOT / "3_Rerank" / "Rerank_M3" / "M3_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "4_FindTop20" / "m3_qwen_top20"

IMAGE_COL_CANDIDATES = [
    "best_view_path",
    "img_path",
    "view_path",
    "image_path",
    "path",
    "filepath",
    "file_path",
]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]


def to_float(value, default: float = float("inf")) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return default


def safe_filename(value: str, max_len: int = 120) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    return (cleaned or "item")[:max_len]


def detect_col(fieldnames: list[str], candidates: list[str]) -> str | None:
    available = set(fieldnames)
    for col in candidates:
        if col in available:
            return col
    return None


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], preferred_cols: list[str]) -> None:
    fieldnames = list(preferred_cols)
    for row in rows:
        for col in row.keys():
            if col not in fieldnames:
                fieldnames.append(col)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def discover_input_csvs(input_root: Path, query_ids: list[str] | None) -> list[Path]:
    if query_ids:
        paths = []
        for query_id in query_ids:
            paths.append(input_root / query_id / f"{query_id.lower()}_m3_qwen_reranked.csv")
        return paths
    return sorted(input_root.glob("*/*_m3_qwen_reranked.csv"))


def query_id_from_csv(path: Path) -> str:
    if path.parent.name:
        return path.parent.name
    return path.stem.split("_", 1)[0].upper()


def copy_image(row: dict[str, str], image_col: str | None, output_dir: Path, query_id: str, rank_value: str) -> str:
    if not image_col:
        return ""

    image_text = row.get(image_col, "").strip()
    if not image_text:
        return ""

    image_path = Path(image_text)
    if not image_path.exists():
        return ""

    pano_id = row.get("pano_id", "").strip()
    yaw = row.get("best_yaw", row.get("yaw", "")).strip()
    stem = safe_filename(f"{query_id}_rank{rank_value}_{pano_id}_{yaw}")
    out_path = output_dir / f"{stem}{image_path.suffix or '.jpg'}"

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, out_path)
    return str(out_path)


def process_query(csv_path: Path, args: argparse.Namespace) -> dict[str, str]:
    query_id = query_id_from_csv(csv_path)
    output_dir = Path(args.output_root) / query_id
    output_csv = output_dir / f"{query_id.lower()}_m3_qwen_top{args.top_k}.csv"
    image_output_dir = output_dir / "images"

    if not csv_path.exists():
        if args.allow_missing:
            print(f"[WARN] Missing {query_id}: {csv_path}")
            return {
                "query_id": query_id,
                "status": "missing",
                "input_csv": str(csv_path),
                "output_csv": "",
                "top_count": "0",
                "copied_count": "0",
                "rank_col": args.rank_col,
                "image_col": "",
            }
        raise FileNotFoundError(f"Missing M3 Qwen reranked CSV: {csv_path}")

    rows, fieldnames = read_csv(csv_path)
    if args.rank_col not in fieldnames:
        raise ValueError(f"{csv_path} missing rank column: {args.rank_col}")

    image_col = detect_col(fieldnames, IMAGE_COL_CANDIDATES)
    sorted_rows = sorted(rows, key=lambda row: to_float(row.get(args.rank_col)))
    top_rows = [dict(row) for row in sorted_rows[: args.top_k]]

    copied_count = 0
    if not args.no_copy_images:
        for row in top_rows:
            copied = copy_image(row, image_col, image_output_dir, query_id, row.get(args.rank_col, ""))
            row["copied_image_path"] = copied
            if copied:
                copied_count += 1

    preferred_cols = [
        args.rank_col,
        "m3_qwen_rank",
        "m3_clip_rank",
        "rank",
        "pano_id",
        "best_yaw",
        "lng",
        "lat",
        image_col or "best_view_path",
        "copied_image_path",
        "score_bank_top2mean",
        "qwen_match_label",
        "qwen_rankworthiness_score",
        "qwen_combination_match_score",
        "qwen_physical_match_score",
        "qwen_affective_match_score",
        "qwen_overall_score",
        "qwen_reason_short",
        "qwen_query_used",
    ]
    write_csv(output_csv, top_rows, preferred_cols)

    print(f"[DONE] {query_id}: {output_csv} ({len(top_rows)} rows, copied {copied_count})")
    return {
        "query_id": query_id,
        "status": "ok",
        "input_csv": str(csv_path),
        "output_csv": str(output_csv),
        "top_count": str(len(top_rows)),
        "copied_count": str(copied_count),
        "rank_col": args.rank_col,
        "image_col": image_col or "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect top-k M3 Qwen reranked results for each query.")
    parser.add_argument("--input_root", default=str(DEFAULT_INPUT_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--query_id", action="append", help="Process one query ID. Can be passed multiple times.")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--rank_col", default="final_rank")
    parser.add_argument("--no_copy_images", action="store_true", help="Write CSV only; do not copy image files.")
    parser.add_argument("--allow_missing", action="store_true")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    input_csvs = discover_input_csvs(input_root, args.query_id)
    if not input_csvs:
        raise FileNotFoundError(f"No *_m3_qwen_reranked.csv files found under: {input_root}")

    summaries = [process_query(csv_path, args) for csv_path in input_csvs]
    summary_csv = Path(args.output_root) / f"m3_qwen_top{args.top_k}_summary.csv"
    write_csv(
        summary_csv,
        summaries,
        ["query_id", "status", "top_count", "copied_count", "rank_col", "image_col", "input_csv", "output_csv"],
    )
    print(f"[DONE] Summary: {summary_csv}")


if __name__ == "__main__":
    main()
