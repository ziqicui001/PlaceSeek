# python 3_Rerank/Rerank_final/A2_exception/build_a2_confirmed_final_table.py
"""
Build the confirmed A2 comparison table from the user-specified source files.

This script is isolated under A2_exception because A2 has historical leftovers
with conflicting meanings. It does not modify the main pipeline.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "3_Rerank" / "Rerank_final" / "A2_exception" / "confirmed_outputs"

METHOD_CONFIGS = [
    {
        "method": "m1_clip",
        "label": "M1 CLIP",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M1.csv",
        "rank_col": "Rank_M1",
        "score_col": "score_bank_top2mean",
        "rows_used_note": "already_top20",
    },
    {
        "method": "m2_finetuned_clip",
        "label": "M2 FT-CLIP",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M2.csv",
        "rank_col": "Rank_M2",
        "score_col": "score_bank_top2mean",
        "rows_used_note": "already_top20; full source is 0_M2_fineturned_Clip/OLD_cand_out_ViTL_finetuned/prompts_candidates_baseline_q99_top2mean.csv",
    },
    {
        "method": "b1_siglip",
        "label": "B1 SigLIP",
        "csv_path": REPO_ROOT / "0_B1_SigLIP" / "B1_Results" / "A2" / "a2_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
        "rows_used_note": "top20_from_full_ranked_csv",
    },
    {
        "method": "m3_qwen_rerank",
        "label": "M3 Qwen",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M3.csv",
        "rank_col": "Rank_M3",
        "score_col": "final_score",
        "rows_used_note": "already_top20",
    },
    {
        "method": "placeseek_physical_affective_m5",
        "label": "PlaceSeek-P+A",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M5.csv",
        "rank_col": "Rank_M5",
        "score_col": "s_final",
        "rows_used_note": "already_top20",
    },
]

IMAGE_COL_CANDIDATES = ["img_path", "best_view_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]
FALLBACK_SCORE_COLS = [
    "s_final",
    "final_score",
    "score_bank_top2mean",
    "clip_score_bank_top2mean",
    "clip_best_view_score",
    "best_view_score",
    "score_best",
]


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def to_float(value, default: float = float("inf")) -> float:
    try:
        text = "" if value is None else str(value).strip()
        if text == "":
            return default
        return float(text)
    except Exception:
        return default


def detect_col(fieldnames: list[str], candidates: list[str]) -> str | None:
    available = set(fieldnames)
    for col in candidates:
        if col in available:
            return col
    return None


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def image_key(row: dict[str, str], image_col: str | None, yaw_col: str | None) -> str:
    pano_id = str(row.get("pano_id", "")).strip()
    yaw = str(row.get(yaw_col or "", "")).strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = str(row.get(image_col or "", "")).strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def first_available(row: dict[str, str], cols: list[str]) -> str:
    for col in cols:
        value = row.get(col, "")
        if str(value).strip():
            return value
    return ""


def load_method(config: dict[str, str], args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, str]]:
    override = getattr(args, f"{config['method']}_csv", None)
    csv_path = resolve_path(override) if override else Path(config["csv_path"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {config['method']} CSV: {csv_path}")

    rows, fieldnames = read_rows(csv_path)
    rank_col = config["rank_col"]
    if rank_col not in fieldnames:
        raise ValueError(f"{config['method']} CSV missing rank column {rank_col}: {csv_path}")

    image_col = detect_col(fieldnames, IMAGE_COL_CANDIDATES)
    yaw_col = detect_col(fieldnames, YAW_COL_CANDIDATES)
    score_col = config["score_col"] if config["score_col"] in fieldnames else detect_col(fieldnames, FALLBACK_SCORE_COLS)
    rows = sorted(rows, key=lambda row: to_float(row.get(rank_col)))[: args.top_k]

    meta = {
        "csv_path": str(csv_path),
        "rank_col": rank_col,
        "score_col": score_col or "",
        "image_col": image_col or "",
        "yaw_col": yaw_col or "",
    }
    return rows, meta


def build_table(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    items_by_key: dict[str, dict[str, str]] = {}
    summaries: list[dict[str, str]] = []

    for config in METHOD_CONFIGS:
        method = config["method"]
        rows, meta = load_method(config, args)
        summaries.append(
            {
                "query_id": "A2",
                "method": method,
                "label": config["label"],
                "status": "confirmed_source",
                "rows_used": str(len(rows)),
                **meta,
                "notes": config["rows_used_note"],
            }
        )

        for row in rows:
            key = image_key(row, meta["image_col"], meta["yaw_col"])
            if not key:
                continue

            item = items_by_key.get(key)
            if item is None:
                item = {
                    "query_id": "A2",
                    "mode": "confirmed_safe_quiet",
                    "dedupe_key": key,
                    "pano_id": row.get("pano_id", ""),
                    "yaw": row.get(meta["yaw_col"], "") if meta["yaw_col"] else "",
                    "lng": row.get("lng", ""),
                    "lat": row.get("lat", ""),
                    "image_path": first_available(row, ["best_view_path", "img_path", "view_path", "image_path"]),
                    "methods_present": "",
                    "num_methods_present": "0",
                    "best_method_rank": "",
                }
                items_by_key[key] = item

            item[f"{method}_rank"] = row.get(meta["rank_col"], "")
            item[f"{method}_score"] = row.get(meta["score_col"], "") if meta["score_col"] else ""
            item[f"{method}_source_csv"] = meta["csv_path"]

    method_names = [config["method"] for config in METHOD_CONFIGS]
    items = list(items_by_key.values())
    for item in items:
        present = [method for method in method_names if str(item.get(f"{method}_rank", "")).strip()]
        item["methods_present"] = " | ".join(present)
        item["num_methods_present"] = str(len(present))
        best_rank = min((to_float(item.get(f"{method}_rank")) for method in present), default=float("inf"))
        item["best_method_rank"] = "" if best_rank == float("inf") else str(int(best_rank))

    items.sort(
        key=lambda item: (
            to_float(item.get("placeseek_physical_affective_m5_rank")),
            to_float(item.get("best_method_rank")),
        )
    )
    return items, summaries


def preferred_columns() -> list[str]:
    cols = [
        "query_id",
        "mode",
        "dedupe_key",
        "pano_id",
        "yaw",
        "lng",
        "lat",
        "image_path",
        "methods_present",
        "num_methods_present",
        "best_method_rank",
    ]
    for config in METHOD_CONFIGS:
        method = config["method"]
        cols.extend([f"{method}_rank", f"{method}_score", f"{method}_source_csv"])
    return cols


def write_csv(path: Path, rows: list[dict[str, str]], preferred_cols: list[str]) -> None:
    all_cols = list(preferred_cols)
    for row in rows:
        for col in row:
            if col not in all_cols:
                all_cols.append(col)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build confirmed A2 final table from user-specified sorted files.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top_k", type=int, default=20)
    for config in METHOD_CONFIGS:
        parser.add_argument(f"--{config['method']}_csv", help=f"Override input CSV for {config['method']}.")
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("--top_k must be positive for this confirmed A2 top-k table.")

    rows, summaries = build_table(args)
    output_dir = resolve_path(args.output_dir)
    final_csv = output_dir / f"a2_confirmed_final_ranking_top{args.top_k}.csv"
    summary_csv = output_dir / f"a2_confirmed_final_ranking_top{args.top_k}_method_summary.csv"

    write_csv(final_csv, rows, preferred_columns())
    write_csv(
        summary_csv,
        summaries,
        ["query_id", "method", "label", "status", "rows_used", "csv_path", "rank_col", "score_col", "image_col", "yaw_col", "notes"],
    )
    print(f"[DONE] Final ranking table: {final_csv}")
    print(f"[DONE] Method summary: {summary_csv}")
    print(f"[DONE] Rows: {len(rows)}")


if __name__ == "__main__":
    main()
