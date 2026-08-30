# python 3_Rerank/Rerank_final/A2_exception/build_a2_legacy_final_table.py
"""
Normalize the legacy A2 safe/quiet experiment into the current wide ranking
table format without modifying the main pipeline.

This exception script uses the historical files that belong to the same
"safe, quiet place with greenery where people can read outdoors" task:

- M1 CLIP: 0_M1_CLIP/M1_Output/prompts_candidates_baseline_q99_top2mean.csv
- M2 FT-CLIP: 0_M2_fineturned_Clip/M2_Output/prompts_candidates_baseline_q99_top2mean.csv
- M3 Qwen: OLD_3_Compare/M3/M3_reranked.csv
- PlaceSeek-A: 2.1_PP2CLIP/M5_reranked_safe_quiet.csv, ranked by s_final
- PlaceSeek-P: OLD_3_Compare/M4/M4_A_rank.csv
- PlaceSeek-P+A: OLD_3_Compare/M5/M5_B_rank.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "3_Rerank" / "Rerank_final" / "A2_exception" / "outputs"

METHOD_CONFIGS = [
    {
        "method": "m1_clip",
        "label": "M1 CLIP",
        "csv_path": REPO_ROOT / "0_M1_CLIP" / "M1_Output" / "prompts_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
    },
    {
        "method": "m2_finetuned_clip",
        "label": "M2 FT-CLIP",
        "csv_path": REPO_ROOT / "0_M2_fineturned_Clip" / "M2_Output" / "prompts_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
    },
    {
        "method": "m3_qwen_rerank",
        "label": "M3 Qwen",
        "csv_path": REPO_ROOT / "OLD_3_Compare" / "M3" / "M3_reranked.csv",
        "rank_col": "Rank_M3",
        "score_col": "final_score",
    },
    {
        "method": "placeseek_affective_only",
        "label": "PlaceSeek-A (w/o physical)",
        "csv_path": REPO_ROOT / "2.1_PP2CLIP" / "M5_reranked_safe_quiet.csv",
        "rank_col": "placeseek_affective_only_rank",
        "score_col": "s_final",
        "derive_rank": "s_final_desc",
    },
    {
        "method": "placeseek_physical_m5",
        "label": "PlaceSeek-P (w/o affective)",
        "csv_path": REPO_ROOT / "OLD_3_Compare" / "M4" / "M4_A_rank.csv",
        "rank_col": "Rank_M4",
        "score_col": "dino_max_score",
    },
    {
        "method": "placeseek_physical_affective_m5",
        "label": "PlaceSeek-P+A",
        "csv_path": REPO_ROOT / "OLD_3_Compare" / "M5" / "M5_B_rank.csv",
        "rank_col": "Rank_M5",
        "score_col": "s_final",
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
    "dino_max_score",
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


def image_key(row: dict[str, str], image_col: str | None, yaw_col: str | None) -> str:
    pano_id = str(row.get("pano_id", "")).strip()
    yaw = str(row.get(yaw_col or "", "")).strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = str(row.get(image_col or "", "")).strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def derive_affective_only_rank(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    df = pd.read_csv(path)
    if "s_final" not in df.columns:
        raise ValueError(f"Cannot derive affective-only rank because s_final is missing: {path}")
    df = df.sort_values(["s_final", "clip_score_bank_top2mean"], ascending=[False, False], kind="mergesort").reset_index(drop=True)
    df["placeseek_affective_only_rank"] = range(1, len(df) + 1)
    return df.astype(str).to_dict("records"), list(df.columns)


def load_method_rows(config: dict[str, object], args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, str]]:
    override = getattr(args, f"{config['method']}_csv", None)
    csv_path = resolve_path(override) if override else Path(config["csv_path"])
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {config['method']} CSV: {csv_path}")

    if config.get("derive_rank") == "s_final_desc":
        rows, fieldnames = derive_affective_only_rank(csv_path)
    else:
        rows, fieldnames = read_rows(csv_path)

    rank_col = str(config["rank_col"])
    if rank_col not in fieldnames:
        raise ValueError(f"{config['method']} CSV missing rank column {rank_col}: {csv_path}")

    image_col = detect_col(fieldnames, IMAGE_COL_CANDIDATES)
    yaw_col = detect_col(fieldnames, YAW_COL_CANDIDATES)
    score_col = str(config["score_col"]) if str(config["score_col"]) in fieldnames else detect_col(fieldnames, FALLBACK_SCORE_COLS)
    meta = {
        "csv_path": str(csv_path),
        "rank_col": rank_col,
        "score_col": score_col or "",
        "image_col": image_col or "",
        "yaw_col": yaw_col or "",
    }
    return rows, meta


def value_for_first_available(row: dict[str, str], columns: list[str]) -> str:
    for col in columns:
        value = row.get(col, "")
        if str(value).strip():
            return value
    return ""


def build_table(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    items_by_key: dict[str, dict[str, str]] = {}
    summaries: list[dict[str, str]] = []

    for config in METHOD_CONFIGS:
        method = str(config["method"])
        rows, meta = load_method_rows(config, args)
        rows = sorted(rows, key=lambda row: to_float(row.get(meta["rank_col"])))
        rows_used = rows if args.top_k == 0 else rows[: args.top_k]

        summaries.append(
            {
                "query_id": "A2",
                "method": method,
                "label": str(config["label"]),
                "status": "legacy_exception",
                "rows_available": str(len(rows)),
                "rows_used": str(len(rows_used)),
                **meta,
                "notes": "A2 safe/quiet legacy task normalized in isolated exception folder.",
            }
        )

        for row in rows_used:
            key = image_key(row, meta["image_col"], meta["yaw_col"])
            if not key:
                continue

            item = items_by_key.get(key)
            if item is None:
                item = {
                    "query_id": "A2",
                    "mode": "legacy_safe_quiet",
                    "dedupe_key": key,
                    "pano_id": row.get("pano_id", ""),
                    "yaw": row.get(meta["yaw_col"], "") if meta["yaw_col"] else "",
                    "lng": row.get("lng", ""),
                    "lat": row.get("lat", ""),
                    "image_path": value_for_first_available(row, ["best_view_path", "img_path", "view_path", "image_path"]),
                    "methods_present": "",
                    "num_methods_present": "0",
                    "best_method_rank": "",
                }
                items_by_key[key] = item

            item[f"{method}_rank"] = row.get(meta["rank_col"], "")
            item[f"{method}_score"] = row.get(meta["score_col"], "") if meta["score_col"] else ""
            item[f"{method}_source_csv"] = meta["csv_path"]

    method_names = [str(config["method"]) for config in METHOD_CONFIGS]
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
        method = str(config["method"])
        cols.extend([f"{method}_rank", f"{method}_score", f"{method}_source_csv"])
    return cols


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normalized final table for the legacy A2 safe/quiet task.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top_k", type=int, default=20, help="Rows per method to union. Use 0 for all rows.")
    for config in METHOD_CONFIGS:
        parser.add_argument(f"--{config['method']}_csv", help=f"Override input CSV for {config['method']}.")
    args = parser.parse_args()

    if args.top_k < 0:
        raise ValueError("--top_k must be >= 0.")

    rows, summaries = build_table(args)
    output_dir = resolve_path(args.output_dir)
    suffix = "all" if args.top_k == 0 else f"top{args.top_k}"
    final_csv = output_dir / f"a2_legacy_final_ranking_{suffix}.csv"
    summary_csv = output_dir / f"a2_legacy_final_ranking_{suffix}_method_summary.csv"

    write_csv(final_csv, rows, preferred_columns())
    write_csv(
        summary_csv,
        summaries,
        ["query_id", "method", "label", "status", "rows_available", "rows_used", "csv_path", "rank_col", "score_col", "image_col", "yaw_col", "notes"],
    )
    print(f"[DONE] Final ranking table: {final_csv}")
    print(f"[DONE] Method summary: {summary_csv}")
    print(f"[DONE] Rows: {len(rows)}")


if __name__ == "__main__":
    main()
