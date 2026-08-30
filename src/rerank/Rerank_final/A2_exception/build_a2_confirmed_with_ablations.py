# python 3_Rerank/Rerank_final/A2_exception/build_a2_confirmed_with_ablations.py
"""
Build confirmed A2 final table with derived PlaceSeek ablations.

This script is isolated for the A2 safe/quiet legacy case. It:
1) derives PlaceSeek-A (w/o physical) from s_final only;
2) derives PlaceSeek-P (w/o affective) from physical/Qwen/DINO signals only;
3) merges those with the confirmed M1, M2, B1, M3, and PlaceSeek-P+A top-20
   sources into one wide comparison table.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_M5 = REPO_ROOT / "2.1_PP2CLIP" / "M5_reranked_safe_quiet.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "3_Rerank" / "Rerank_final" / "A2_exception" / "confirmed_outputs_with_ablations"

BASE_METHOD_CONFIGS = [
    {
        "method": "m1_clip",
        "label": "M1 CLIP",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M1.csv",
        "rank_col": "Rank_M1",
        "score_col": "score_bank_top2mean",
        "notes": "confirmed top-20 source",
    },
    {
        "method": "m2_finetuned_clip",
        "label": "M2 FT-CLIP",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M2.csv",
        "rank_col": "Rank_M2",
        "score_col": "score_bank_top2mean",
        "notes": "confirmed top-20 source; full source is OLD_cand_out_ViTL_finetuned",
    },
    {
        "method": "b1_siglip",
        "label": "B1 SigLIP",
        "csv_path": REPO_ROOT / "0_B1_SigLIP" / "B1_Results" / "A2" / "a2_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
        "notes": "top-20 from full ranked source",
    },
    {
        "method": "m3_qwen_rerank",
        "label": "M3 Qwen",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M3.csv",
        "rank_col": "Rank_M3",
        "score_col": "final_score",
        "notes": "confirmed top-20 source",
    },
    {
        "method": "placeseek_physical_affective_m5",
        "label": "PlaceSeek-P+A",
        "csv_path": REPO_ROOT / "4_Analysis" / "top_20_M5.csv",
        "rank_col": "Rank_M5",
        "score_col": "s_final",
        "notes": "confirmed top-20 source",
    },
]

DERIVED_METHOD_CONFIGS = [
    {
        "method": "placeseek_affective_only",
        "label": "PlaceSeek-A (w/o physical)",
        "rank_col": "final_rank",
        "score_col": "affective_only_score",
        "notes": "derived from M5_reranked_safe_quiet.csv by sorting s_final desc",
    },
    {
        "method": "placeseek_physical_m5",
        "label": "PlaceSeek-P (w/o affective)",
        "rank_col": "final_rank",
        "score_col": "physical_only_score",
        "notes": "derived from M5_reranked_safe_quiet.csv without s_final in ranking",
    },
]

METHOD_ORDER = [
    "m1_clip",
    "m2_finetuned_clip",
    "b1_siglip",
    "m3_qwen_rerank",
    "placeseek_affective_only",
    "placeseek_physical_m5",
    "placeseek_physical_affective_m5",
]

IMAGE_COL_CANDIDATES = ["img_path", "best_view_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]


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


def minmax(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_value = float(values.min())
    max_value = float(values.max())
    if min_value == max_value:
        return pd.Series(0.5, index=series.index, dtype="float64")
    return (values - min_value) / (max_value - min_value)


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


def yes_score(value) -> int:
    return 1 if str(value).strip().lower() in {"yes", "y", "true", "1"} else 0


def derive_ablation_outputs(source_csv: Path, output_dir: Path) -> dict[str, Path]:
    df = pd.read_csv(source_csv)
    required = [
        "pano_id",
        "best_yaw",
        "lng",
        "lat",
        "best_view_path",
        "s_final",
        "qwen_is_bench",
        "qwen_confidence",
        "dino_max_score",
        "dino_num_boxes",
        "clip_score_bank_top2mean",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"A2 M5 source is missing columns required for ablations: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)

    affective = df.copy()
    affective["affective_only_score"] = pd.to_numeric(affective["s_final"], errors="coerce").fillna(0.0)
    affective = affective.sort_values(
        ["affective_only_score", "clip_score_bank_top2mean"],
        ascending=[False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    affective["final_rank"] = range(1, len(affective) + 1)
    affective["ablation_mode"] = "placeseek_affective_only_no_physical"
    affective_path = output_dir / "a2_placeseek_affective_only_reranked.csv"
    affective.to_csv(affective_path, index=False, encoding="utf-8-sig")

    physical = df.copy()
    physical["_qwen_yes"] = physical["qwen_is_bench"].map(yes_score)
    physical["_qwen_confidence"] = pd.to_numeric(physical["qwen_confidence"], errors="coerce").fillna(0.0)
    physical["_dino_max_score"] = pd.to_numeric(physical["dino_max_score"], errors="coerce").fillna(0.0)
    physical["_dino_num_boxes"] = pd.to_numeric(physical["dino_num_boxes"], errors="coerce").fillna(0.0)
    physical["_clip_score"] = pd.to_numeric(physical["clip_score_bank_top2mean"], errors="coerce").fillna(0.0)
    physical["physical_only_score"] = (
        physical["_qwen_yes"] * 0.45
        + minmax(physical["_qwen_confidence"]) * 0.20
        + minmax(physical["_dino_max_score"]) * 0.20
        + minmax(physical["_dino_num_boxes"]) * 0.10
        + minmax(physical["_clip_score"]) * 0.05
    )
    physical = physical.sort_values(
        ["_qwen_yes", "_qwen_confidence", "_dino_max_score", "_dino_num_boxes", "_clip_score"],
        ascending=[False, False, False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    physical["final_rank"] = range(1, len(physical) + 1)
    physical["ablation_mode"] = "placeseek_physical_only_no_affective"
    physical = physical.drop(columns=[col for col in physical.columns if col.startswith("_")], errors="ignore")
    physical_path = output_dir / "a2_placeseek_physical_only_reranked.csv"
    physical.to_csv(physical_path, index=False, encoding="utf-8-sig")

    return {
        "placeseek_affective_only": affective_path,
        "placeseek_physical_m5": physical_path,
    }


def load_method_rows(config: dict[str, str], args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, str]]:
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
    score_col = config["score_col"] if config["score_col"] in fieldnames else ""
    rows = sorted(rows, key=lambda row: to_float(row.get(rank_col)))[: args.top_k]
    meta = {
        "csv_path": str(csv_path),
        "rank_col": rank_col,
        "score_col": score_col,
        "image_col": image_col or "",
        "yaw_col": yaw_col or "",
    }
    return rows, meta


def build_table(args: argparse.Namespace, derived_paths: dict[str, Path]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    items_by_key: dict[str, dict[str, str]] = {}
    summaries: list[dict[str, str]] = []
    configs = list(BASE_METHOD_CONFIGS)
    for config in DERIVED_METHOD_CONFIGS:
        config_with_path = dict(config)
        config_with_path["csv_path"] = derived_paths[config["method"]]
        configs.append(config_with_path)

    for config in configs:
        method = config["method"]
        rows, meta = load_method_rows(config, args)
        summaries.append(
            {
                "query_id": "A2",
                "method": method,
                "label": config["label"],
                "status": "derived_ablation" if method in derived_paths else "confirmed_source",
                "rows_used": str(len(rows)),
                **meta,
                "notes": config["notes"],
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
                    "mode": "confirmed_safe_quiet_with_ablations",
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

    items = list(items_by_key.values())
    for item in items:
        present = [method for method in METHOD_ORDER if str(item.get(f"{method}_rank", "")).strip()]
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
    for method in METHOD_ORDER:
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
    parser = argparse.ArgumentParser(description="Build confirmed A2 final table with PlaceSeek-A and PlaceSeek-P ablations.")
    parser.add_argument("--source_m5", default=str(DEFAULT_SOURCE_M5))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--top_k", type=int, default=20)
    for config in BASE_METHOD_CONFIGS:
        parser.add_argument(f"--{config['method']}_csv", help=f"Override input CSV for {config['method']}.")
    args = parser.parse_args()

    if args.top_k <= 0:
        raise ValueError("--top_k must be positive.")

    output_dir = resolve_path(args.output_dir)
    derived_dir = output_dir / "derived_ablations"
    derived_paths = derive_ablation_outputs(resolve_path(args.source_m5), derived_dir)
    rows, summaries = build_table(args, derived_paths)

    final_csv = output_dir / f"a2_confirmed_final_ranking_with_ablations_top{args.top_k}.csv"
    summary_csv = output_dir / f"a2_confirmed_final_ranking_with_ablations_top{args.top_k}_method_summary.csv"
    write_csv(final_csv, rows, preferred_columns())
    write_csv(
        summary_csv,
        summaries,
        ["query_id", "method", "label", "status", "rows_used", "csv_path", "rank_col", "score_col", "image_col", "yaw_col", "notes"],
    )
    print(f"[DONE] PlaceSeek-A: {derived_paths['placeseek_affective_only']}")
    print(f"[DONE] PlaceSeek-P: {derived_paths['placeseek_physical_m5']}")
    print(f"[DONE] Final ranking table: {final_csv}")
    print(f"[DONE] Method summary: {summary_csv}")
    print(f"[DONE] Rows: {len(rows)}")


if __name__ == "__main__":
    main()
