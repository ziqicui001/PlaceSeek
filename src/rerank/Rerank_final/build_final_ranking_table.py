# python 3_Rerank/Rerank_final/build_final_ranking_table.py --query_id A1 --mode m5
# python 3_Rerank/Rerank_final/build_final_ranking_table.py --query_id A3,A4,A5,M2,M3,P2,P4 --mode m5
# python 3_Rerank/Rerank_final/build_final_ranking_table.py --all --mode m5 --allow_missing
"""
Build one comparison table per query across baselines, ablations, and PlaceSeek.

Each output row is one unique panorama/yaw candidate. Method-specific columns
store that candidate's rank, score, and source CSV in each retrieval method.
By default the table is the union of each method's top-20 candidates; pass
--top_k 0 to include all rows from every available method output.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "7_QueryTasks" / "metadata" / "tasks_manifest.csv"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "3_Rerank" / "Rerank_final" / "Final_Ranking_Tables"

METHOD_CONFIGS = [
    {
        "method": "m1_clip",
        "label": "M1 CLIP",
        "csv_template": "0_M1_CLIP/M1_Results/{query_id}/{query_lower}_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
    },
    {
        "method": "m2_finetuned_clip",
        "label": "M2 FT-CLIP",
        "csv_template": "0_M2_fineturned_Clip/M2_Results/{query_id}/{query_lower}_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
    },
    {
        "method": "b1_siglip",
        "label": "B1 SigLIP",
        "csv_template": "0_B1_SigLIP/B1_Results/{query_id}/{query_lower}_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
        "score_col": "score_bank_top2mean",
    },
    {
        "method": "m3_qwen_rerank",
        "label": "M3 Qwen",
        "csv_template": "3_Rerank/Rerank_M3/M3_Results/{query_id}/{query_lower}_m3_qwen_reranked.csv",
        "rank_col": "final_rank",
        "score_col": "",
    },
    {
        "method": "placeseek_affective_only",
        "label": "PlaceSeek-A (w/o physical)",
        "csv_template": "2.2_Ablation_Affective/Affective_Only_Results/{query_id}/{query_lower}_m1_affective_only_reranked.csv",
        "rank_col": "final_rank",
        "score_col": "affective_only_score",
    },
    {
        "method": "placeseek_physical_m5",
        "label": "PlaceSeek-P (w/o affective)",
        "csv_template": "3_Rerank/Rerank_Semantic/{query_id}_{mode}_physical/{query_lower}_{mode}_physical_semantic_reranked.csv",
        "rank_col": "final_rank",
        "score_col": "physical_rule_score",
    },
    {
        "method": "placeseek_physical_affective_m5",
        "label": "PlaceSeek-P+A",
        "csv_template": "3_Rerank/Rerank_Affective/{query_id}_{mode}_physical_affective/{query_lower}_{mode}_physical_affective_reranked.csv",
        "rank_col": "final_rank",
        "score_col": "physical_affective_score",
    },
]

IMAGE_COL_CANDIDATES = ["img_path", "best_view_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]
FALLBACK_SCORE_COLS = [
    "physical_affective_score",
    "affective_only_score",
    "physical_rule_score",
    "s_affective_final",
    "score_bank_top2mean",
    "clip_score_bank_top2mean",
    "score_best",
    "clip_best_view_score",
    "best_view_score",
]


def resolve_project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_tasks(manifest: Path, query_id: str | None, run_all: bool) -> list[str]:
    rows = [row for row in load_manifest(manifest) if str(row.get("enabled", "1")).strip() != "0"]
    if run_all:
        return [row.get("task_id") or row.get("query_id") for row in rows if row.get("task_id") or row.get("query_id")]
    if not query_id:
        raise ValueError("Pass --query_id A1 or --all.")

    wanted = {item.strip().lower() for item in query_id.split(",") if item.strip()}
    selected = []
    for row in rows:
        task_id = row.get("task_id") or row.get("query_id")
        if task_id and (task_id.lower() in wanted or row.get("query_id", "").lower() in wanted):
            selected.append(task_id)
    if not selected:
        raise ValueError(f"No enabled query matched --query_id {query_id!r}.")
    return selected


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def to_float(value: str | None, default: float = float("inf")) -> float:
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


def resolve_template(template: str, query_id: str, mode: str) -> Path:
    return REPO_ROOT / template.format(query_id=query_id, query_lower=query_id.lower(), mode=mode)


def method_csv_path(config: dict[str, str], query_id: str, mode: str, args: argparse.Namespace) -> Path:
    override = getattr(args, f"{config['method']}_csv", None)
    if override:
        return resolve_project_path(override)
    return resolve_template(config["csv_template"], query_id, mode)


def image_key(row: dict[str, str], image_col: str | None, yaw_col: str | None) -> str:
    pano_id = str(row.get("pano_id", "")).strip()
    yaw = str(row.get(yaw_col or "", "")).strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = str(row.get(image_col or "", "")).strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def value_for_first_available(row: dict[str, str], columns: list[str]) -> str:
    for col in columns:
        value = row.get(col, "")
        if str(value).strip():
            return value
    return ""


def sort_rows_by_rank(rows: list[dict[str, str]], rank_col: str) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: to_float(row.get(rank_col)))


def build_query_table(query_id: str, args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    items_by_key: dict[str, dict[str, str]] = {}
    method_summaries: list[dict[str, str]] = []

    for config in METHOD_CONFIGS:
        method = config["method"]
        csv_path = method_csv_path(config, query_id, args.mode, args)
        if not csv_path.exists():
            if args.allow_missing:
                print(f"[WARN] Missing {method}: {csv_path}")
                method_summaries.append(
                    {
                        "query_id": query_id,
                        "method": method,
                        "label": config["label"],
                        "status": "missing",
                        "rows_available": "0",
                        "rows_used": "0",
                        "csv_path": str(csv_path),
                    }
                )
                continue
            raise FileNotFoundError(f"Missing {method} CSV: {csv_path}")

        rows, fieldnames = read_csv(csv_path)
        rank_col = config["rank_col"]
        if rank_col not in fieldnames:
            raise ValueError(f"{method} CSV missing rank column {rank_col}: {csv_path}")

        image_col = detect_col(fieldnames, IMAGE_COL_CANDIDATES)
        yaw_col = detect_col(fieldnames, YAW_COL_CANDIDATES)
        score_col = config["score_col"] if config["score_col"] in fieldnames else detect_col(fieldnames, FALLBACK_SCORE_COLS)
        sorted_rows = sort_rows_by_rank(rows, rank_col)
        rows_used = sorted_rows if args.top_k == 0 else sorted_rows[: args.top_k]

        method_summaries.append(
            {
                "query_id": query_id,
                "method": method,
                "label": config["label"],
                "status": "ok",
                "rows_available": str(len(rows)),
                "rows_used": str(len(rows_used)),
                "csv_path": str(csv_path),
                "rank_col": rank_col,
                "score_col": score_col or "",
                "image_col": image_col or "",
                "yaw_col": yaw_col or "",
            }
        )

        for row in rows_used:
            key = image_key(row, image_col, yaw_col)
            if not key:
                continue

            item = items_by_key.get(key)
            if item is None:
                item = {
                    "query_id": query_id,
                    "mode": args.mode,
                    "dedupe_key": key,
                    "pano_id": row.get("pano_id", ""),
                    "yaw": row.get(yaw_col or "", ""),
                    "lng": row.get("lng", ""),
                    "lat": row.get("lat", ""),
                    "image_path": value_for_first_available(row, ["best_view_path", "img_path", "view_path", "image_path"]),
                    "methods_present": "",
                    "num_methods_present": "0",
                    "best_method_rank": "",
                }
                items_by_key[key] = item

            item[f"{method}_rank"] = row.get(rank_col, "")
            item[f"{method}_score"] = row.get(score_col, "") if score_col else ""
            item[f"{method}_source_csv"] = str(csv_path)

    method_names = [config["method"] for config in METHOD_CONFIGS]
    items = list(items_by_key.values())
    for item in items:
        present = [method for method in method_names if str(item.get(f"{method}_rank", "")).strip()]
        item["methods_present"] = " | ".join(present)
        item["num_methods_present"] = str(len(present))
        best_rank = min((to_float(item.get(f"{method}_rank")) for method in present), default=float("inf"))
        item["best_method_rank"] = "" if best_rank == float("inf") else str(int(best_rank))

    items.sort(key=lambda item: (to_float(item.get("placeseek_physical_affective_m5_rank")), to_float(item.get("best_method_rank"))))
    return items, method_summaries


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
        method = config["method"]
        cols.extend([f"{method}_rank", f"{method}_score", f"{method}_source_csv"])
    return cols


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final wide ranking tables across baselines, ablations, and PlaceSeek.")
    parser.add_argument("--query_id", help="Comma-separated query IDs, e.g. A1,A3,A4,A5,M2,M3,P2,P4.")
    parser.add_argument("--all", action="store_true", help="Use all enabled tasks from the manifest.")
    parser.add_argument("--mode", default="m5", choices=["m4", "m5"])
    parser.add_argument("--top_k", type=int, default=20, help="Rows per method to union. Use 0 for all rows.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--allow_missing", action="store_true")

    for config in METHOD_CONFIGS:
        parser.add_argument(f"--{config['method']}_csv", help=f"Override input CSV for {config['method']}.")

    args = parser.parse_args()
    if args.top_k < 0:
        raise ValueError("--top_k must be >= 0.")

    query_ids = select_tasks(resolve_project_path(args.manifest), args.query_id, args.all)
    output_root = resolve_project_path(args.output_root)

    all_rows: list[dict[str, str]] = []
    all_summaries: list[dict[str, str]] = []
    for query_id in query_ids:
        print(f"\n=== Building final table: {query_id} ===")
        rows, summaries = build_query_table(query_id, args)
        out_dir = output_root / query_id
        suffix = "all" if args.top_k == 0 else f"top{args.top_k}"
        table_path = out_dir / f"{query_id.lower()}_{args.mode}_final_ranking_{suffix}.csv"
        summary_path = out_dir / f"{query_id.lower()}_{args.mode}_final_ranking_{suffix}_method_summary.csv"
        write_csv(table_path, rows, preferred_columns())
        write_csv(
            summary_path,
            summaries,
            ["query_id", "method", "label", "status", "rows_available", "rows_used", "csv_path", "rank_col", "score_col", "image_col", "yaw_col"],
        )
        print(f"[DONE] Final ranking table: {table_path}")
        print(f"[DONE] Method summary: {summary_path}")
        all_rows.extend(rows)
        all_summaries.extend(summaries)

    if len(query_ids) > 1:
        suffix = "all" if args.top_k == 0 else f"top{args.top_k}"
        write_csv(output_root / f"all_queries_{args.mode}_final_ranking_{suffix}.csv", all_rows, preferred_columns())
        write_csv(
            output_root / f"all_queries_{args.mode}_final_ranking_{suffix}_method_summary.csv",
            all_summaries,
            ["query_id", "method", "label", "status", "rows_available", "rows_used", "csv_path", "rank_col", "score_col", "image_col", "yaw_col"],
        )
        print(f"[DONE] Combined final table: {output_root / f'all_queries_{args.mode}_final_ranking_{suffix}.csv'}")


if __name__ == "__main__":
    main()
