#python 4_FindTop20/find_top20_for_review.py `
#  --query_id M2 `
#  --mode m5 `
#  --term skyscraper `
#  --top_k 20

"""
Collect deduplicated top-k images for manual review across PlaceSeek and baselines.

Default methods:
  - m1_clip: original CLIP baseline rank
  - m2_finetuned_clip: fine-tuned CLIP baseline rank
  - m3_qwen_rerank: M3 Qwen reranked final_rank
  - placeseek_semantic_m5: PlaceSeek M5 semantic qwen_rank
  - placeseek_affective_m5: PlaceSeek M5 affective final_rank
  - placeseek_semantic_m4: PlaceSeek M4 semantic qwen_rank
  - placeseek_affective_m4: PlaceSeek M4 affective final_rank

The script copies each unique image only once and writes a CSV sheet recording
metadata plus each method's membership and rank.

Example:
  python 4_FindTop20/find_top20_for_review.py ^
    --query_id M2 ^
    --mode m5 ^
    --term skyscraper ^
    --top_k 20
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


METHOD_CONFIGS = [
    {
        "method": "m1_clip",
        "csv_template": "0_M1_CLIP/M1_Results/{query_id}/{query_lower}_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
    },
    {
        "method": "m2_finetuned_clip",
        "csv_template": "0_M2_fineturned_Clip/M2_Results/{query_id}/{query_lower}_candidates_baseline_q99_top2mean.csv",
        "rank_col": "rank",
    },
    {
        "method": "m3_qwen_rerank",
        "csv_template": "3_Rerank/Rerank_M3/M3_Results/{query_id}/{query_lower}_m3_qwen_reranked.csv",
        "rank_col": "final_rank",
    },
    {
        "method": "placeseek_semantic_m5",
        "csv_template": "3_Rerank/Rerank_Semantic/{query_id}_{mode}_{term}/{query_lower}_{mode}_{term}_semantic_reranked.csv",
        "rank_col": "qwen_rank",
    },
    {
        "method": "placeseek_affective_m5",
        "csv_template": "3_Rerank/Rerank_Affective/{query_id}_{mode}_{term}/{query_lower}_{mode}_{term}_affective_reranked.csv",
        "rank_col": "final_rank",
    },
    {
        "method": "placeseek_semantic_m4",
        "csv_template": "3_Rerank/Rerank_Semantic/{query_id}_m4_{term}/{query_lower}_m4_{term}_semantic_reranked.csv",
        "rank_col": "qwen_rank",
    },
    {
        "method": "placeseek_affective_m4",
        "csv_template": "3_Rerank/Rerank_Affective/{query_id}_m4_{term}/{query_lower}_m4_{term}_affective_reranked.csv",
        "rank_col": "final_rank",
    },
]

IMAGE_COL_CANDIDATES = ["img_path", "best_view_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]
SCORE_COL_CANDIDATES = [
    "score_bank_top2mean",
    "clip_score_bank_top2mean",
    "score_best",
    "clip_best_view_score",
    "best_view_score",
]


def safe_filename(value: str, max_len: int = 120) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(value).strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    return (cleaned or "item")[:max_len]


def to_float(value, default: float = float("inf")) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return default


def first_existing(row: dict[str, str], names: list[str], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return str(value)
    return default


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


def resolve_template(template: str, query_id: str, mode: str, term: str) -> Path:
    query_lower = query_id.lower()
    return REPO_ROOT / template.format(query_id=query_id, query_lower=query_lower, mode=mode, term=term)


def image_key(row: dict[str, str], image_col: str | None, yaw_col: str | None) -> str:
    pano_id = row.get("pano_id", "").strip()
    yaw = row.get(yaw_col or "", "").strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = row.get(image_col or "", "").strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def copy_image(image_path_text: str, output_dir: Path, review_id: str) -> str:
    image_path = Path(image_path_text)
    if not image_path.exists():
        return ""

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = image_path.suffix or ".jpg"
    out_path = output_dir / f"{review_id}{suffix}"
    shutil.copy2(image_path, out_path)
    return str(out_path)


def method_csv_path(config: dict[str, str], args: argparse.Namespace) -> Path:
    override = getattr(args, f"{config['method']}_csv", None)
    if override:
        return Path(override)
    return resolve_template(config["csv_template"], args.query_id, args.mode, args.term)


def top_rows_for_method(config: dict[str, str], args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, str]]:
    csv_path = method_csv_path(config, args)
    if not csv_path.exists():
        if args.allow_missing:
            print(f"[WARN] Missing {config['method']}: {csv_path}")
            return [], {"csv_path": str(csv_path), "rank_col": config["rank_col"], "image_col": "", "yaw_col": ""}
        raise FileNotFoundError(f"Missing {config['method']} CSV: {csv_path}")

    rows, fieldnames = read_csv(csv_path)
    rank_col = config["rank_col"]
    if rank_col not in fieldnames:
        raise ValueError(f"{config['method']} CSV missing rank column {rank_col}: {csv_path}")

    image_col = detect_col(fieldnames, IMAGE_COL_CANDIDATES)
    yaw_col = detect_col(fieldnames, YAW_COL_CANDIDATES)
    sorted_rows = sorted(rows, key=lambda row: to_float(row.get(rank_col)))
    top_rows = sorted_rows[: args.top_k]
    meta = {"csv_path": str(csv_path), "rank_col": rank_col, "image_col": image_col or "", "yaw_col": yaw_col or ""}
    return top_rows, meta


def collect_review_items(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    items_by_key: dict[str, dict[str, str]] = {}
    method_summaries: list[dict[str, str]] = []

    for config in METHOD_CONFIGS:
        method = config["method"]
        rows, meta = top_rows_for_method(config, args)
        method_summaries.append({"method": method, "top_count": str(len(rows)), **meta})
        image_col = meta["image_col"]
        yaw_col = meta["yaw_col"]
        score_col = None
        if rows:
            score_col = detect_col(list(rows[0].keys()), SCORE_COL_CANDIDATES)

        for row in rows:
            key = image_key(row, image_col, yaw_col)
            if not key:
                continue

            item = items_by_key.get(key)
            if item is None:
                item = {
                    "review_id": f"{args.query_id}_{len(items_by_key) + 1:04d}",
                    "query_id": args.query_id,
                    "mode": args.mode,
                    "term": args.term,
                    "dedupe_key": key,
                    "pano_id": row.get("pano_id", ""),
                    "yaw": row.get(yaw_col, "") if yaw_col else "",
                    "lng": row.get("lng", ""),
                    "lat": row.get("lat", ""),
                    "image_path": row.get(image_col, "") if image_col else "",
                    "copied_image_path": "",
                    "methods_present": "",
                    "num_methods_present": "0",
                    "human_physical_label": "",
                    "human_affective_label": "",
                    "human_overall_label": "",
                    "notes": "",
                }
                items_by_key[key] = item

            rank_value = row.get(meta["rank_col"], "")
            item[f"{method}_rank"] = rank_value
            item[f"{method}_source_csv"] = meta["csv_path"]
            if score_col:
                item[f"{method}_score"] = row.get(score_col, "")

    method_names = [config["method"] for config in METHOD_CONFIGS]
    items = list(items_by_key.values())
    for item in items:
        present = [method for method in method_names if item.get(f"{method}_rank", "")]
        item["methods_present"] = " | ".join(present)
        item["num_methods_present"] = str(len(present))
    return items, method_summaries


def write_csv(path: Path, rows: list[dict[str, str]], preferred_cols: list[str]) -> None:
    all_cols = list(preferred_cols)
    for row in rows:
        for col in row.keys():
            if col not in all_cols:
                all_cols.append(col)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect deduplicated top-k images from multiple methods for manual review.")
    parser.add_argument("--query_id", required=True, help="Query ID, e.g. M2.")
    parser.add_argument("--mode", default="m5", help="PlaceSeek mode, e.g. m5.")
    parser.add_argument("--term", required=True, help="Physical term, e.g. skyscraper.")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--output_root", default=str(REPO_ROOT / "4_FindTop20" / "outputs"))
    parser.add_argument("--allow_missing", action="store_true")

    for config in METHOD_CONFIGS:
        parser.add_argument(f"--{config['method']}_csv", help=f"Override input CSV for {config['method']}.")

    args = parser.parse_args()

    output_dir = Path(args.output_root) / f"{args.query_id}_{args.mode}_{args.term}"
    image_output_dir = output_dir / "images"
    items, method_summaries = collect_review_items(args)

    for item in items:
        copied = copy_image(item["image_path"], image_output_dir, item["review_id"])
        item["copied_image_path"] = copied

    preferred_cols = [
        "review_id",
        "query_id",
        "mode",
        "term",
        "dedupe_key",
        "pano_id",
        "yaw",
        "lng",
        "lat",
        "image_path",
        "copied_image_path",
        "methods_present",
        "num_methods_present",
    ]
    for config in METHOD_CONFIGS:
        method = config["method"]
        preferred_cols.extend([f"{method}_rank", f"{method}_score", f"{method}_source_csv"])
    preferred_cols.extend(["human_physical_label", "human_affective_label", "human_overall_label", "notes"])

    review_csv = output_dir / f"{args.query_id.lower()}_{args.mode}_{args.term}_top{args.top_k}_review_sheet.csv"
    summary_csv = output_dir / f"{args.query_id.lower()}_{args.mode}_{args.term}_top{args.top_k}_method_summary.csv"
    write_csv(review_csv, items, preferred_cols)
    write_csv(summary_csv, method_summaries, ["method", "top_count", "csv_path", "rank_col", "image_col", "yaw_col"])

    copied_count = sum(1 for item in items if item.get("copied_image_path"))
    print(f"[DONE] Review sheet: {review_csv}")
    print(f"[DONE] Method summary: {summary_csv}")
    print(f"[DONE] Copied images: {copied_count}/{len(items)} -> {image_output_dir}")


if __name__ == "__main__":
    main()
