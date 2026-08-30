 
#python 8_Ablation_SemanticGrounded/scripts/make_annotation_sheet.py `
#  --elements tree `
#  --top_k 20 `
#  --output_csv 8_Ablation_SemanticGrounded/annotations/tree_annotation_sheet.xlsx `
#  --image_output_root 8_Ablation_SemanticGrounded/annotations/top20_images

"""

Prepare top-k images and a manual annotation sheet for semantic ablation.

For each element/query, this script prefers the combined
`clip_dino_qwen/ranking_reranked.csv` because that file contains `clip_rank`,
`dino_rank`, and `qwen_rank` for the same candidate pool. It then extracts
method-specific top-k images, copies them into annotation folders, and writes one
CSV/XLSX for manual checking.

Fill `human_label` with:
  1 = not match
  2 = may not match
  3 = probably match
  4 = absolutely match

Example:
  python 8_Ablation_SemanticGrounded/scripts/make_annotation_sheet.py --top_k 20
"""

# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
ABLATION_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_RESULTS_ROOT = ABLATION_ROOT / "results"
DEFAULT_OUTPUT = ABLATION_ROOT / "annotations" / "semantic_grounded_annotation_sheet.csv"
DEFAULT_IMAGE_OUTPUT_ROOT = ABLATION_ROOT / "annotations" / "top20_images"

METHODS = ["clip_only", "clip_dino", "clip_dino_qwen"]


def write_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            df.to_excel(output_path, index=False, engine="openpyxl")
        except ImportError as exc:
            raise ImportError("Writing Excel requires openpyxl. Install it in this environment first.") from exc
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")


def first_existing(row: pd.Series, names: list[str], default: str = ""):
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def safe_filename(value: str, max_len: int = 120) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned[:max_len] or "item"


def choose_ranking_csv(method_dir: Path, preferred_name: str, fallback_name: str) -> Path | None:
    preferred = method_dir / preferred_name
    if preferred.exists():
        return preferred

    fallback = method_dir / fallback_name
    if fallback.exists():
        return fallback

    return None


def sorted_topk(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rank_col = None
    for candidate in ["final_rank", "qwen_rank", "dino_rank", "clip_rank", "rank"]:
        if candidate in df.columns:
            rank_col = candidate
            break

    if rank_col is None:
        return df.head(top_k).copy()

    out = df.copy()
    out[rank_col] = pd.to_numeric(out[rank_col], errors="coerce")
    out = out.sort_values(rank_col, ascending=True, kind="mergesort")
    return out.head(top_k).copy()


def method_rank_col(method: str, df: pd.DataFrame) -> str | None:
    preferred = {
        "clip_only": ["clip_rank", "rank"],
        "clip_dino": ["dino_rank", "final_rank", "rank"],
        "clip_dino_qwen": ["qwen_rank", "final_rank", "rank"],
    }
    for col in preferred.get(method, ["final_rank", "rank"]):
        if col in df.columns:
            return col
    return None


def sorted_topk_for_method(df: pd.DataFrame, method: str, top_k: int) -> tuple[pd.DataFrame, str]:
    rank_col = method_rank_col(method, df)
    if rank_col is None:
        return df.head(top_k).copy(), ""

    out = df.copy()
    out[rank_col] = pd.to_numeric(out[rank_col], errors="coerce")
    out = out.dropna(subset=[rank_col])
    out = out.sort_values(rank_col, ascending=True, kind="mergesort")
    return out.head(top_k).copy(), rank_col


def copy_image_for_annotation(
    image_path_text: str,
    image_output_dir: Path,
    element: str,
    method: str,
    rank: int | str,
    pano_id: str,
) -> str:
    image_path = Path(str(image_path_text))
    if not image_path.exists():
        return ""

    image_output_dir.mkdir(parents=True, exist_ok=True)
    suffix = image_path.suffix or ".jpg"
    try:
        rank_text = f"{int(float(rank)):03d}"
    except Exception:
        rank_text = safe_filename(rank)

    out_name = f"{rank_text}_{safe_filename(element)}_{safe_filename(method)}_{safe_filename(pano_id)}{suffix}"
    out_path = image_output_dir / out_name
    shutil.copy2(image_path, out_path)
    return str(out_path)


def append_annotation_rows(
    rows: list[dict],
    df: pd.DataFrame,
    element: str,
    method: str,
    source_csv: Path,
    image_output_root: Path,
    top_k: int,
    missing_images: list[str],
) -> int:
    top_df, rank_col = sorted_topk_for_method(df, method, top_k)
    image_output_dir = image_output_root / element / method
    copied_count = 0

    for idx, row in top_df.iterrows():
        rank = first_existing(row, [rank_col, "final_rank", "qwen_rank", "dino_rank", "clip_rank", "rank"], idx + 1)
        original_rank = first_existing(row, ["original_rank", "rank"], "")
        pano_id = first_existing(row, ["pano_id"])
        image_path = first_existing(row, ["img_path", "best_view_path", "view_path", "image_path"])
        copied_image_path = copy_image_for_annotation(
            image_path_text=image_path,
            image_output_dir=image_output_dir,
            element=element,
            method=method,
            rank=rank,
            pano_id=str(pano_id),
        )
        if copied_image_path:
            copied_count += 1
        else:
            missing_images.append(str(image_path))

        rows.append(
            {
                "element": element,
                "method": method,
                "source_csv": str(source_csv),
                "rank": rank,
                "rank_col_used": rank_col,
                "original_rank": original_rank,
                "pano_id": pano_id,
                "image_path": image_path,
                "copied_image_path": copied_image_path,
                "qwen_crop_path": first_existing(row, ["qwen_crop_path"]),
                "clip_score": first_existing(row, ["clip_best_view_score", "best_view_score"]),
                "dino_score": first_existing(row, ["dino_max_score"]),
                "dino_num_boxes": first_existing(row, ["dino_num_boxes"]),
                "qwen_is_target": first_existing(row, ["qwen_is_target"]),
                "qwen_confidence": first_existing(row, ["qwen_confidence"]),
                "human_label": "",
                "notes": "",
            }
        )

    return copied_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy top-k images and build a manual annotation CSV.")
    parser.add_argument("--results_root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output_csv", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--image_output_root", default=str(DEFAULT_IMAGE_OUTPUT_ROOT))
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--elements", nargs="+", help="Only export selected elements, e.g. bench tree.")
    parser.add_argument("--ranking_name", default="ranking_reranked.csv")
    parser.add_argument("--fallback_ranking_name", default="ranking.csv")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    image_output_root = Path(args.image_output_root)
    selected_elements = {item.strip() for item in args.elements} if args.elements else None
    rows = []
    copied_count = 0
    missing_images = []

    for element_dir in sorted(path for path in results_root.iterdir() if path.is_dir()):
        element = element_dir.name
        if selected_elements is not None and element not in selected_elements:
            continue

        combined_csv = choose_ranking_csv(element_dir / "clip_dino_qwen", args.ranking_name, args.fallback_ranking_name)
        if combined_csv is not None:
            combined_df = pd.read_csv(combined_csv)
            for method in METHODS:
                copied_count += append_annotation_rows(
                    rows=rows,
                    df=combined_df,
                    element=element,
                    method=method,
                    source_csv=combined_csv,
                    image_output_root=image_output_root,
                    top_k=args.top_k,
                    missing_images=missing_images,
                )
            continue

        # Fallback for incomplete runs where only per-method CSVs exist. Note that
        # clip_dino/ranking.csv may still carry the original CLIP rank unless it
        # has been reranked separately.
        for method in METHODS:
            method_dir = element_dir / method
            ranking_csv = choose_ranking_csv(method_dir, args.ranking_name, args.fallback_ranking_name)
            if ranking_csv is None:
                continue
            copied_count += append_annotation_rows(
                rows=rows,
                df=pd.read_csv(ranking_csv),
                element=element,
                method=method,
                source_csv=ranking_csv,
                image_output_root=image_output_root,
                top_k=args.top_k,
                missing_images=missing_images,
            )

    if not rows:
        raise FileNotFoundError(
            f"No {args.ranking_name} or {args.fallback_ranking_name} files found under: {results_root}"
        )

    out_df = pd.DataFrame(rows)
    output_csv = Path(args.output_csv)
    write_table(out_df, output_csv)
    print(f"[OK] Wrote annotation sheet: {output_csv} ({len(out_df)} rows)")
    print(f"[OK] Copied images: {copied_count} -> {image_output_root}")
    if missing_images:
        missing_log = output_csv.parent / "missing_topk_images.txt"
        missing_log.write_text("\n".join(missing_images), encoding="utf-8")
        print(f"[WARN] Missing images: {len(missing_images)} -> {missing_log}")


if __name__ == "__main__":
    main()
