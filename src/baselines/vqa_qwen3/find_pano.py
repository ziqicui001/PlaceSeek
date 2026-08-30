# python 0_M3_Qwen3/find_pano.py --query_id P4
# python 0_M3_Qwen3/find_pano.py --query_id P4 --top_n 20 --mode both
# python 0_M3_Qwen3/find_pano.py --csv_path 0_M3_Qwen3/M3_Results/P4/p4_qwen_judged.csv --top_n 20

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "0_M3_Qwen3" / "M3_Results"
DEFAULT_PANO_FOLDER = REPO_ROOT / "pano_all"
DEFAULT_IMAGE_ROOT = REPO_ROOT / "0_Dataprocessing"


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def find_default_csv(query_id: str, results_root: Path) -> Path:
    return results_root / query_id / f"{query_id.lower()}_qwen_judged.csv"


def safe_part(value: object, max_len: int = 80) -> str:
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "na"
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text)
    return safe[:max_len].strip("_") or "na"


def format_score(value: object) -> str:
    try:
        return f"{float(value):.2f}"
    except Exception:
        return "na"


def resolve_image_path(value: object, image_root: Path) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    return image_root / path


def find_full_pano(pano_id: str, pano_folder: Path) -> Path | None:
    for ext in [".jpg", ".jpeg", ".png"]:
        path = pano_folder / f"{pano_id}{ext}"
        if path.exists():
            return path
    return None


def make_prefix(row, fallback_rank: int) -> str:
    rank = row.get("rank", fallback_rank)
    try:
        rank_text = f"{int(rank):03d}"
    except Exception:
        rank_text = f"{fallback_rank:03d}"

    pano_id = safe_part(row.get("pano_id", "unknown"), max_len=60)
    yaw = safe_part(row.get("best_yaw", "na"), max_len=20)
    label = safe_part(row.get("qwen_match_label", "na"), max_len=20)
    score = format_score(row.get("qwen_overall_score", "na"))
    return f"{rank_text}_label{label}_score{score}_{pano_id}_yaw{yaw}"


def copy_qwen_images(
    csv_path: Path,
    output_folder: Path,
    mode: str,
    image_col: str,
    image_root: Path,
    pano_folder: Path,
    top_n: int | None,
    matched_only: bool,
) -> None:
    import pandas as pd

    df = pd.read_csv(csv_path)
    if "pano_id" not in df.columns:
        raise ValueError(f"CSV must contain a pano_id column: {csv_path}")
    if mode in {"view", "both"} and image_col not in df.columns:
        raise ValueError(f"CSV must contain image column {image_col!r}: {csv_path}")

    if matched_only and "qwen_match_label" in df.columns:
        df = df[df["qwen_match_label"].astype(str).str.strip().isin({"1", "yes", "true", "True"})].copy()

    if top_n is not None:
        df = df.head(top_n).copy()

    output_folder.mkdir(parents=True, exist_ok=True)
    copied_view = 0
    copied_pano = 0
    missing_view = 0
    missing_pano = 0

    for idx, row in df.reset_index(drop=True).iterrows():
        prefix = make_prefix(row, idx + 1)

        if mode in {"view", "both"}:
            src = resolve_image_path(row.get(image_col), image_root)
            if src and src.exists():
                dst = output_folder / f"{prefix}_view{src.suffix.lower()}"
                shutil.copy2(src, dst)
                copied_view += 1
            else:
                print(f"[WARN] Missing view image: {row.get(image_col)}")
                missing_view += 1

        if mode in {"pano", "both"}:
            pano_id = str(row.get("pano_id", "")).strip()
            src = find_full_pano(pano_id, pano_folder)
            if src:
                dst = output_folder / f"{prefix}_pano{src.suffix.lower()}"
                shutil.copy2(src, dst)
                copied_pano += 1
            else:
                print(f"[WARN] Missing full pano image: {pano_id}")
                missing_pano += 1

    review_csv = output_folder / "selected_rows.csv"
    df.to_csv(review_csv, index=False, encoding="utf-8-sig")

    print("\n====== Done ======")
    print(f"CSV:           {csv_path}")
    print(f"Output folder: {output_folder}")
    print(f"Mode:          {mode}")
    print(f"Rows selected: {len(df)}")
    print(f"View copied:   {copied_view}")
    print(f"View missing:  {missing_view}")
    print(f"Pano copied:   {copied_pano}")
    print(f"Pano missing:  {missing_pano}")
    print(f"Review CSV:    {review_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy M3 Qwen-judged pano/view images for quick review.")
    parser.add_argument("--query_id", help="Query ID, e.g. P4. Used to infer M3_Results/<query>/<query>_qwen_judged.csv.")
    parser.add_argument("--csv_path", help="Qwen judged CSV path. Overrides --query_id inference.")
    parser.add_argument("--results_root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output_folder", help="Output folder. Defaults to M3_Results/<query_id>/qwen_review_images.")
    parser.add_argument("--mode", choices=["view", "pano", "both"], default="view",
                        help="view copies Qwen judged view images; pano copies full pano_all images; both copies both.")
    parser.add_argument("--image_col", default="best_view_path", help="CSV column for the judged view image.")
    parser.add_argument("--image_root", default=str(DEFAULT_IMAGE_ROOT), help="Root for relative view image paths.")
    parser.add_argument("--pano_folder", default=str(DEFAULT_PANO_FOLDER), help="Folder containing full pano images.")
    parser.add_argument("--top_n", type=int, help="Copy only top N rows from the judged CSV.")
    parser.add_argument("--matched_only", action="store_true", help="Only copy rows with qwen_match_label == 1.")
    args = parser.parse_args()

    if not args.csv_path and not args.query_id:
        raise ValueError("Pass either --query_id or --csv_path.")

    results_root = resolve_path(args.results_root)
    if args.csv_path:
        csv_path = resolve_path(args.csv_path)
        query_id = args.query_id or csv_path.parent.name
    else:
        query_id = str(args.query_id)
        csv_path = find_default_csv(query_id, results_root)

    if not csv_path.exists():
        raise FileNotFoundError(f"Qwen judged CSV not found: {csv_path}")

    output_folder = resolve_path(args.output_folder) if args.output_folder else (
        results_root / query_id / "qwen_review_images"
    )

    copy_qwen_images(
        csv_path=csv_path,
        output_folder=output_folder,
        mode=args.mode,
        image_col=args.image_col,
        image_root=resolve_path(args.image_root),
        pano_folder=resolve_path(args.pano_folder),
        top_n=args.top_n,
        matched_only=args.matched_only,
    )


if __name__ == "__main__":
    main()
