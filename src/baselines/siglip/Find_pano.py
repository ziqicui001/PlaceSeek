# python 0_B1_SigLIP/Find_pano.py --query_id M4
# python 0_B1_SigLIP/Find_pano.py --query_id A3 --top_n 50
# python 0_B1_SigLIP/Find_pano.py --csv_path 0_B1_SigLIP/B1_Results/A3/a3_candidates_baseline_q99_top2mean.csv

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


REPO_ROOT           = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_FOLDER = REPO_ROOT / "pano_all"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "0_B1_SigLIP" / "B1_Results"


def find_default_csv(query_id: str, results_root: Path, baseline_quantile: float) -> Path:
    qtag = query_id.lower()
    q    = int(baseline_quantile * 100)
    return results_root / query_id / f"{qtag}_candidates_baseline_q{q}_top2mean.csv"


def copy_panos(csv_path: Path, image_folder: Path, output_folder: Path, top_n: int | None) -> None:
    import pandas as pd

    output_folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if "pano_id" not in df.columns:
        raise ValueError(f"CSV must contain a pano_id column: {csv_path}")

    if top_n is not None:
        df = df.head(top_n)

    pano_ids   = df["pano_id"].astype(str).unique()
    extensions = [".jpg", ".jpeg", ".png"]

    copied  = 0
    missing = 0

    for rank, pano_id in enumerate(pano_ids, start=1):
        found = False
        for ext in extensions:
            img_path = image_folder / f"{pano_id}{ext}"
            if img_path.exists():
                dst = output_folder / f"{rank:03d}_{pano_id}{ext}"
                shutil.copy2(img_path, dst)
                copied += 1
                found   = True
                break
        if not found:
            print(f"[WARN] Missing pano image: {pano_id}")
            missing += 1

    print("\n====== Done ======")
    print(f"CSV:           {csv_path}")
    print(f"Image folder:  {image_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Copied:        {copied}")
    print(f"Missing:       {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy pano images from B1 (SigLIP) candidate CSV.")
    parser.add_argument("--query_id",     help="Query ID, e.g. A3. Used to infer the default B1 result CSV.")
    parser.add_argument("--csv_path",     help="Candidate CSV path. Overrides --query_id inference.")
    parser.add_argument("--image_folder", default=str(DEFAULT_IMAGE_FOLDER),
                        help="Folder containing full panorama images.")
    parser.add_argument("--output_folder", help="Output folder. Defaults to B1_Results/<query_id>/pano_images.")
    parser.add_argument("--results_root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--baseline_quantile", type=float, default=0.99)
    parser.add_argument("--top_n", type=int, help="Copy only top N candidate panos.")
    args = parser.parse_args()

    if not args.csv_path and not args.query_id:
        raise ValueError("Pass either --query_id or --csv_path.")

    results_root = Path(args.results_root)
    if not results_root.is_absolute():
        results_root = REPO_ROOT / results_root

    if args.csv_path:
        csv_path = Path(args.csv_path)
        if not csv_path.is_absolute():
            csv_path = REPO_ROOT / csv_path
        query_id = args.query_id or csv_path.parent.name
    else:
        query_id = args.query_id
        csv_path = find_default_csv(query_id, results_root, args.baseline_quantile)

    image_folder = Path(args.image_folder)
    if not image_folder.is_absolute():
        image_folder = REPO_ROOT / image_folder

    if args.output_folder:
        output_folder = Path(args.output_folder)
        if not output_folder.is_absolute():
            output_folder = REPO_ROOT / output_folder
    else:
        output_folder = results_root / query_id / "pano_images"

    copy_panos(csv_path, image_folder, output_folder, args.top_n)


if __name__ == "__main__":
    main()
