# python 1.2_DINO/render_dino_query.py --query_id A3 --mode m5 --term runway --min_score 0.30
# python 1.2_DINO/render_dino_query.py --query_id M2 --mode m4 --term skyscraper --topn 50 --min_score 0.30


"""
Render GroundingDINO boxes for query-level DINO results.

Examples:
    # Render M5 DINO results for M2/skyscraper
    python 1.2_DINO/render_dino_query.py --query_id M2 --mode m5 --term skyscraper --topn 50 --min_score 0.30

    # Render M4 DINO results for M2/skyscraper
    python 1.2_DINO/render_dino_query.py --query_id M2 --mode m4 --term skyscraper --topn 50 --min_score 0.30
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DINO_DIR = REPO_ROOT / "1.2_DINO"
RENDER_SCRIPT = DINO_DIR / "render_boxes.py"
DEFAULT_DINO_ROOT = DINO_DIR / "DINO_Results"


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def infer_input_csv(dino_root: Path, query_id: str, mode: str, term: str) -> Path:
    return dino_root / query_id / mode / term / f"{query_id.lower()}_{mode}_{term}_dino.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render DINO bounding boxes for one query/mode/term result.")
    parser.add_argument("--query_id", required=True, help="Query ID, e.g. M2.")
    parser.add_argument("--mode", required=True, choices=["m4", "m5"], help="DINO result mode.")
    parser.add_argument("--term", required=True, help="Physical term, e.g. skyscraper.")
    parser.add_argument("--input_csv", help="Optional manual DINO CSV override.")
    parser.add_argument("--dino_root", default=str(DEFAULT_DINO_ROOT))
    parser.add_argument("--out_dir", help="Output render directory. Defaults to DINO_Results/<query>/<mode>/<term>/renders.")
    parser.add_argument("--topn", type=int, default=50)
    parser.add_argument("--min_score", type=float, default=0.30)
    parser.add_argument("--sort_by", default="rank", choices=["rank", "dino_max_score", "clip_best_view_score", "clip_score_bank_top2mean"])
    args = parser.parse_args()

    dino_root = resolve_path(args.dino_root)
    input_csv = resolve_path(args.input_csv) if args.input_csv else infer_input_csv(dino_root, args.query_id, args.mode, args.term)
    if not input_csv.exists():
        raise FileNotFoundError(f"DINO CSV not found: {input_csv}")

    out_dir = resolve_path(args.out_dir) if args.out_dir else input_csv.parent / "renders"

    cmd = [
        sys.executable,
        str(RENDER_SCRIPT),
        "--input_csv",
        str(input_csv),
        "--out_dir",
        str(out_dir),
        "--min_score",
        str(args.min_score),
        "--sort_by",
        args.sort_by,
    ]
    if args.topn is not None:
        cmd.extend(["--topn", str(args.topn)])

    print("Rendering DINO boxes:")
    print(f"Input CSV: {input_csv}")
    print(f"Output dir: {out_dir}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
