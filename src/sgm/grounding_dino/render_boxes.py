# render_boxes_pano_dino.py
# 功能：对当前 pano-level DINO 结果 CSV 直接渲染 bbox
#
# PowerShell 示例：
# D:\AAG\Milano_SVI\lang2img\1.2_DINO\render_boxes.py `
#   --input_csv D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_M5_out\M5_DINO_bench.csv `
#   --out_dir D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_M5_out\renders_bench `
#   --topn 50 `
#   --min_score 0.30 `
#   --sort_by dino_max_score

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import pandas as pd
from tqdm import tqdm


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def draw_boxes(image, bboxes: List[Dict[str, Any]]):
    for b in bboxes:
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        score = float(b.get("score", 0.0))
        label = str(b.get("label", "obj"))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label}:{score:.2f}"
        cv2.putText(
            image,
            text,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="Pano-level DINO result CSV")
    ap.add_argument("--out_dir", required=True, help="Output directory for rendered images")
    ap.add_argument("--topn", type=int, default=None, help="Render top-N rows after sorting")
    ap.add_argument("--min_score", type=float, default=0.0, help="Only draw boxes with score >= min_score")
    ap.add_argument(
        "--sort_by",
        default="rank",
        choices=["rank", "dino_max_score", "clip_best_view_score", "clip_score_bank_top2mean"],
        help="Which column to sort by before rendering",
    )
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    df = pd.read_csv(args.input_csv)

    required_cols = ["pano_id", "best_yaw", "img_path", "bboxes_json"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    if args.sort_by in df.columns:
        ascending = True if args.sort_by == "rank" else False
        df = df.sort_values(args.sort_by, ascending=ascending).reset_index(drop=True)

    subset = df.copy() if args.topn is None else df.head(args.topn).copy()

    rendered = 0
    for _, r in tqdm(subset.iterrows(), total=len(subset), desc="Rendering pano-level DINO results"):
        pano_id = str(r["pano_id"])
        best_yaw = r["best_yaw"]
        img_path = str(r["img_path"])

        img = cv2.imread(img_path)
        if img is None:
            continue

        try:
            bboxes = json.loads(r["bboxes_json"]) if isinstance(r["bboxes_json"], str) else []
        except Exception:
            bboxes = []

        bboxes = [b for b in bboxes if float(b.get("score", 0.0)) >= args.min_score]
        img = draw_boxes(img, bboxes)

        rank_str = f"{int(r['rank']):04d}" if "rank" in r.index and pd.notna(r["rank"]) else "norank"
        out_name = f"{rank_str}_{pano_id}_{best_yaw}_render.jpg"
        cv2.imwrite(str(Path(args.out_dir) / out_name), img)
        rendered += 1

    print(f"[OK] Rendered {rendered} images to {args.out_dir}")


if __name__ == "__main__":
    main()