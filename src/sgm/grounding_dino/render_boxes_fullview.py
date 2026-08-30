# render_boxes.py
# 功能：对最终 final_rank.csv（或 dino_views.csv）里选出的图片进行画框输出。
#默认：按 pano-level 的 best_img_path 来渲染 top-N（推荐）。也支持直接渲染 view-level CSV 的每行。
# python D:\AAG\Milano_SVI\lang2img\render_boxes.py `
#  --mode pano_best `
#  --final_rank_csv D:\AAG\Milano_SVI\lang2img\cand_out\final_rank_bench.csv `
#  --dino_views_csv D:\AAG\Milano_SVI\lang2img\cand_out\dino_views_bench.csv `
#  --out_dir D:\AAG\Milano_SVI\lang2img\cand_out\renders_bench `
#  --topn 8 `
#  --min_score 0.30

import argparse
import json
import os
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
        cv2.putText(image, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["pano_best", "views"],
        default="pano_best",
        help="pano_best: use final_rank.csv + dino_views.csv to find bboxes for best view; views: render each row in dino_views.csv.",
    )
    ap.add_argument("--final_rank_csv", help="Required for mode=pano_best")
    ap.add_argument("--dino_views_csv", required=True, help="CSV from run_dino_on_views.py (contains bboxes_json)")
    ap.add_argument("--out_dir", required=True, help="Output directory for rendered images")
    ap.add_argument("--topn", type=int, default=100, help="Render top-N panos (mode=pano_best) or top-N view rows")
    ap.add_argument("--min_score", type=float, default=0.0, help="Only draw boxes with score >= min_score")
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    views = pd.read_csv(args.dino_views_csv)
    if "bboxes_json" not in views.columns or "img_path" not in views.columns:
        raise ValueError("dino_views_csv must contain columns: img_path, bboxes_json")

    if args.mode == "views":
        subset = views.head(args.topn).copy()
        for _, r in tqdm(subset.iterrows(), total=len(subset), desc="Rendering view-level"):
            img_path = str(r["img_path"])
            pano_id = str(r.get("pano_id", ""))
            yaw = str(r.get("yaw", ""))
            bboxes = json.loads(r["bboxes_json"]) if isinstance(r["bboxes_json"], str) else []
            bboxes = [b for b in bboxes if float(b.get("score", 0.0)) >= args.min_score]

            img = cv2.imread(img_path)
            if img is None:
                continue
            img = draw_boxes(img, bboxes)

            out_name = f"{pano_id}_{yaw}_render.jpg" if pano_id else f"{Path(img_path).stem}_render.jpg"
            cv2.imwrite(str(Path(args.out_dir) / out_name), img)

        print(f"[OK] Rendered {len(subset)} view images to {args.out_dir}")
        return

    # pano_best mode
    if not args.final_rank_csv:
        raise ValueError("--final_rank_csv is required for mode=pano_best")

    rank = pd.read_csv(args.final_rank_csv)
    need = ["pano_id", "best_img_path", "best_yaw"]
    miss = [c for c in need if c not in rank.columns]
    if miss:
        raise ValueError(f"final_rank_csv missing columns: {miss}")

    rank = rank.head(args.topn).copy()

    # Build lookup from (pano_id, img_path) -> bboxes_json
    # Safer: join by pano_id + yaw if present.
    has_yaw = "yaw" in views.columns
    view_index = None
    if has_yaw:
        view_index = views.set_index(["pano_id", "yaw"])
    else:
        view_index = views.set_index(["pano_id"])

    rendered = 0
    for _, r in tqdm(rank.iterrows(), total=len(rank), desc="Rendering pano-best"):
        pano_id = str(r["pano_id"])
        best_img_path = str(r["best_img_path"])
        best_yaw = r["best_yaw"]

        img = cv2.imread(best_img_path)
        if img is None:
            continue

        # fetch bboxes
        bboxes = []
        try:
            if has_yaw:
                key = (pano_id, best_yaw)
                rowv = view_index.loc[key]
            else:
                rowv = view_index.loc[pano_id]

            # if multiple rows, take first
            if isinstance(rowv, pd.DataFrame):
                rowv = rowv.iloc[0]
            bboxes = json.loads(rowv["bboxes_json"]) if isinstance(rowv["bboxes_json"], str) else []
        except Exception:
            # fallback: try match by img_path
            cand = views[(views["pano_id"].astype(str) == pano_id) & (views["img_path"].astype(str) == best_img_path)]
            if len(cand) > 0:
                bboxes = json.loads(cand.iloc[0]["bboxes_json"])

        bboxes = [b for b in bboxes if float(b.get("score", 0.0)) >= args.min_score]
        img = draw_boxes(img, bboxes)

        out_name = f"{pano_id}_{best_yaw}_best_render.jpg"
        cv2.imwrite(str(Path(args.out_dir) / out_name), img)
        rendered += 1

    print(f"[OK] Rendered {rendered} pano-best images to {args.out_dir}")


if __name__ == "__main__":
    main()