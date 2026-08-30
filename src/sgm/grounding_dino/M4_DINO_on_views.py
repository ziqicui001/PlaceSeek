# M4 1.1_retrieval_Openclip
# 
# DINO_on_pano_maincsv.py
# 功能：对 pano-level 主 CSV 中的 best_view_path 跑 GroundingDINO
# prompt 由外部 txt/json 文件提供
#
#原来的
# python D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_on_views_M4.py `
#   --input_csv D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\cand_out_view2pano\bench_prompts_pano_ranked_baseline_q99.csv `
#   --output_csv D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_M4_out\dino_panos_bench.csv `
#   --prompt_file D:\AAG\Milano_SVI\lang2img\1.2_DINO\prompt_bank.txt `
#   --image_root D:\AAG\Milano_SVI\lang2img\0_Dataprocessing `
#   --config D:\AAG\DINO\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
#   --weights D:\AAG\DINO\weights\groundingdino_swint_ogc.pth `
#   --device cuda `
#   --box_threshold 0.35 `
#   --text_threshold 0.25


# python D:\AAG\Milano_SVI\lang2img\1.2_DINO\M4M5_DINO_on_views.py `
#   --input_csv D:\AAG\Milano_SVI\lang2img\0_M1_CLIP\M1_Output\M1_output.csv `
#   --output_csv D:\AAG\Milano_SVI\lang2img\1.2_DINO\DINO_M5_out\M5_DINO_bench.csv `
#   --prompt_file D:\AAG\Milano_SVI\lang2img\1.2_DINO\prompt_bank.txt `
#   --image_root D:\AAG\Milano_SVI\lang2img\0_Dataprocessing `
#   --config D:\AAG\DINO\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
#   --weights D:\AAG\DINO\weights\groundingdino_swint_ogc.pth `
#   --device cuda `
#   --box_threshold 0.35 `
#   --text_threshold 0.25

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from groundingdino.util.inference import load_model, load_image, predict


def norm_path(p: str) -> str:
    return str(Path(p))


def join_image_path(image_root: str, view_path: str) -> str:
    vp = norm_path(view_path)
    if os.path.isabs(vp):
        return vp
    return str(Path(image_root) / vp)


def load_prompts(prompt_file: str) -> list[str]:
    p = Path(prompt_file)
    if not p.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "prompts" in data:
            data = data["prompts"]
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("JSON prompt file must be a list[str] or {'prompts':[...]} ")
        prompts = [x.strip() for x in data if x.strip()]
    else:
        # txt / other text-like file: one prompt per line
        prompts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if not prompts:
        raise ValueError(f"No valid prompts found in: {prompt_file}")
    return prompts


def _to_xyxy_pixel(box, img_w, img_h):
    """
    box: iterable of 4 numbers from GroundingDINO predict()
    Robustly convert to pixel xyxy.
    Supports:
      - xyxy in pixels
      - xyxy normalized (0..1)
      - cxcywh normalized or pixels
    """
    a, b, c, d = [float(x) for x in box]

    is_normalized = max(a, b, c, d) <= 1.5
    looks_like_cxcywh = (c <= 1.5 and d <= 1.5) or (c < a) or (d < b)

    if looks_like_cxcywh:
        cx, cy, w, h = a, b, c, d
        if is_normalized:
            cx, w = cx * img_w, w * img_w
            cy, h = cy * img_h, h * img_h
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
    else:
        x1, y1, x2, y2 = a, b, c, d
        if is_normalized:
            x1, x2 = x1 * img_w, x2 * img_w
            y1, y2 = y1 * img_h, y2 * img_h

    x1, x2 = sorted([max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))])
    y1, y2 = sorted([max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))])
    return x1, y1, x2, y2


def boxes_to_json(boxes_any, logits, phrases, img_w, img_h, label_fallback="bench"):
    bboxes = []
    max_score = 0.0
    max_area_ratio = 0.0

    n = len(logits)
    for i in range(n):
        score = float(logits[i])
        x1, y1, x2, y2 = _to_xyxy_pixel(boxes_any[i].tolist(), img_w, img_h)

        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        area_ratio = (w * h) / float(img_w * img_h) if img_w and img_h else 0.0

        label = phrases[i] if phrases and i < len(phrases) and phrases[i] else label_fallback

        bboxes.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "score": score,
                "label": label,
                "area_ratio": area_ratio,
            }
        )
        max_score = max(max_score, score)
        max_area_ratio = max(max_area_ratio, area_ratio)

    bboxes.sort(key=lambda d: d["score"], reverse=True)
    feats = {
        "dino_max_score": max_score,
        "dino_max_area_ratio": max_area_ratio,
        "dino_num_boxes": len(bboxes),
    }
    return json.dumps(bboxes, ensure_ascii=False), feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, help="Input pano-level main CSV")
    ap.add_argument("--output_csv", required=True, help="Output CSV to write DINO results")
    ap.add_argument("--prompt_file", required=True, help="TXT/JSON file containing prompts")
    ap.add_argument("--image_root", default="", help="Optional root folder if best_view_path is relative")
    ap.add_argument("--config", required=True, help="GroundingDINO config file path")
    ap.add_argument("--weights", required=True, help="GroundingDINO weights checkpoint path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="Inference device")
    ap.add_argument("--box_threshold", type=float, default=0.35, help="DINO box threshold")
    ap.add_argument("--text_threshold", type=float, default=0.25, help="DINO text threshold")
    ap.add_argument("--max_rows", type=int, default=-1, help="For debugging; -1 means all rows")
    ap.add_argument("--fail_log", default="dino_failures.csv", help="Failed rows log CSV path")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    required_cols = [
        "pano_id",
        "best_yaw",
        "lng",
        "lat",
        "best_view_path",
        "best_view_score",
        "prompt_best",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    prompts = load_prompts(args.prompt_file)
    print(f"Loaded {len(prompts)} prompts from {args.prompt_file}")

    model = load_model(args.config, args.weights)
    model = model.to(args.device)
    model.eval()

    out_rows = []
    fail_rows = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="GroundingDINO on pano best views"):
        pano_id = row["pano_id"]
        best_yaw = row["best_yaw"]
        lng = row["lng"]
        lat = row["lat"]
        view_path = row["best_view_path"]
        clip_score = row["best_view_score"]
        clip_prompt_best = row.get("prompt_best", "")
        rank = row["rank"] if "rank" in row.index else None
        num_views = row["num_views"] if "num_views" in row.index else None
        num_views_above_thresh = row["num_views_above_thresh"] if "num_views_above_thresh" in row.index else None

        img_path = join_image_path(args.image_root, str(view_path))

        if not Path(img_path).exists():
            fail_rows.append(
                {
                    "row_index": idx,
                    "pano_id": pano_id,
                    "best_view_path": view_path,
                    "img_path": img_path,
                    "error": "image_not_found",
                }
            )
            continue

        try:
            image_source, image = load_image(img_path)
            img_h, img_w = image_source.shape[:2]
        except Exception as e:
            fail_rows.append(
                {
                    "row_index": idx,
                    "pano_id": pano_id,
                    "best_view_path": view_path,
                    "img_path": img_path,
                    "error": f"load_image_failed: {repr(e)}",
                }
            )
            continue

        best_dino_prompt = None
        best_bboxes_json = "[]"
        best_feats = {"dino_max_score": 0.0, "dino_max_area_ratio": 0.0, "dino_num_boxes": 0}
        best_count_t = 0

        for prompt in prompts:
            try:
                boxes, logits, phrases = predict(
                    model=model,
                    image=image,
                    caption=prompt,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    device=args.device,
                )

                count_t = int((logits > args.box_threshold).sum().item()) if hasattr(logits, "sum") else len(logits)

                bboxes_json, feats = boxes_to_json(
                    boxes, logits, phrases, img_w, img_h, label_fallback=prompt
                )

                if feats["dino_max_score"] > best_feats["dino_max_score"]:
                    best_dino_prompt = prompt
                    best_bboxes_json = bboxes_json
                    best_feats = feats
                    best_count_t = count_t

            except Exception:
                continue

        out_rows.append(
            {
                "rank": rank,
                "pano_id": pano_id,
                "best_yaw": best_yaw,
                "lng": lng,
                "lat": lat,
                "best_view_path": view_path,
                "img_path": img_path,
                "clip_best_view_score": float(clip_score),
                "clip_prompt_best": clip_prompt_best,
                "num_views": num_views,
                "num_views_above_thresh": num_views_above_thresh,
                "dino_prompt_best": best_dino_prompt if best_dino_prompt is not None else "",
                "dino_max_score": float(best_feats["dino_max_score"]),
                "dino_count_at_box_threshold": int(best_count_t),
                "dino_max_area_ratio": float(best_feats["dino_max_area_ratio"]),
                "dino_num_boxes": int(best_feats["dino_num_boxes"]),
                "bboxes_json": best_bboxes_json,
                "img_w": int(img_w),
                "img_h": int(img_h),
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.output_csv, index=False)

    if fail_rows:
        pd.DataFrame(fail_rows).to_csv(args.fail_log, index=False)

    print(f"[OK] Wrote: {args.output_csv} ({len(out_df)} rows)")
    if fail_rows:
        print(f"[WARN] Failures: {len(fail_rows)} rows -> {args.fail_log}")


if __name__ == "__main__":
    main()