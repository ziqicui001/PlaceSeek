# aggregate_and_rerank.py
# 功能：把 dino_views.csv 聚合成 dino_panos.csv（pano-level）并输出 final_rank.csv（最终排序）。
#默认策略：先用 DINO 证据增强 CLIP，并记录每个 pano 最佳视角（best yaw / best view）。
# python D:\AAG\Milano_SVI\lang2img\aggregate_and_rerank.py `
#  --input_views_csv D:\AAG\Milano_SVI\lang2img\cand_out\dino_views_bench.csv `
#  --output_panos_csv D:\AAG\Milano_SVI\lang2img\cand_out\dino_panos_bench.csv `
#  --output_rank_csv D:\AAG\Milano_SVI\lang2img\cand_out\final_rank_bench.csv `
#  --topk 500

import argparse
import math
from typing import Dict, Tuple

import pandas as pd


def sigmoid(x: float) -> float:
    # stable sigmoid
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_views_csv", required=True, help="CSV output from run_dino_on_views.py")
    ap.add_argument("--output_panos_csv", required=True, help="Pano-level aggregated CSV")
    ap.add_argument("--output_rank_csv", required=True, help="Final ranked pano-level CSV")
    ap.add_argument(
        "--must_have_bench",
        action="store_true",
        help="If set, filter panos by a minimum DINO evidence threshold (with mild tolerance).",
    )
    ap.add_argument("--min_pano_max_score", type=float, default=0.20, help="Used only if --must_have_bench")
    ap.add_argument("--min_pano_count", type=int, default=1, help="Used only if --must_have_bench")
    ap.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Weight for DINO max_score evidence (after sigmoid).",
    )
    ap.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="Weight for DINO area evidence (max_area_ratio).",
    )
    ap.add_argument(
        "--gamma",
        type=float,
        default=0.25,
        help="Weight for DINO count evidence (log1p(pano_count)).",
    )
    ap.add_argument(
        "--clip_weight",
        type=float,
        default=1.0,
        help="Weight for CLIP score (pano best view CLIP score).",
    )
    ap.add_argument("--topk", type=int, default=500, help="Keep top-K after ranking (-1 for all)")
    args = ap.parse_args()

    df = pd.read_csv(args.input_views_csv)

    required_cols = [
        "pano_id",
        "yaw",
        "lng",
        "lat",
        "view_path",
        "img_path",
        "clip_view_score",
        "dino_max_score",
        "dino_count_at_box_threshold",
        "dino_max_area_ratio",
    ]
    miss = [c for c in required_cols if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns in views CSV: {miss}")

    # Best view by DINO max_score (tie-breaker by clip score)
    df_sorted = df.sort_values(
        by=["pano_id", "dino_max_score", "clip_view_score", "dino_max_area_ratio"],
        ascending=[True, False, False, False],
    )
    best_view = df_sorted.groupby("pano_id").head(1).copy()
    best_view = best_view.rename(
        columns={
            "yaw": "best_yaw",
            "view_path": "best_view_path",
            "img_path": "best_img_path",
            "clip_view_score": "best_clip_view_score",
            "dino_max_score": "best_view_dino_max_score",
            "dino_max_area_ratio": "best_view_dino_max_area_ratio",
            "dino_count_at_box_threshold": "best_view_dino_count",
        }
    )[
        [
            "pano_id",
            "lng",
            "lat",
            "best_yaw",
            "best_view_path",
            "best_img_path",
            "best_clip_view_score",
            "best_view_dino_max_score",
            "best_view_dino_max_area_ratio",
            "best_view_dino_count",
        ]
    ]

    # Pano-level aggregates across all views
    agg = df.groupby("pano_id").agg(
        pano_lng=("lng", "first"),
        pano_lat=("lat", "first"),
        pano_clip_max=("clip_view_score", "max"),
        pano_clip_mean=("clip_view_score", "mean"),
        pano_dino_max_score=("dino_max_score", "max"),
        pano_dino_sum_count=("dino_count_at_box_threshold", "sum"),
        pano_dino_max_area_ratio=("dino_max_area_ratio", "max"),
    )
    agg = agg.reset_index()

    panos = agg.merge(best_view, on="pano_id", how="left")

    # Final score (simple, stable default)
    # - CLIP term: best clip view
    # - DINO evidence: sigmoid(max_score) + area + log1p(count)
    dino_term = (
        args.alpha * panos["pano_dino_max_score"].apply(lambda x: sigmoid(float(x)))
        + args.beta * panos["pano_dino_max_area_ratio"].astype(float)
        + args.gamma * (panos["pano_dino_sum_count"].astype(float) + 1.0).apply(math.log)
    )
    panos["final_score"] = args.clip_weight * panos["pano_clip_max"].astype(float) + dino_term
    panos["dino_term"] = dino_term

    # Optional must-have constraint (mild)
    if args.must_have_bench:
        before = len(panos)
        panos = panos[
            (panos["pano_dino_max_score"] >= args.min_pano_max_score)
            | (panos["pano_dino_sum_count"] >= args.min_pano_count)
        ].copy()
        after = len(panos)
        print(f"[INFO] must_have_bench filter: {before} -> {after}")

    # Save pano aggregates (debug & analysis)
    panos.to_csv(args.output_panos_csv, index=False)

    # Rank
    rank = panos.sort_values(by=["final_score", "pano_dino_max_score", "pano_clip_max"], ascending=False).copy()
    if args.topk and args.topk > 0:
        rank = rank.head(args.topk).copy()

    rank.to_csv(args.output_rank_csv, index=False)
    print(f"[OK] Wrote pano aggregates: {args.output_panos_csv} ({len(panos)} rows)")
    print(f"[OK] Wrote final rank: {args.output_rank_csv} ({len(rank)} rows)")


if __name__ == "__main__":
    main()