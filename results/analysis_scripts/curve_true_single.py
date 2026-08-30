# plot_true_cumulative_success.py
#
# 功能：
# 1. 读取 pooled 人工标注 responses_ziqi.csv
# 2. 读取 5 个方法各自 top20 csv（带 Rank_Mx）
# 3. merge 回人工标注表
# 4. 基于 overall_match >= threshold 定义 success
# 5. 绘制 rank 1~top_k 的 true cumulative success curves
#    - cumulative success rate
#    - cumulative success count
# 6. 图例放在图外部（下方或右侧）
#
# PowerShell 示例：
# python D:\AAG\Milano_SVI\lang2img\4_Analysis\curve_true_single.py `
#   --responses_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\responses_ziqi.csv" `
#   --m1_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M1.csv" `
#   --m2_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M2.csv" `
#   --m3_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M3.csv" `
#   --m4_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M4.csv" `
#   --m5_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M5.csv" `
#   --out_dir "D:\AAG\Milano_SVI\lang2img\4_Analysis\plots_true" `
#   --top_k 20 `
#   --success_threshold 3 `
#   --legend_position bottom



import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHODS = ["M1", "M2", "M3", "M4", "M5"]


def choose_merge_keys(df_resp, df_top):
    if "pano_id" not in df_resp.columns or "pano_id" not in df_top.columns:
        raise ValueError("Both responses CSV and top CSV must contain 'pano_id'.")
    if "best_yaw" in df_resp.columns and "best_yaw" in df_top.columns:
        return ["pano_id", "best_yaw"]
    return ["pano_id"]


def prepare_top_df(top_csv_path, method):
    rank_col = f"Rank_{method}"
    df = pd.read_csv(top_csv_path)

    if rank_col not in df.columns:
        raise ValueError(f"{top_csv_path} missing required column: {rank_col}")

    keep_cols = ["pano_id", rank_col]
    if "best_yaw" in df.columns:
        keep_cols.insert(1, "best_yaw")

    df = df[keep_cols].copy()

    if "best_yaw" in df.columns:
        df["best_yaw"] = pd.to_numeric(df["best_yaw"], errors="coerce")
    df[rank_col] = pd.to_numeric(df[rank_col], errors="coerce")

    dedup_keys = ["pano_id"] + (["best_yaw"] if "best_yaw" in df.columns else [])
    df = df.drop_duplicates(subset=dedup_keys, keep="first").copy()
    return df


def merge_ranks(df_resp, method_to_csv):
    df = df_resp.copy()

    for method, csv_path in method_to_csv.items():
        df_top = prepare_top_df(csv_path, method)
        merge_keys = choose_merge_keys(df, df_top)

        before_n = len(df)
        df = df.merge(df_top, on=merge_keys, how="left")
        after_n = len(df)

        if before_n != after_n:
            raise RuntimeError(
                f"Row count changed after merging {method}. "
                f"Check duplicate keys in {csv_path}."
            )

    return df


def build_cumulative_table(df, method, top_k=20, success_threshold=3):
    rank_col = f"Rank_{method}"
    flag_col = f"top_20_{method}"

    sub = df[(df[flag_col] == 1) & (df[rank_col].notna())].copy()
    sub = sub[sub[rank_col] <= top_k].copy()
    sub = sub.sort_values(rank_col, ascending=True).copy()

    if len(sub) == 0:
        return pd.DataFrame(columns=[
            "method", "rank", "overall_match", "success",
            "cumulative_success_count", "cumulative_success_rate"
        ])

    sub["overall_match"] = pd.to_numeric(sub["overall_match"], errors="coerce")
    sub["success"] = (sub["overall_match"] >= success_threshold).astype(int)

    # 确保 rank 连续使用真实排名
    sub = sub[[rank_col, "overall_match", "success"]].copy()
    sub = sub.rename(columns={rank_col: "rank"})
    sub["rank"] = sub["rank"].astype(int)

    # 如果某些 rank 缺失，补成完整 1..top_k，success 记 0
    full = pd.DataFrame({"rank": np.arange(1, top_k + 1)})
    sub = full.merge(sub, on="rank", how="left")

    sub["overall_match"] = sub["overall_match"].fillna(np.nan)
    sub["success"] = sub["success"].fillna(0).astype(int)

    sub["cumulative_success_count"] = sub["success"].cumsum()
    sub["cumulative_success_rate"] = sub["cumulative_success_count"] / sub["rank"]
    sub["method"] = method

    return sub[[
        "method", "rank", "overall_match", "success",
        "cumulative_success_count", "cumulative_success_rate"
    ]]


def plot_curve(df_long, y_col, ylabel, title, out_path, legend_position="bottom"):
    plt.figure(figsize=(8, 5.5))

    for method in METHODS:
        sub = df_long[df_long["method"] == method].sort_values("rank")
        if len(sub) == 0:
            continue
        plt.plot(
            sub["rank"],
            sub[y_col],
            marker="o",
            linewidth=2,
            label=method
        )

    plt.xlabel("Rank")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(sorted(df_long["rank"].dropna().unique()))
    plt.grid(True, alpha=0.25)

    if legend_position.lower() == "right":
        plt.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            borderaxespad=0.0
        )
        plt.tight_layout(rect=[0, 0, 0.82, 1])
    else:
        # 默认 bottom
        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=min(len(METHODS), 5),
            frameon=False,
            borderaxespad=0.0
        )
        plt.tight_layout(rect=[0, 0.08, 1, 1])

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses_csv", required=True, help="Pooled annotation CSV")
    parser.add_argument("--m1_csv", required=True, help="Top20 CSV for M1")
    parser.add_argument("--m2_csv", required=True, help="Top20 CSV for M2")
    parser.add_argument("--m3_csv", required=True, help="Top20 CSV for M3")
    parser.add_argument("--m4_csv", required=True, help="Top20 CSV for M4")
    parser.add_argument("--m5_csv", required=True, help="Top20 CSV for M5")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--top_k", type=int, default=20, help="Maximum rank to plot")
    parser.add_argument("--success_threshold", type=int, default=3,
                        help="overall_match >= threshold counts as success")
    parser.add_argument("--legend_position", type=str, default="bottom",
                        choices=["bottom", "right"],
                        help="Where to place legend outside the plot")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.responses_csv).copy()

    required_resp_cols = [
        "pano_id", "overall_match",
        "top_20_M1", "top_20_M2", "top_20_M3", "top_20_M4", "top_20_M5"
    ]
    missing = [c for c in required_resp_cols if c not in df.columns]
    if missing:
        raise ValueError(f"responses_csv missing columns: {missing}")

    df["overall_match"] = pd.to_numeric(df["overall_match"], errors="coerce")
    if "best_yaw" in df.columns:
        df["best_yaw"] = pd.to_numeric(df["best_yaw"], errors="coerce")

    for method in METHODS:
        flag_col = f"top_20_{method}"
        df[flag_col] = pd.to_numeric(df[flag_col], errors="coerce").fillna(0).astype(int)

    # 只保留有人工 overall_match 的记录
    df = df.dropna(subset=["overall_match"]).copy()

    method_to_csv = {
        "M1": args.m1_csv,
        "M2": args.m2_csv,
        "M3": args.m3_csv,
        "M4": args.m4_csv,
        "M5": args.m5_csv,
    }

    df = merge_ranks(df, method_to_csv)

    # 输出合并后表，便于检查
    merged_out = out_dir / "responses_with_ranks_for_cumulative.csv"
    df.to_csv(merged_out, index=False, encoding="utf-8-sig")

    # 构造 long table
    all_curves = []
    for method in METHODS:
        curve_df = build_cumulative_table(
            df,
            method=method,
            top_k=args.top_k,
            success_threshold=args.success_threshold
        )
        all_curves.append(curve_df)

    long_df = pd.concat(all_curves, ignore_index=True)
    long_csv = out_dir / "true_cumulative_success_long.csv"
    long_df.to_csv(long_csv, index=False, encoding="utf-8-sig")

    # 画累计成功率曲线
    plot_curve(
        df_long=long_df,
        y_col="cumulative_success_rate",
        ylabel="Cumulative Success Rate",
        title=f"True Cumulative Success Rate (overall_match >= {args.success_threshold})",
        out_path=out_dir / "true_cumulative_success_rate.png",
        legend_position=args.legend_position
    )

    # 画累计成功数量曲线
    plot_curve(
        df_long=long_df,
        y_col="cumulative_success_count",
        ylabel="Cumulative Success Count",
        title=f"True Cumulative Success Count (overall_match >= {args.success_threshold})",
        out_path=out_dir / "true_cumulative_success_count.png",
        legend_position=args.legend_position
    )

    print(f"[OK] saved merged CSV: {merged_out}")
    print(f"[OK] saved long CSV:   {long_csv}")
    print(f"[OK] saved plots to:   {out_dir}")


if __name__ == "__main__":
    main()