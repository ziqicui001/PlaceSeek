# plot_cutoff_curves.py
#
# 功能：
# 读取 top5 / top10 / top20 的方法评估结果，
# 绘制 cutoff-performance curves:
#   - mean_overall vs k
#   - success_rate vs k
#   - ndcg vs k
# 以及一个方法×指标的热力图（可选）
#
# python D:\AAG\Milano_SVI\lang2img\4_Analysis\curve_top_single.py `
#   --top5_csv  "D:\AAG\Milano_SVI\lang2img\4_Analysis\Top5\single_query_eval_top5.csv" `
#   --top10_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\Top10\single_query_eval_top10.csv" `
#   --top20_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\single_query_eval_top20.csv" `
#   --out_dir   "D:\AAG\Milano_SVI\lang2img\4_Analysis\plots"

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


METHOD_ORDER = ["M1", "M2", "M3", "M4", "M5"]


def load_eval_csv(path, fallback_k=None):
    df = pd.read_csv(path).copy()

    # 兼容你之前 top20 文件里可能没有 eval_at_k 的情况
    if "eval_at_k" not in df.columns:
        if fallback_k is None:
            raise ValueError(f"{path} missing 'eval_at_k', and no fallback_k provided.")
        df["eval_at_k"] = fallback_k

    # 统一列类型
    df["eval_at_k"] = pd.to_numeric(df["eval_at_k"], errors="coerce")
    for c in ["mean_overall", "success_rate", "ndcg"]:
        if c not in df.columns:
            raise ValueError(f"{path} missing required column: {c}")
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if "method" not in df.columns:
        raise ValueError(f"{path} missing required column: method")

    return df


def prepare_long_df(df5, df10, df20):
    df = pd.concat([df5, df10, df20], ignore_index=True)
    df = df[["method", "eval_at_k", "mean_overall", "success_rate", "ndcg"]].copy()
    df = df.dropna(subset=["method", "eval_at_k"])
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    df = df.sort_values(["method", "eval_at_k"]).reset_index(drop=True)
    return df


def plot_metric_curve(df_long, metric, ylabel, out_path):
    plt.figure(figsize=(7, 5))

    for method in METHOD_ORDER:
        sub = df_long[df_long["method"] == method].sort_values("eval_at_k")
        if len(sub) == 0:
            continue
        plt.plot(
            sub["eval_at_k"],
            sub[metric],
            marker="o",
            linewidth=2,
            label=method
        )

    plt.xlabel("Top-k")
    plt.ylabel(ylabel)
    plt.xticks([5, 10, 20])
    plt.title(f"{ylabel} across different k")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_metric_bar(df_long, metric, ylabel, out_path):
    """
    可选：画 grouped bar chart
    横轴是方法，3 组 bar 分别表示 @5 / @10 / @20
    """
    ks = [5, 10, 20]
    methods = METHOD_ORDER

    data = []
    for k in ks:
        sub = (
            df_long[df_long["eval_at_k"] == k]
            .set_index("method")[metric]
            .reindex(methods)
        )
        data.append(sub)

    plot_df = pd.DataFrame(data, index=[f"@{k}" for k in ks]).T

    ax = plot_df.plot(kind="bar", figsize=(8, 5), width=0.8)
    ax.set_xlabel("Method")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} at different cutoffs")
    ax.legend(title="Cutoff", frameon=False)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_heatmap_top20(df_long, out_path):
    """
    用 top20 的三项主指标做一个简洁热力图
    这里只用 @20，是因为它最完整
    """
    df20 = df_long[df_long["eval_at_k"] == 20].copy()
    mat = (
        df20.set_index("method")[["mean_overall", "success_rate", "ndcg"]]
        .reindex(METHOD_ORDER)
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(mat.values, aspect="auto")

    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_title("Top-20 summary heatmap")

    # 数值标注
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top5_csv", required=True, help="single_query_eval_top5.csv")
    parser.add_argument("--top10_csv", required=True, help="single_query_eval_top10.csv")
    parser.add_argument("--top20_csv", required=True, help="single_query_eval_top20.csv or single_query_eval.csv")
    parser.add_argument("--out_dir", required=True, help="output plot directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df5 = load_eval_csv(args.top5_csv, fallback_k=5)
    df10 = load_eval_csv(args.top10_csv, fallback_k=10)
    df20 = load_eval_csv(args.top20_csv, fallback_k=20)

    df_long = prepare_long_df(df5, df10, df20)

    # 保存汇总 long table
    long_csv = out_dir / "cutoff_metrics_long.csv"
    df_long.to_csv(long_csv, index=False, encoding="utf-8-sig")

    # 三张主折线图
    plot_metric_curve(
        df_long,
        metric="mean_overall",
        ylabel="Mean Overall Match",
        out_path=out_dir / "curve_mean_overall.png"
    )

    plot_metric_curve(
        df_long,
        metric="success_rate",
        ylabel="Success Rate",
        out_path=out_dir / "curve_success_rate.png"
    )

    plot_metric_curve(
        df_long,
        metric="ndcg",
        ylabel="nDCG",
        out_path=out_dir / "curve_ndcg.png"
    )

    # 三张 grouped bar，可选但通常也很好看
    plot_metric_bar(
        df_long,
        metric="mean_overall",
        ylabel="Mean Overall Match",
        out_path=out_dir / "bar_mean_overall.png"
    )

    plot_metric_bar(
        df_long,
        metric="success_rate",
        ylabel="Success Rate",
        out_path=out_dir / "bar_success_rate.png"
    )

    plot_metric_bar(
        df_long,
        metric="ndcg",
        ylabel="nDCG",
        out_path=out_dir / "bar_ndcg.png"
    )

    # 热力图
    plot_heatmap_top20(
        df_long,
        out_path=out_dir / "heatmap_top20.png"
    )

    print(f"[OK] Plots saved to: {out_dir}")
    print(f"[OK] Long-format CSV saved to: {long_csv}")


if __name__ == "__main__":
    main()