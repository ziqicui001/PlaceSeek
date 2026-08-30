# evaluate_single_query_with_ndcg.py
#
# 功能：
# 1. 读取 pooled 人工标注结果 responses_ziqi.csv
# 2. 读取 5 个方法各自的 top20 csv（带 Rank_Mx）
# 3. 将 Rank_Mx merge 回人工标注表
# 4. 计算每个方法：
#    - mean_overall
#    - success_rate (overall_match >= 3)
#    - strong_success_rate (overall_match == 4)
#    - nDCG@k
#    - mean_greenery
#    - mean_quiet
#    - mean_safe
# 5. 输出 method-level 结果 csv
# 6. 同时输出带 rank 的 merged csv，方便你检查
#
# 运行示例（PowerShell）：
# python D:\AAG\Milano_SVI\lang2img\4_Analysis\Analysis01.py `
#   --responses_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\responses_ziqi.csv" `
#   --m1_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M1.csv" `
#   --m2_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M2.csv" `
#   --m3_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M3.csv" `
#   --m4_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M4.csv" `
#   --m5_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\top_20_M5.csv" `
#   --output_eval_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\single_query_eval.csv" `
#   --output_merged_csv "D:\AAG\Milano_SVI\lang2img\4_Analysis\responses_with_ranks.csv"

import argparse
import numpy as np
import pandas as pd


METHODS = ["M1", "M2", "M3", "M4", "M5"]


def dcg_at_k(relevances):
    """
    relevances: 按方法真实排序后的相关性分数数组，例如 [4, 3, 4, 2, ...]
    """
    rel = np.asarray(relevances, dtype=float)
    if len(rel) == 0:
        return np.nan
    discounts = np.log2(np.arange(2, len(rel) + 2))
    gains = (2 ** rel - 1)
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevances):
    """
    nDCG = DCG / IDCG
    IDCG 是当前这组结果按最优顺序排列后的 DCG
    """
    rel = np.asarray(relevances, dtype=float)
    if len(rel) == 0:
        return np.nan

    dcg = dcg_at_k(rel)
    ideal_rel = np.sort(rel)[::-1]
    idcg = dcg_at_k(ideal_rel)

    if idcg == 0:
        return np.nan
    return float(dcg / idcg)


def bootstrap_ci(values, metric_func, n_boot=5000, alpha=0.05, random_state=42):
    """
    给单个方法的 top-k 结果做 bootstrap CI。
    对 nDCG，这里重采样的是整条 ranked list 的位置样本，适合单-query exploratory report。
    """
    arr = np.asarray(values)
    if len(arr) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(random_state)
    stats = []
    n = len(arr)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = arr[idx]
        stats.append(metric_func(sample))

    lower = np.percentile(stats, 100 * (alpha / 2))
    upper = np.percentile(stats, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def metric_mean(x):
    return float(np.mean(x))


def metric_success(x, threshold=3):
    x = np.asarray(x)
    return float(np.mean(x >= threshold))


def choose_merge_keys(df_resp, df_top):
    """
    优先用 [pano_id, best_yaw] merge
    如果 top csv 没有 best_yaw，则退化为 [pano_id]
    """
    if "pano_id" not in df_resp.columns or "pano_id" not in df_top.columns:
        raise ValueError("Both responses CSV and top-k CSV must contain 'pano_id'.")

    if "best_yaw" in df_resp.columns and "best_yaw" in df_top.columns:
        return ["pano_id", "best_yaw"]
    return ["pano_id"]


def prepare_top_df(top_csv_path, method):
    """
    只保留 merge 所需键 + Rank_Mx
    """
    rank_col = f"Rank_{method}"
    df = pd.read_csv(top_csv_path)

    if rank_col not in df.columns:
        raise ValueError(f"{top_csv_path} missing required rank column: {rank_col}")

    keep_cols = ["pano_id", rank_col]
    if "best_yaw" in df.columns:
        keep_cols.insert(1, "best_yaw")

    df = df[keep_cols].copy()

    # 清理类型
    if "best_yaw" in df.columns:
        df["best_yaw"] = pd.to_numeric(df["best_yaw"], errors="coerce")
    df[rank_col] = pd.to_numeric(df[rank_col], errors="coerce")

    # 防止重复键
    dedup_keys = ["pano_id"] + (["best_yaw"] if "best_yaw" in df.columns else [])
    df = df.drop_duplicates(subset=dedup_keys, keep="first").copy()

    return df


def evaluate_method(sub_df, method, success_threshold=3):
    rank_col = f"Rank_{method}"

    sub_df = sub_df.copy()
    sub_df = sub_df.sort_values(rank_col, ascending=True)

    overall = sub_df["overall_match"].astype(float).to_numpy()
    greenery = sub_df["greenery_level"].astype(float).to_numpy()
    quiet = sub_df["quiet_reading"].astype(float).to_numpy()
    safe = sub_df["safe_comfortable"].astype(float).to_numpy()

    result = {
        "method": method,
        "k": int(len(sub_df)),

        "mean_overall": float(np.mean(overall)),
        "success_count": int(np.sum(overall >= success_threshold)),
        "success_rate": float(np.mean(overall >= success_threshold)),
        "strong_success_count": int(np.sum(overall == 4)),
        "strong_success_rate": float(np.mean(overall == 4)),

        "ndcg": float(ndcg_at_k(overall)),

        "mean_greenery": float(np.mean(greenery)),
        "mean_quiet": float(np.mean(quiet)),
        "mean_safe": float(np.mean(safe)),
    }

    lo, hi = bootstrap_ci(overall, metric_mean)
    result["mean_overall_ci_low"] = lo
    result["mean_overall_ci_high"] = hi

    lo, hi = bootstrap_ci(overall, lambda x: metric_success(x, threshold=success_threshold))
    result["success_rate_ci_low"] = lo
    result["success_rate_ci_high"] = hi

    lo, hi = bootstrap_ci(overall, lambda x: metric_success(x, threshold=4))
    result["strong_success_rate_ci_low"] = lo
    result["strong_success_rate_ci_high"] = hi

    lo, hi = bootstrap_ci(overall, ndcg_at_k)
    result["ndcg_ci_low"] = lo
    result["ndcg_ci_high"] = hi

    lo, hi = bootstrap_ci(greenery, metric_mean)
    result["mean_greenery_ci_low"] = lo
    result["mean_greenery_ci_high"] = hi

    lo, hi = bootstrap_ci(quiet, metric_mean)
    result["mean_quiet_ci_low"] = lo
    result["mean_quiet_ci_high"] = hi

    lo, hi = bootstrap_ci(safe, metric_mean)
    result["mean_safe_ci_low"] = lo
    result["mean_safe_ci_high"] = hi

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses_csv", required=True, help="Pooled annotation CSV")
    parser.add_argument("--m1_csv", required=True, help="Top20 CSV for M1")
    parser.add_argument("--m2_csv", required=True, help="Top20 CSV for M2")
    parser.add_argument("--m3_csv", required=True, help="Top20 CSV for M3")
    parser.add_argument("--m4_csv", required=True, help="Top20 CSV for M4")
    parser.add_argument("--m5_csv", required=True, help="Top20 CSV for M5")
    parser.add_argument("--output_eval_csv", required=True, help="Output evaluation CSV")
    parser.add_argument("--output_merged_csv", required=True, help="Output merged responses CSV")
    parser.add_argument("--success_threshold", type=int, default=3, help="overall_match >= threshold counts as success")
    args = parser.parse_args()

    # 1. 读人工标注结果
    df = pd.read_csv(args.responses_csv)

    required_resp_cols = [
        "overall_match", "greenery_level", "quiet_reading", "safe_comfortable",
        "top_20_M1", "top_20_M2", "top_20_M3", "top_20_M4", "top_20_M5",
        "pano_id"
    ]
    missing = [c for c in required_resp_cols if c not in df.columns]
    if missing:
        raise ValueError(f"responses_csv missing columns: {missing}")

    # 数值列转 numeric
    score_cols = ["overall_match", "greenery_level", "quiet_reading", "safe_comfortable"]
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    top_flag_cols = [f"top_20_{m}" for m in METHODS]
    for c in top_flag_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    if "best_yaw" in df.columns:
        df["best_yaw"] = pd.to_numeric(df["best_yaw"], errors="coerce")

    # 去掉没有人工评分的行
    df = df.dropna(subset=score_cols).copy()

    # 2. merge 各方法 rank
    method_to_csv = {
        "M1": args.m1_csv,
        "M2": args.m2_csv,
        "M3": args.m3_csv,
        "M4": args.m4_csv,
        "M5": args.m5_csv,
    }

    for method, csv_path in method_to_csv.items():
        df_top = prepare_top_df(csv_path, method)
        merge_keys = choose_merge_keys(df, df_top)
        rank_col = f"Rank_{method}"

        before_n = len(df)
        df = df.merge(df_top, on=merge_keys, how="left")
        after_n = len(df)

        if before_n != after_n:
            raise RuntimeError(f"Row count changed after merging {method}. Check duplicate keys in {csv_path}.")

    # 3. 一致性检查：top_20_Mx == 1 的行最好应有 Rank_Mx
    for method in METHODS:
        flag_col = f"top_20_{method}"
        rank_col = f"Rank_{method}"

        bad = df[(df[flag_col] == 1) & (df[rank_col].isna())]
        if len(bad) > 0:
            print(f"[WARN] {method}: {len(bad)} rows have {flag_col}=1 but missing {rank_col}.")
            print("       These rows will be excluded from that method's evaluation.")

    # 4. 保存 merge 后总表，便于检查
    df.to_csv(args.output_merged_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] saved merged CSV: {args.output_merged_csv}")

    # 5. 逐方法评估
    results = []
    query_id = df["query_id"].iloc[0] if "query_id" in df.columns and len(df) > 0 else None

    for method in METHODS:
        flag_col = f"top_20_{method}"
        rank_col = f"Rank_{method}"

        sub = df[(df[flag_col] == 1) & (df[rank_col].notna())].copy()

        if len(sub) == 0:
            print(f"[WARN] {method}: no valid rows for evaluation.")
            continue

        metrics = evaluate_method(sub, method, success_threshold=args.success_threshold)
        metrics["query_id"] = query_id
        results.append(metrics)

    out_df = pd.DataFrame(results)

    preferred_order = [
        "query_id", "method", "k",
        "mean_overall", "mean_overall_ci_low", "mean_overall_ci_high",
        "success_count", "success_rate", "success_rate_ci_low", "success_rate_ci_high",
        "strong_success_count", "strong_success_rate", "strong_success_rate_ci_low", "strong_success_rate_ci_high",
        "ndcg", "ndcg_ci_low", "ndcg_ci_high",
        "mean_greenery", "mean_greenery_ci_low", "mean_greenery_ci_high",
        "mean_quiet", "mean_quiet_ci_low", "mean_quiet_ci_high",
        "mean_safe", "mean_safe_ci_low", "mean_safe_ci_high",
    ]
    out_df = out_df[[c for c in preferred_order if c in out_df.columns]]

    out_df.to_csv(args.output_eval_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] saved eval CSV: {args.output_eval_csv}")
    print()
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()