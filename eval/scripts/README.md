# 5_Evaluation_Annotated

基于人工标注 pooled CSV（如 `Results/M2_responses_CZQ.csv`）的检索评估与可视化。  
自动识别所有 `*_rank` 列作为方法，无需再 merge 各方法的 top-k 文件。

## 安装

```powershell
pip install -r 5_Evaluation_Annotated/requirements.txt
```

## 单条 query

```powershell
python 5_Evaluation_Annotated/run_evaluation.py `
  --responses_csv "Results/M2_responses_CZQ.csv" `
  --out_dir "5_Evaluation_Annotated/outputs/M2"
```

## 批量（后续多条 query）

把标注结果放到 `Results/`，文件名建议 `{query_id}_responses_{annotator}.csv`：

```powershell
python 5_Evaluation_Annotated/run_evaluation.py `
  --responses_glob "Results/*_responses_*.csv" `
  --out_root "5_Evaluation_Annotated/outputs"
```

## ZQ 人工标注主表与 Dashboard

```powershell
python 5_Evaluation_Annotated/run_evaluation.py `
  --responses_glob "Results/ZQ/responses_ZQ_*.csv" `
  --out_root "5_Evaluation_Annotated/outputs/ZQ" `
  --cutoffs 5,10,20 `
  --cumulative_top_k 20

python 5_Evaluation_Annotated/build_dashboard.py `
  --out_root "5_Evaluation_Annotated/outputs/ZQ" `
  --dashboard_dir "5_Evaluation_Annotated/outputs/ZQ_dashboard"
```

主要输出：

- `outputs/ZQ/all_queries_cutoff_long.csv`：所有任务、方法、cutoff 的长表。
- `outputs/ZQ_dashboard/tables/main_metrics_top5.csv`：主表 Top-5。
- `outputs/ZQ_dashboard/tables/main_metrics_top10.csv`：主表 Top-10。
- `outputs/ZQ_dashboard/tables/main_metrics_top20.csv`：主表 Top-20。
- `outputs/ZQ_dashboard/plots/`：top-k 曲线、heatmap、radar 图。
- `outputs/ZQ_dashboard/index.html`：静态 dashboard。

## Final Ranking Tables + Ablation Dashboard

最终主实验和消融实验应以 `3_Rerank/Rerank_final/Final_Ranking_Tables`
作为排名源，并用 `Results/ZQ` 中的主标注和 supplement 标注作为人工分数池：

```powershell
python 5_Evaluation_Annotated/build_final_dashboard.py `
  --final_root "3_Rerank/Rerank_final/Final_Ranking_Tables" `
  --labels_glob "Results/ZQ/responses_ZQ_*.csv" `
  --name_file "Results/name.txt" `
  --dashboard_dir "5_Evaluation_Annotated/outputs/ZQ_final_dashboard"
```

主要输出：

- `outputs/ZQ_final_dashboard/tables/main_table_top5_top10_top20.csv`：主表。
- `outputs/ZQ_final_dashboard/tables/ablation_table_top5_top10_top20.csv`：消融表。
- `outputs/ZQ_final_dashboard/tables/task_method_metrics_all_cutoffs.csv`：任务级长表。
- `outputs/ZQ_final_dashboard/plots/main_cumulative_precision.png`：主方法 cumulative Precision@k。
- `outputs/ZQ_final_dashboard/plots/heatmap_*.png`：方法 × 任务热图。
- `outputs/ZQ_final_dashboard/plots/radar_*.png`：Task profile 雷达图。
- `outputs/ZQ_final_dashboard/index.html`：最终静态 dashboard。

## 输出结构（每个 query 一个子目录）

```
outputs/M2/
  single_query_eval_top5.csv
  single_query_eval_top10.csv
  single_query_eval_top20.csv
  cutoff_metrics_long.csv      # 所有 k 合并，便于画图/汇总
  cumulative_success_long.csv  # 按 rank 的累计成功率
  run_metadata.csv
  plots/
    curve_mean_overall.png
    curve_success_rate.png
    curve_ndcg_overall.png
    bar_mean_overall_top5.png
    heatmap_top20.png
    cumulative_success_rate.png
    ...
```

批量时额外生成：`outputs/all_queries_cutoff_long.csv`

## 指标说明

| 指标 | 含义 |
|------|------|
| `mean_overall` | 该方法 top-k 内 `overall_match` 均值 |
| `success_rate` | `overall_match >= 3` 的比例 |
| `strong_success_rate` | `overall_match == 4` 的比例 |
| `ndcg_overall` | 用 `overall_match` 作相关性等级的 nDCG@k |
| `mean_physical` / `mean_affective` | 物理/情感维度均值 |
| `*_ci_low/high` | bootstrap 95% 置信区间（除 nDCG 外） |

逻辑与 `4_Analysis/Analysis_top10.py`、`curve_top_single.py`、`curve_true_single.py` 一致，但输入改为新版问卷宽表。

## 可选参数

- `--cutoffs 5,10,20`：评估深度
- `--success_threshold 3`：成功阈值
- `--no_plots`：只出 CSV
- `--n_boot 5000`：bootstrap 次数

## 导出 PDF

**方式 1（推荐，可复现）**：用评估输出拼 PDF（表格 + `plots/` 下图表）

```powershell
# 若还没有 plots，先跑评估
python 5_Evaluation_Annotated/run_evaluation.py `
  --responses_csv "Results/M2_responses_CZQ.csv" `
  --out_dir "5_Evaluation_Annotated/outputs/M2"

python 5_Evaluation_Annotated/export_report_pdf.py `
  --query_dir "5_Evaluation_Annotated/outputs/M2" `
  --output_pdf "5_Evaluation_Annotated/outputs/M2/M2_evaluation_summary.pdf"
```

**方式 2（Canvas 面板）**：在 Cursor 中打开 `canvases/m2-evaluation-summary.canvas.tsx`，在 Canvas 预览区域使用 **Print / 打印**（`Ctrl+P`）→ 目标打印机选 **Microsoft Print to PDF** 或 **另存为 PDF**。不同版本 Cursor 菜单可能略有差异；若面板无打印项，用方式 1 更稳。
