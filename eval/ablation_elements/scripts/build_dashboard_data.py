"""
Build analysis tables for the Semantic Grounded Module ablation dashboard.

Inputs:
  8_Ablation_SemanticGrounded/annotations/*_annotation_sheet.xlsx

Outputs:
  8_Ablation_SemanticGrounded/metrics/semantic_ablation_dashboard_data.json
  8_Ablation_SemanticGrounded/metrics/semantic_ablation_precision_summary.xlsx

The script assumes `human_label` is binary by default:
  0 = target absent
  1 = target present
"""

# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
ABLATION_ROOT = SCRIPT_PATH.parents[1]
DEFAULT_ANNOTATION_ROOT = ABLATION_ROOT / "annotations"
DEFAULT_METRICS_ROOT = ABLATION_ROOT / "metrics"
DEFAULT_JSON = DEFAULT_METRICS_ROOT / "semantic_ablation_dashboard_data.json"
DEFAULT_XLSX = DEFAULT_METRICS_ROOT / "semantic_ablation_precision_summary.xlsx"

METHOD_ORDER = ["clip_only", "clip_dino", "clip_dino_qwen"]
METHOD_LABELS = {
    "clip_only": "CLIP only",
    "clip_dino": "CLIP + DINO",
    "clip_dino_qwen": "CLIP + DINO + Qwen",
}
K_VALUES = [5, 10, 20]


def pretty_element(element: str) -> str:
    return element.replace("_", " ")


def read_annotation_files(annotation_root: Path) -> pd.DataFrame:
    files = sorted(annotation_root.glob("*_annotation_sheet.xlsx"))
    if not files:
        raise FileNotFoundError(f"No *_annotation_sheet.xlsx files found in {annotation_root}")

    frames = []
    for path in files:
        df = pd.read_excel(path, engine="openpyxl")
        df["annotation_file"] = path.name
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    required = {"element", "method", "rank", "human_label"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Annotation data missing required columns: {sorted(missing)}")
    return out


def dcg(relevances: list[float]) -> float:
    return float(sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevances)))


def ndcg_at_k(labels: list[float], k: int) -> float:
    observed = labels[:k]
    ideal = sorted(labels, reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return dcg(observed) / ideal_dcg


def average_precision_at_k(labels: list[int], k: int) -> float:
    labels = labels[:k]
    positives = 0
    precisions = []
    for idx, label in enumerate(labels, start=1):
        if label:
            positives += 1
            precisions.append(positives / idx)
    if not precisions:
        return 0.0
    return float(sum(precisions) / len(precisions))


def compute_metrics(df: pd.DataFrame, positive_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["rank"] = pd.to_numeric(work["rank"], errors="coerce")
    work["human_label"] = pd.to_numeric(work["human_label"], errors="coerce")
    work = work.dropna(subset=["rank", "human_label"])
    work["is_match"] = work["human_label"] >= positive_threshold

    rows = []
    diagnostics = []

    for (element, method), group in work.groupby(["element", "method"], sort=True):
        group = group.sort_values("rank", ascending=True, kind="mergesort")
        labels = group["is_match"].astype(int).tolist()

        row = {
            "element": element,
            "element_label": pretty_element(element),
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "annotated_count": int(len(group)),
            "positive_count_top20": int(sum(labels[:20])),
            "ndcg_at_20": round(ndcg_at_k(labels, 20), 4),
            "ap_at_20": round(average_precision_at_k(labels, 20), 4),
        }

        for k in K_VALUES:
            top = group[group["rank"] <= k]
            matched = int(top["is_match"].sum())
            row[f"matched_at_{k}"] = matched
            row[f"precision_at_{k}"] = round(matched / max(1, len(top)), 4)

        rows.append(row)

        diagnostics.append(
            {
                "element": element,
                "method": method,
                "annotated_count": int(len(group)),
                "label_1_count": int((group["human_label"] == 1).sum()),
                "label_0_count": int((group["human_label"] == 0).sum()),
                "rank_min": float(group["rank"].min()),
                "rank_max": float(group["rank"].max()),
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def build_dashboard_payload(metrics: pd.DataFrame, diagnostics: pd.DataFrame) -> dict:
    method_summary = []
    for method in METHOD_ORDER:
        sub = metrics[metrics["method"] == method]
        if sub.empty:
            continue
        method_summary.append(
            {
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "mean_p5": round(float(sub["precision_at_5"].mean()), 4),
                "mean_p10": round(float(sub["precision_at_10"].mean()), 4),
                "mean_p20": round(float(sub["precision_at_20"].mean()), 4),
                "mean_ndcg20": round(float(sub["ndcg_at_20"].mean()), 4),
                "mean_ap20": round(float(sub["ap_at_20"].mean()), 4),
            }
        )

    element_summary = []
    for element, group in metrics.groupby("element", sort=True):
        methods = {row["method"]: row for _, row in group.iterrows()}
        clip = methods.get("clip_only")
        qwen = methods.get("clip_dino_qwen")
        dino = methods.get("clip_dino")
        element_summary.append(
            {
                "element": element,
                "element_label": pretty_element(element),
                "clip_p20": float(clip["precision_at_20"]) if clip is not None else None,
                "dino_p20": float(dino["precision_at_20"]) if dino is not None else None,
                "qwen_p20": float(qwen["precision_at_20"]) if qwen is not None else None,
                "qwen_gain_vs_clip_p20": round(float(qwen["precision_at_20"] - clip["precision_at_20"]), 4)
                if clip is not None and qwen is not None
                else None,
                "qwen_gain_vs_dino_p20": round(float(qwen["precision_at_20"] - dino["precision_at_20"]), 4)
                if dino is not None and qwen is not None
                else None,
            }
        )

    best_method_by_element = []
    for element, group in metrics.groupby("element", sort=True):
        best = group.sort_values(["precision_at_20", "ndcg_at_20"], ascending=[False, False]).iloc[0]
        best_method_by_element.append(
            {
                "element": element,
                "element_label": pretty_element(element),
                "best_method": best["method"],
                "best_method_label": best["method_label"],
                "best_p20": float(best["precision_at_20"]),
                "best_ndcg20": float(best["ndcg_at_20"]),
            }
        )

    return {
        "metadata": {
            "source": "8_Ablation_SemanticGrounded/annotations/*_annotation_sheet.xlsx",
            "positive_definition": "human_label >= 1",
            "k_values": K_VALUES,
            "num_elements": int(metrics["element"].nunique()),
            "num_rows": int(diagnostics["annotated_count"].sum()),
        },
        "method_order": METHOD_ORDER,
        "method_labels": METHOD_LABELS,
        "metrics": metrics.to_dict(orient="records"),
        "method_summary": method_summary,
        "element_summary": element_summary,
        "best_method_by_element": best_method_by_element,
        "diagnostics": diagnostics.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dashboard data for Semantic Grounded ablation.")
    parser.add_argument("--annotation_root", default=str(DEFAULT_ANNOTATION_ROOT))
    parser.add_argument("--output_json", default=str(DEFAULT_JSON))
    parser.add_argument("--output_xlsx", default=str(DEFAULT_XLSX))
    parser.add_argument("--positive_threshold", type=float, default=1.0)
    args = parser.parse_args()

    annotations = read_annotation_files(Path(args.annotation_root))
    metrics, diagnostics = compute_metrics(annotations, args.positive_threshold)
    payload = build_dashboard_payload(metrics, diagnostics)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    output_xlsx = Path(args.output_xlsx)
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        metrics.to_excel(writer, sheet_name="metrics", index=False)
        pd.DataFrame(payload["method_summary"]).to_excel(writer, sheet_name="method_summary", index=False)
        pd.DataFrame(payload["element_summary"]).to_excel(writer, sheet_name="element_summary", index=False)
        pd.DataFrame(payload["best_method_by_element"]).to_excel(writer, sheet_name="best_by_element", index=False)
        diagnostics.to_excel(writer, sheet_name="diagnostics", index=False)

    print(f"[OK] Wrote JSON: {output_json}")
    print(f"[OK] Wrote Excel: {output_xlsx}")
    print(f"[OK] Elements: {payload['metadata']['num_elements']}; annotation rows: {payload['metadata']['num_rows']}")


if __name__ == "__main__":
    main()
