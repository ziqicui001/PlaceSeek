# python 3_Rerank/Rerank_Affective/rerank_physical_affective.py --query_id M4 --mode m5

"""
Physical-aware affective reranker for PlaceSeek.

This script is intended for the multi-physical-element pipeline:
  1) 3_Rerank/Rerank_Semantic/rerank_physical_rules.py
  2) 2.1_PP2CLIP/affective_query.py
  3) this script

It merges the physical-rules semantic result with PP2CLIP affective scores on
the same street-view image and ranks with physical constraints first, affective
alignment second.

Examples:
  python 3_Rerank/Rerank_Affective/rerank_physical_affective.py --query_id A1 --mode m5

  python 3_Rerank/Rerank_Affective/rerank_physical_affective.py ^
    --semantic_csv 3_Rerank/Rerank_Semantic/A1_m5_physical/a1_m5_physical_semantic_reranked.csv ^
    --affective_csv 2.1_PP2CLIP/PP2CLIP_Results/A1/m5/sidewalk/a1_m5_sidewalk_pp2clip_affective_scores.csv ^
    --output_csv 3_Rerank/Rerank_Affective/A1_m5_physical_affective/a1_m5_physical_affective_reranked.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEMANTIC_ROOT = REPO_ROOT / "3_Rerank" / "Rerank_Semantic"
DEFAULT_AFFECTIVE_ROOT = REPO_ROOT / "2.1_PP2CLIP" / "PP2CLIP_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "3_Rerank" / "Rerank_Affective"

IMAGE_COL_CANDIDATES = ["best_view_path", "img_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]


def detect_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def image_key(row: pd.Series, image_col: str | None, yaw_col: str | None) -> str:
    pano_id = str(row.get("pano_id", "")).strip()
    yaw = str(row.get(yaw_col or "", "")).strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = str(row.get(image_col or "", "")).strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def minmax(series: pd.Series, default: float = 0.0) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(default)
    min_value = float(values.min())
    max_value = float(values.max())
    if min_value == max_value:
        return pd.Series(0.5, index=series.index, dtype="float64")
    return (values - min_value) / (max_value - min_value)


def assign_rank(df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> pd.Series:
    sorted_idx = df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index
    return pd.Series(range(1, len(sorted_idx) + 1), index=sorted_idx).reindex(df.index).astype(int)


def infer_semantic_csv(query_id: str, mode: str, semantic_root: Path) -> Path:
    return semantic_root / f"{query_id}_{mode}_physical" / f"{query_id.lower()}_{mode}_physical_semantic_reranked.csv"


def infer_output_csv(query_id: str, mode: str, output_root: Path) -> Path:
    return output_root / f"{query_id}_{mode}_physical_affective" / f"{query_id.lower()}_{mode}_physical_affective_reranked.csv"


def discover_affective_csvs(query_id: str, mode: str, affective_root: Path) -> list[Path]:
    search_root = affective_root / query_id / mode
    if not search_root.exists():
        return []
    return sorted(search_root.glob("*/*_pp2clip_affective_scores.csv"))


def read_affective_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    image_col = detect_col(df, IMAGE_COL_CANDIDATES)
    yaw_col = detect_col(df, YAW_COL_CANDIDATES)
    source_term = str(df["physical_term"].iloc[0]).strip() if "physical_term" in df.columns and len(df) else path.parent.name

    out = pd.DataFrame()
    out["dedupe_key"] = [image_key(row, image_col, yaw_col) for _, row in df.iterrows()]
    out = out[out["dedupe_key"] != ""].copy()

    score_cols = [col for col in df.columns if col.startswith("s_affective_")]
    meta_cols = [col for col in ["affective_terms_used", "pp2_axes_used"] if col in df.columns]
    for col in score_cols + meta_cols:
        out[col] = df.loc[out.index, col].to_numpy()

    out[f"affective_source_{source_term}_score"] = pd.to_numeric(df.loc[out.index, "s_affective_final"], errors="coerce") if "s_affective_final" in df.columns else 0.0
    out["affective_source_physical_term"] = source_term
    out["affective_source_csv"] = str(path)
    return out


def join_unique(values: pd.Series) -> str:
    unique = []
    for value in values.dropna():
        text = str(value).strip()
        if text and text not in unique:
            unique.append(text)
    return " | ".join(unique)


def load_affective_scores(paths: list[Path]) -> pd.DataFrame:
    frames = [read_affective_csv(path) for path in paths]
    if not frames:
        raise FileNotFoundError("No affective CSVs were provided or discovered.")

    all_rows = pd.concat(frames, ignore_index=True)
    score_cols = [col for col in all_rows.columns if col.startswith("s_affective_") or (col.startswith("affective_source_") and col.endswith("_score"))]
    meta_cols = [col for col in ["affective_terms_used", "pp2_axes_used", "affective_source_physical_term", "affective_source_csv"] if col in all_rows.columns]

    agg = {col: "mean" for col in score_cols}
    agg.update({col: join_unique for col in meta_cols})
    out = all_rows.groupby("dedupe_key", as_index=False).agg(agg)

    source_score_cols = [col for col in out.columns if col.startswith("affective_source_") and col.endswith("_score")]
    if "s_affective_final" not in out.columns and source_score_cols:
        out["s_affective_final"] = out[source_score_cols].mean(axis=1)
    out["affective_source_count"] = all_rows.groupby("dedupe_key").size().reindex(out["dedupe_key"]).to_numpy()
    return out


def add_physical_affective_ranks(
    physical_df: pd.DataFrame,
    affective_df: pd.DataFrame,
    physical_weight: float,
    affective_weight: float,
    clip_weight: float,
    missing_affective_value: float,
) -> pd.DataFrame:
    if "dedupe_key" not in physical_df.columns:
        image_col = detect_col(physical_df, IMAGE_COL_CANDIDATES)
        yaw_col = detect_col(physical_df, YAW_COL_CANDIDATES)
        physical_df = physical_df.copy()
        physical_df["dedupe_key"] = [image_key(row, image_col, yaw_col) for _, row in physical_df.iterrows()]

    out = physical_df.merge(affective_df, on="dedupe_key", how="left", suffixes=("", "_affective"))

    if "final_rank" in out.columns:
        out["semantic_final_rank"] = out["final_rank"]
    if "semantic_rerank_mode" in out.columns:
        out["previous_rerank_mode"] = out["semantic_rerank_mode"]

    if "physical_rule_score" not in out.columns:
        raise ValueError("Input semantic CSV must contain physical_rule_score from rerank_physical_rules.py.")
    if "s_affective_final" not in out.columns:
        raise ValueError("Affective CSV must contain s_affective_final.")

    out["s_affective_final"] = pd.to_numeric(out["s_affective_final"], errors="coerce").fillna(missing_affective_value)
    out["affective_missing"] = out["affective_terms_used"].isna().astype(int) if "affective_terms_used" in out.columns else 0
    out["affective_score_norm"] = minmax(out["s_affective_final"], default=missing_affective_value)

    if "clip_score_norm" not in out.columns:
        out["clip_score_norm"] = 0.5

    total_weight = physical_weight + affective_weight + clip_weight
    if total_weight <= 0:
        raise ValueError("At least one final-score weight must be positive.")

    out["physical_affective_score"] = (
        out["physical_rule_score"] * (physical_weight / total_weight)
        + out["affective_score_norm"] * (affective_weight / total_weight)
        + out["clip_score_norm"] * (clip_weight / total_weight)
    )

    gate_cols = []
    gate_ascending = []
    if "must_have_pass_count" in out.columns:
        gate_cols.append("must_have_pass_count")
        gate_ascending.append(False)
    if "not_exist_violation_count" in out.columns:
        gate_cols.append("not_exist_violation_count")
        gate_ascending.append(True)

    out["physical_rank"] = out["semantic_final_rank"] if "semantic_final_rank" in out.columns else assign_rank(out, ["physical_rule_score"], [False])
    out["affective_only_rank"] = assign_rank(out, ["affective_missing", "s_affective_final", "physical_rule_score"], [True, False, False])
    out["physical_affective_rank"] = assign_rank(out, gate_cols + ["physical_affective_score", "s_affective_final", "clip_score_norm"], gate_ascending + [False, False, False])
    out["final_rank"] = out["physical_affective_rank"]
    out["affective_rerank_mode"] = "physical_aware_affective"
    out["affective_score_col_used"] = "s_affective_final"
    out["semantic_rerank_mode"] = out.get("semantic_rerank_mode", "physical_aware_affective")

    leading_cols = [
        "final_rank",
        "physical_affective_rank",
        "physical_rank",
        "affective_only_rank",
        "semantic_final_rank",
        "physical_gate_rank",
        "positive_evidence_rank",
        "negative_penalty_rank",
        "clip_rank",
        "affective_rerank_mode",
        "previous_rerank_mode",
        "affective_score_col_used",
        "physical_affective_score",
        "physical_rule_score",
        "s_affective_final",
        "affective_score_norm",
        "affective_missing",
        "must_have_total",
        "must_have_pass_count",
        "not_exist_total",
        "not_exist_violation_count",
        "less_better_penalty",
        "less_better_clean_score",
        "clip_score_norm",
        "clip_score_raw",
    ]
    leading_cols = [col for col in leading_cols if col in out.columns]
    remaining_cols = [col for col in out.columns if col not in leading_cols]
    out = out[leading_cols + remaining_cols]
    return out.sort_values("final_rank", ascending=True, kind="mergesort").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge physical-rules semantic output with PP2CLIP affective scores and rerank.")
    parser.add_argument("--query_id", help="Query ID, e.g. A1. Used to infer default paths.")
    parser.add_argument("--mode", default="m5", choices=["m4", "m5"])
    parser.add_argument("--semantic_csv", help="Physical-rules semantic CSV. Defaults from query_id/mode.")
    parser.add_argument("--affective_csv", action="append", help="Affective CSV to merge. Can be passed multiple times.")
    parser.add_argument("--output_csv", help="Output CSV. Defaults from query_id/mode.")
    parser.add_argument("--semantic_root", default=str(DEFAULT_SEMANTIC_ROOT))
    parser.add_argument("--affective_root", default=str(DEFAULT_AFFECTIVE_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--physical_weight", type=float, default=0.65)
    parser.add_argument("--affective_weight", type=float, default=0.25)
    parser.add_argument("--clip_weight", type=float, default=0.10)
    parser.add_argument("--missing_affective_value", type=float, default=0.0)
    args = parser.parse_args()

    if not args.semantic_csv and not args.query_id:
        raise ValueError("Pass --semantic_csv or --query_id.")

    query_id = args.query_id
    semantic_csv = Path(args.semantic_csv) if args.semantic_csv else infer_semantic_csv(query_id, args.mode, Path(args.semantic_root))
    if not semantic_csv.exists():
        raise FileNotFoundError(f"Semantic CSV not found: {semantic_csv}")

    if query_id is None:
        stem_parts = semantic_csv.stem.split("_")
        query_id = stem_parts[0].upper()

    affective_paths = [Path(path) for path in args.affective_csv] if args.affective_csv else discover_affective_csvs(query_id, args.mode, Path(args.affective_root))
    missing_affective = [path for path in affective_paths if not path.exists()]
    if missing_affective:
        raise FileNotFoundError(f"Affective CSV not found: {missing_affective[0]}")

    output_csv = Path(args.output_csv) if args.output_csv else infer_output_csv(query_id, args.mode, Path(args.output_root))

    physical_df = pd.read_csv(semantic_csv)
    affective_df = load_affective_scores(affective_paths)
    out = add_physical_affective_ranks(
        physical_df=physical_df,
        affective_df=affective_df,
        physical_weight=args.physical_weight,
        affective_weight=args.affective_weight,
        clip_weight=args.clip_weight,
        missing_affective_value=args.missing_affective_value,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Semantic CSV: {semantic_csv}")
    print(f"[OK] Affective CSVs: {len(affective_paths)}")
    print(f"[OK] Output CSV: {output_csv} ({len(out)} rows)")


if __name__ == "__main__":
    main()
