# python 3_Rerank/Rerank_Semantic/rerank_physical_rules.py --query_id M4 --mode m5

"""
Rule-aware physical-element reranker for PlaceSeek semantic results.

This script merges per-physical-term Qwen verification CSVs for a query and
reranks street-view images according to the query's physical rules.

Supported rule types in rules.txt:
  term: Must have
  term: The more the better
  term: The less the better
  term: Not exist

Examples:
  python 3_Rerank/Rerank_Semantic/rerank_physical_rules.py --query_id A1 --mode m5
  python 3_Rerank/Rerank_Semantic/rerank_physical_rules.py --all_queries --mode m5
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARSED_ROOT = REPO_ROOT / "7_QueryTasks" / "llm_parsed"
DEFAULT_QWEN_ROOT = REPO_ROOT / "1.3_Qwen3" / "Qwen_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "3_Rerank" / "Rerank_Semantic"

IMAGE_COL_CANDIDATES = ["best_view_path", "img_path", "view_path", "image_path", "path", "filepath", "file_path"]
YAW_COL_CANDIDATES = ["best_yaw", "yaw", "heading", "angle"]
CLIP_SCORE_CANDIDATES = ["clip_score_bank_top2mean", "score_bank_top2mean", "clip_best_view_score", "best_view_score", "score"]
QWEN_LABEL_CANDIDATES = ["qwen_is_target", "qwen_is_bench", "qwen_match_label", "match_label"]
QWEN_CONFIDENCE_CANDIDATES = ["qwen_confidence", "qwen_certainty_score", "certainty_score"]
DINO_SCORE_CANDIDATES = ["dino_max_score", "qwen_main_bbox_score"]
DINO_COUNT_CANDIDATES = ["dino_count_at_box_threshold", "dino_num_boxes"]
DINO_AREA_CANDIDATES = ["dino_max_area_ratio", "qwen_main_bbox_area_ratio"]

BASE_METADATA_COLUMNS = [
    "pano_id",
    "best_yaw",
    "yaw",
    "lng",
    "lat",
    "best_view_path",
    "img_path",
    "view_path",
    "image_path",
    "img_w",
    "img_h",
]


def safe_name(value: str, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned or "term")[:max_len]


def detect_col(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    available = set(columns)
    for col in candidates:
        if col in available:
            return col
    return None


def to_float(value, default: float = 0.0) -> float:
    if value is None or pd.isna(value):
        return default
    try:
        number = float(str(value).strip())
    except Exception:
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def normalize_qwen_label(value) -> str:
    if value is None or pd.isna(value):
        return "missing"
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1", "1.0", "target", "match", "matched"}:
        return "yes"
    if text in {"uncertain", "maybe", "unknown", "ambiguous"}:
        return "uncertain"
    if text in {"no", "n", "false", "0", "0.0", "not_target", "not target", "not_match", "not match"}:
        return "no"
    score = to_float(value, default=-1.0)
    if score >= 0.5:
        return "yes"
    if 0.0 <= score < 0.5:
        return "no"
    return "missing"


def qwen_label_score(label: str) -> float:
    return {"yes": 1.0, "uncertain": 0.5, "no": 0.0, "missing": 0.0}.get(label, 0.0)


def image_key(row: pd.Series, image_col: str | None, yaw_col: str | None) -> str:
    pano_id = str(row.get("pano_id", "")).strip()
    yaw = str(row.get(yaw_col or "", "")).strip()
    if pano_id:
        return f"{pano_id}::{yaw}".lower()

    image_path = str(row.get(image_col or "", "")).strip()
    if image_path:
        return Path(image_path).name.lower()
    return ""


def parse_rule_type(rule_text: str) -> str:
    text = rule_text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    if ("must" in text and "have" in text) or any(token in text for token in ["必须", "需要", "要有"]):
        return "must_have"
    if ("more" in text and "better" in text) or "越多越好" in text:
        return "more_better"
    if ("less" in text and "better" in text) or "越少越好" in text:
        return "less_better"
    if (
        "not exist" in text
        or "should not exist" in text
        or "must not exist" in text
        or any(token in text for token in ["不应该存在", "不能存在", "不要有", "没有"])
    ):
        return "not_exist"
    if text in {"avoid", "avoidance", "negative"} or text.startswith("avoid "):
        return "less_better"
    raise ValueError(f"Unsupported physical rule: {rule_text}")


def read_rules(path: Path) -> list[dict[str, str]]:
    rules = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Invalid rule line in {path}: {line}")
        term, rule_text = line.split(":", 1)
        term = term.strip()
        rule_text = rule_text.strip()
        if not term or not rule_text:
            raise ValueError(f"Invalid rule line in {path}: {line}")
        rules.append({"term": term, "rule_text": rule_text, "rule_type": parse_rule_type(rule_text)})
    if not rules:
        raise ValueError(f"No physical rules found in: {path}")
    return rules


def discover_rules(parsed_root: Path, query_id: str | None, all_queries: bool) -> list[Path]:
    if query_id:
        return [parsed_root / query_id / "prompt_banks" / "physical" / "rules.txt"]
    if all_queries:
        return sorted(parsed_root.glob("*/prompt_banks/physical/rules.txt"))
    raise ValueError("Pass --query_id QUERY_ID or --all_queries.")


def available_modes(qwen_root: Path, query_id: str, requested_mode: str | None, all_modes: bool) -> list[str]:
    if requested_mode:
        return [requested_mode]
    if all_modes:
        query_root = qwen_root / query_id
        modes = sorted(path.name for path in query_root.iterdir() if path.is_dir()) if query_root.exists() else []
        if modes:
            return modes
    return ["m5"]


def find_term_csv(qwen_root: Path, query_id: str, mode: str, term: str) -> Path | None:
    query_lower = query_id.lower()
    term_safe = safe_name(term)
    direct = qwen_root / query_id / mode / term_safe / f"{query_lower}_{mode}_{term_safe}_qwen_verified.csv"
    if direct.exists():
        return direct

    mode_root = qwen_root / query_id / mode
    if not mode_root.exists():
        return None

    target_norm = safe_name(term).replace("_", "")
    for candidate in sorted(mode_root.glob("*/*_qwen_verified.csv")):
        parent_norm = safe_name(candidate.parent.name).replace("_", "")
        if parent_norm == target_norm:
            return candidate
    return None


def dino_presence_score(dino_score: float, dino_count: float, dino_area: float) -> float:
    score_part = clip01(dino_score)
    count_part = clip01(math.log1p(max(0.0, dino_count)) / math.log1p(5.0))
    area_part = clip01(max(0.0, dino_area) / 0.25)
    return 0.45 * score_part + 0.25 * count_part + 0.30 * area_part


def term_presence_score(label: str, qwen_confidence: float, dino_score: float, dino_count: float, dino_area: float) -> float:
    qwen_part = qwen_label_score(label) * clip01(qwen_confidence)
    dino_part = dino_presence_score(dino_score, dino_count, dino_area)
    return clip01(0.65 * qwen_part + 0.35 * dino_part)


def term_passes(rule_type: str, label: str, presence: float) -> bool:
    if rule_type == "must_have":
        return label == "yes"
    if rule_type == "not_exist":
        return not (label == "yes" or presence >= 0.45)
    return True


def assign_rank(df: pd.DataFrame, sort_cols: list[str], ascending: list[bool]) -> pd.Series:
    sorted_idx = df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index
    return pd.Series(range(1, len(sorted_idx) + 1), index=sorted_idx).reindex(df.index).astype(int)


def minmax(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    min_value = float(values.min())
    max_value = float(values.max())
    if math.isclose(min_value, max_value):
        return pd.Series(0.5, index=series.index, dtype="float64")
    return (values - min_value) / (max_value - min_value)


def merge_term_csvs(rules: list[dict[str, str]], qwen_root: Path, query_id: str, mode: str, allow_missing: bool) -> pd.DataFrame:
    items: dict[str, dict[str, object]] = {}
    query_lower = query_id.lower()

    for rule in rules:
        term = rule["term"]
        term_key = safe_name(term)
        csv_path = find_term_csv(qwen_root, query_id, mode, term)
        if csv_path is None:
            if allow_missing:
                print(f"[WARN] Missing term CSV: {query_id}/{mode}/{term}")
                continue
            expected = qwen_root / query_id / mode / term_key / f"{query_lower}_{mode}_{term_key}_qwen_verified.csv"
            raise FileNotFoundError(f"Missing Qwen CSV for {query_id}/{mode}/{term}: {expected}")

        df = pd.read_csv(csv_path)
        image_col = detect_col(df.columns, IMAGE_COL_CANDIDATES)
        yaw_col = detect_col(df.columns, YAW_COL_CANDIDATES)
        clip_col = detect_col(df.columns, CLIP_SCORE_CANDIDATES)
        qwen_label_col = detect_col(df.columns, QWEN_LABEL_CANDIDATES)
        qwen_conf_col = detect_col(df.columns, QWEN_CONFIDENCE_CANDIDATES)
        dino_score_col = detect_col(df.columns, DINO_SCORE_CANDIDATES)
        dino_count_col = detect_col(df.columns, DINO_COUNT_CANDIDATES)
        dino_area_col = detect_col(df.columns, DINO_AREA_CANDIDATES)

        for source_idx, row in df.iterrows():
            key = image_key(row, image_col, yaw_col)
            if not key:
                continue

            item = items.setdefault(
                key,
                {
                    "query_id": query_id,
                    "mode": mode,
                    "dedupe_key": key,
                },
            )
            for col in BASE_METADATA_COLUMNS:
                if col in df.columns and not item.get(col):
                    item[col] = row.get(col, "")

            if not item.get("clip_score_raw"):
                item["clip_score_raw"] = to_float(row.get(clip_col), default=0.0) if clip_col else 0.0

            label = normalize_qwen_label(row.get(qwen_label_col)) if qwen_label_col else "missing"
            qwen_conf = clip01(to_float(row.get(qwen_conf_col), default=0.0)) if qwen_conf_col else qwen_label_score(label)
            dino_score = to_float(row.get(dino_score_col), default=0.0) if dino_score_col else 0.0
            dino_count = to_float(row.get(dino_count_col), default=0.0) if dino_count_col else 0.0
            dino_area = to_float(row.get(dino_area_col), default=0.0) if dino_area_col else 0.0
            presence = term_presence_score(label, qwen_conf, dino_score, dino_count, dino_area)
            clean = 1.0 - presence

            prefix = f"term_{term_key}"
            item[f"{prefix}_rule"] = rule["rule_text"]
            item[f"{prefix}_rule_type"] = rule["rule_type"]
            item[f"{prefix}_source_csv"] = str(csv_path)
            item[f"{prefix}_source_row_index"] = int(source_idx)
            item[f"{prefix}_rank"] = row.get("rank", "")
            item[f"{prefix}_qwen_label"] = label
            item[f"{prefix}_qwen_confidence"] = qwen_conf
            item[f"{prefix}_dino_prompt_best"] = row.get("dino_prompt_best", "")
            item[f"{prefix}_dino_max_score"] = dino_score
            item[f"{prefix}_dino_count"] = dino_count
            item[f"{prefix}_dino_area_ratio"] = dino_area
            item[f"{prefix}_presence_score"] = presence
            item[f"{prefix}_clean_score"] = clean
            item[f"{prefix}_pass"] = int(term_passes(rule["rule_type"], label, presence))

    out = pd.DataFrame(items.values())
    if out.empty:
        raise RuntimeError(f"No rows collected for {query_id}/{mode}.")
    return out


def add_rule_aware_ranks(df: pd.DataFrame, rules: list[dict[str, str]], keep_rule_failures: bool = False) -> pd.DataFrame:
    out = df.copy()
    term_keys = [(rule, safe_name(rule["term"])) for rule in rules]

    for rule, term_key in term_keys:
        prefix = f"term_{term_key}"
        for col, default in [
            (f"{prefix}_presence_score", 0.0),
            (f"{prefix}_clean_score", 1.0),
            (f"{prefix}_pass", 0),
            (f"{prefix}_qwen_label", "missing"),
        ]:
            if col not in out.columns:
                out[col] = default

    must_cols = [f"term_{key}_presence_score" for rule, key in term_keys if rule["rule_type"] == "must_have"]
    must_pass_cols = [f"term_{key}_pass" for rule, key in term_keys if rule["rule_type"] == "must_have"]
    more_cols = [f"term_{key}_presence_score" for rule, key in term_keys if rule["rule_type"] == "more_better"]
    less_cols = [f"term_{key}_presence_score" for rule, key in term_keys if rule["rule_type"] == "less_better"]
    not_exist_cols = [f"term_{key}_presence_score" for rule, key in term_keys if rule["rule_type"] == "not_exist"]
    not_exist_pass_cols = [f"term_{key}_pass" for rule, key in term_keys if rule["rule_type"] == "not_exist"]

    out["must_have_total"] = len(must_cols)
    out["must_have_pass_count"] = out[must_pass_cols].sum(axis=1) if must_pass_cols else len(must_cols)
    out["must_have_score"] = out[must_cols].min(axis=1) if must_cols else 1.0

    out["more_better_score"] = out[more_cols].mean(axis=1) if more_cols else 0.0
    out["less_better_penalty"] = out[less_cols].mean(axis=1) if less_cols else 0.0
    out["less_better_clean_score"] = 1.0 - out["less_better_penalty"]

    out["not_exist_total"] = len(not_exist_cols)
    out["not_exist_pass_count"] = out[not_exist_pass_cols].sum(axis=1) if not_exist_pass_cols else len(not_exist_cols)
    out["not_exist_violation_count"] = out["not_exist_total"] - out["not_exist_pass_count"]
    out["not_exist_penalty"] = out[not_exist_cols].max(axis=1) if not_exist_cols else 0.0
    out["not_exist_clean_score"] = 1.0 - out["not_exist_penalty"]

    out["hard_rule_pass"] = (
        (out["must_have_pass_count"] == out["must_have_total"])
        & (out["not_exist_violation_count"] == 0)
    ).astype(int)
    if not keep_rule_failures:
        before_count = len(out)
        out = out.loc[out["hard_rule_pass"] == 1].copy()
        if out.empty:
            raise RuntimeError(
                "All rows were filtered by hard physical rules. "
                "Check must-have Qwen labels or rerun with --keep_rule_failures for debugging."
            )
        print(f"[INFO] Hard physical rule filter kept {len(out)}/{before_count} rows")

    out["clip_score_norm"] = minmax(out["clip_score_raw"]) if "clip_score_raw" in out.columns else 0.5

    components: list[tuple[str, float]] = []
    if must_cols:
        components.append(("must_have_score", 0.45))
    if more_cols:
        components.append(("more_better_score", 0.20))
    if less_cols:
        components.append(("less_better_clean_score", 0.20))
    if not_exist_cols:
        components.append(("not_exist_clean_score", 0.20))
    components.append(("clip_score_norm", 0.10))

    total_weight = sum(weight for _, weight in components)
    out["physical_rule_score"] = sum(out[col] * (weight / total_weight) for col, weight in components)

    out["physical_gate_rank"] = assign_rank(
        out,
        ["must_have_pass_count", "not_exist_violation_count", "must_have_score", "not_exist_clean_score", "clip_score_norm"],
        [False, True, False, False, False],
    )
    out["positive_evidence_rank"] = assign_rank(
        out,
        ["must_have_score", "more_better_score", "clip_score_norm"],
        [False, False, False],
    )
    out["negative_penalty_rank"] = assign_rank(
        out,
        ["not_exist_violation_count", "less_better_penalty", "not_exist_penalty", "clip_score_norm"],
        [True, True, True, False],
    )
    out["clip_rank"] = assign_rank(out, ["clip_score_norm"], [False])
    out["final_rank"] = assign_rank(
        out,
        ["must_have_pass_count", "not_exist_violation_count", "physical_rule_score", "clip_score_norm"],
        [False, True, False, False],
    )
    out["semantic_rerank_mode"] = "physical_rules"

    leading_cols = [
        "final_rank",
        "physical_gate_rank",
        "positive_evidence_rank",
        "negative_penalty_rank",
        "clip_rank",
        "semantic_rerank_mode",
        "physical_rule_score",
        "must_have_total",
        "must_have_pass_count",
        "must_have_score",
        "more_better_score",
        "less_better_penalty",
        "less_better_clean_score",
        "not_exist_total",
        "not_exist_pass_count",
        "not_exist_violation_count",
        "not_exist_penalty",
        "not_exist_clean_score",
        "hard_rule_pass",
        "clip_score_raw",
        "clip_score_norm",
    ]
    leading_cols = [col for col in leading_cols if col in out.columns]
    remaining_cols = [col for col in out.columns if col not in leading_cols]
    out = out[leading_cols + remaining_cols]
    return out.sort_values("final_rank", ascending=True, kind="mergesort").reset_index(drop=True)


def process_query_mode(
    rules_path: Path,
    qwen_root: Path,
    output_root: Path,
    mode: str,
    allow_missing: bool,
    keep_rule_failures: bool,
) -> Path:
    query_id = rules_path.parents[2].name
    rules = read_rules(rules_path)
    merged = merge_term_csvs(rules, qwen_root, query_id, mode, allow_missing=allow_missing)
    ranked = add_rule_aware_ranks(merged, rules, keep_rule_failures=keep_rule_failures)

    out_dir = output_root / f"{query_id}_{mode}_physical"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{query_id.lower()}_{mode}_physical_semantic_reranked.csv"
    ranked.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summary_csv = out_dir / f"{query_id.lower()}_{mode}_physical_rules_summary.csv"
    pd.DataFrame(rules).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] {query_id}/{mode}: {out_csv} ({len(ranked)} rows)")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge and rerank physical-element Qwen CSVs using query rules.")
    parser.add_argument("--query_id", help="Process one query, e.g. A1.")
    parser.add_argument("--all_queries", action="store_true", help="Process every query with a physical rules.txt.")
    parser.add_argument("--mode", choices=["m4", "m5"], help="Process one mode. Defaults to m5 unless --all_modes is used.")
    parser.add_argument("--all_modes", action="store_true", help="Process every mode folder available for each query.")
    parser.add_argument("--parsed_root", default=str(DEFAULT_PARSED_ROOT))
    parser.add_argument("--qwen_root", default=str(DEFAULT_QWEN_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--allow_missing", action="store_true", help="Skip rules whose term CSV is missing.")
    parser.add_argument(
        "--keep_rule_failures",
        action="store_true",
        help="Keep rows that fail hard physical rules for debugging. Default filters them out.",
    )
    args = parser.parse_args()

    parsed_root = Path(args.parsed_root)
    qwen_root = Path(args.qwen_root)
    output_root = Path(args.output_root)

    rules_files = discover_rules(parsed_root, args.query_id, args.all_queries)
    missing_rules = [path for path in rules_files if not path.exists()]
    if missing_rules:
        raise FileNotFoundError(f"Missing rules.txt: {missing_rules[0]}")

    for rules_path in rules_files:
        query_id = rules_path.parents[2].name
        for mode in available_modes(qwen_root, query_id, args.mode, args.all_modes):
            process_query_mode(
                rules_path,
                qwen_root,
                output_root,
                mode,
                allow_missing=args.allow_missing,
                keep_rule_failures=args.keep_rule_failures,
            )


if __name__ == "__main__":
    main()
