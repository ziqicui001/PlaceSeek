# python 2.2_Ablation_Affective/rerank_m1_affective_only.py --query_id M4
# python 2.2_Ablation_Affective/rerank_m1_affective_only.py --all
"""
Affective-only ablation for PlaceSeek.

This script starts from the original M1 CLIP candidate ranking, then reranks
those candidates with the fine-tuned CLIP model using the query's affective
prompt banks. It intentionally skips DINO grounding and Qwen physical
verification, so it can be used as the "w/o physical alignment" ablation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "7_QueryTasks" / "metadata" / "tasks_manifest.csv"
DEFAULT_PARSED_ROOT = REPO_ROOT / "7_QueryTasks" / "llm_parsed"
DEFAULT_M1_ROOT = REPO_ROOT / "0_M1_CLIP" / "M1_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "2.2_Ablation_Affective" / "Affective_Only_Results"

DEFAULT_EMB_DIR = REPO_ROOT / "0_M2_fineturned_Clip" / "emb_out"
DEFAULT_EMB_MMAP = DEFAULT_EMB_DIR / "embeddings.f16.mmap"
DEFAULT_SHAPE_JSON = DEFAULT_EMB_DIR / "embeddings.shape.json"
DEFAULT_META_CSV = DEFAULT_EMB_DIR / "emb_meta.csv"
DEFAULT_CKPT = REPO_ROOT / "0_M2_fineturned_Clip" / "epoch04_merged_full.pt"

AFFECTIVE_QUERY_SCRIPT = REPO_ROOT / "2.1_PP2CLIP" / "affective_query.py"


def import_affective_helpers():
    spec = importlib.util.spec_from_file_location("placeseek_affective_query", AFFECTIVE_QUERY_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load helper script: {AFFECTIVE_QUERY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_tasks(manifest: Path, query_id: str | None, run_all: bool) -> list[dict[str, str]]:
    rows = [row for row in load_manifest(manifest) if str(row.get("enabled", "1")).strip() != "0"]
    if run_all:
        return rows
    if not query_id:
        raise ValueError("Pass --query_id A1 or --all.")

    wanted = {item.strip().lower() for item in query_id.split(",") if item.strip()}
    selected = [
        row
        for row in rows
        if row.get("task_id", "").lower() in wanted or row.get("query_id", "").lower() in wanted
    ]
    if not selected:
        raise ValueError(f"No enabled query matched --query_id {query_id!r}.")
    return selected


def infer_m1_csv(m1_root: Path, query_id: str) -> Path:
    return m1_root / query_id / f"{query_id.lower()}_candidates_baseline_q99_top2mean.csv"


def minmax(series, pd):
    values = pd.to_numeric(series, errors="coerce")
    min_value = float(values.min())
    max_value = float(values.max())
    if min_value == max_value:
        return pd.Series(0.5, index=series.index, dtype="float64")
    return (values - min_value) / (max_value - min_value)


def assign_rank(df, sort_cols: list[str], ascending: list[bool], pd):
    sorted_idx = df.sort_values(sort_cols, ascending=ascending, kind="mergesort").index
    return pd.Series(range(1, len(sorted_idx) + 1), index=sorted_idx).reindex(df.index).astype(int)


def score_candidates(cand_df, prompt_banks: dict[str, list[str]], args: argparse.Namespace, helpers):
    np, _open_clip, pd, torch = helpers.import_runtime_deps()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    print("[INFO] Loading fine-tuned CLIP model and embeddings...")
    model, tokenizer = helpers.load_model(
        args.model_name,
        args.pretrained,
        resolve_project_path(args.ckpt) if args.ckpt else None,
        args.device,
    )
    np_dtype = np.float16 if args.emb_dtype == "float16" else np.float32
    emb_all = helpers.load_memmap_embeddings(
        resolve_project_path(args.emb_mmap),
        resolve_project_path(args.shape_json),
        dtype=np_dtype,
    )
    meta_df = pd.read_csv(resolve_project_path(args.meta_csv))

    cand_df = cand_df.copy()
    cand_df.insert(0, "source_row_index", np.arange(len(cand_df)))
    cand_df = helpers.attach_embedding_rowids(cand_df, meta_df)

    matched_mask = cand_df["__emb_rowid__"] >= 0
    print(f"[INFO] Matched {int(matched_mask.sum())}/{len(cand_df)} M1 candidates")
    if not matched_mask.any():
        raise RuntimeError("No M1 candidates matched fine-tuned embedding rows.")
    if args.drop_unmatched:
        cand_df = cand_df.loc[matched_mask].copy().reset_index(drop=True)

    rowids = cand_df["__emb_rowid__"].to_numpy()
    valid_mask = rowids >= 0
    emb_sel = emb_all[rowids[valid_mask]]
    img_embs = torch.from_numpy(np.asarray(emb_sel, dtype=np.float32)).to(args.device)
    img_embs = helpers.l2_normalize(img_embs, dim=1)

    print("[INFO] Encoding PP2 axes...")
    axis_embs = helpers.encode_texts(model, tokenizer, helpers.DEFAULT_PP2_AXES, args.device)

    term_scores = []
    idx_valid = np.where(valid_mask)[0]
    for affective_term, prompts in prompt_banks.items():
        print(f"[INFO] Scoring affective term: {affective_term}")
        prompt_embs = helpers.encode_texts(model, tokenizer, prompts, args.device)
        v_query = helpers.l2_normalize(prompt_embs.mean(dim=0, keepdim=True), dim=1).squeeze(0)
        coeffs, v_proxy, alpha = helpers.project_query_to_pp2_subspace(v_query, axis_embs)

        s_proxy = helpers.cosine_scores(img_embs, v_proxy)
        prompt_component_scores = [helpers.cosine_scores(img_embs, prompt_embs[i]) for i in range(prompt_embs.shape[0])]
        s_prompt = torch.stack(prompt_component_scores, dim=0).mean(dim=0)
        s_term = args.proxy_weight * s_proxy + args.prompt_weight * s_prompt

        name = helpers.safe_name(affective_term, 40)
        cand_df.loc[idx_valid, f"s_affective_{name}_proxy"] = s_proxy.detach().cpu().numpy()
        cand_df.loc[idx_valid, f"s_affective_{name}_prompt"] = s_prompt.detach().cpu().numpy()
        cand_df.loc[idx_valid, f"s_affective_{name}"] = s_term.detach().cpu().numpy()
        cand_df[f"affective_{name}_alpha"] = float(alpha)
        cand_df[f"affective_{name}_prompts_used"] = " | ".join(prompts)
        for axis_prompt, coeff in zip(helpers.DEFAULT_PP2_AXES, coeffs):
            cand_df[f"affective_{name}_coeff_{helpers.safe_name(axis_prompt, 30)}"] = float(
                coeff.detach().cpu().item()
            )

        term_scores.append(s_term)

    s_final = torch.stack(term_scores, dim=0).mean(dim=0)
    cand_df.loc[idx_valid, "s_affective_final"] = s_final.detach().cpu().numpy()
    cand_df["affective_terms_used"] = " | ".join(prompt_banks.keys())
    cand_df["pp2_axes_used"] = " | ".join(helpers.DEFAULT_PP2_AXES)

    if "score_bank_top2mean" in cand_df.columns:
        cand_df["m1_clip_score_norm"] = minmax(cand_df["score_bank_top2mean"], pd)
    else:
        cand_df["m1_clip_score_norm"] = 0.5
    cand_df["affective_score_norm"] = minmax(cand_df["s_affective_final"], pd)

    total_weight = args.affective_weight + args.m1_clip_weight
    if total_weight <= 0:
        raise ValueError("At least one final-score weight must be positive.")
    cand_df["affective_only_score"] = (
        cand_df["affective_score_norm"] * (args.affective_weight / total_weight)
        + cand_df["m1_clip_score_norm"] * (args.m1_clip_weight / total_weight)
    )
    cand_df["affective_only_rank"] = assign_rank(
        cand_df,
        ["affective_only_score", "s_affective_final", "score_bank_top2mean"],
        [False, False, False],
        pd,
    )
    cand_df["final_rank"] = cand_df["affective_only_rank"]
    cand_df["ablation_mode"] = "m1_clip_candidates_affective_only"
    return cand_df.sort_values("final_rank", ascending=True, kind="mergesort").reset_index(drop=True)


def compact_output(df):
    leading_cols = [
        "final_rank",
        "affective_only_rank",
        "ablation_mode",
        "affective_only_score",
        "s_affective_final",
        "affective_score_norm",
        "m1_clip_score_norm",
        "rank",
        "score_bank_top2mean",
        "affective_terms_used",
        "pp2_axes_used",
        "query_id",
        "source_row_index",
        "pano_id",
        "best_yaw",
        "yaw",
        "lng",
        "lat",
        "best_view_path",
        "img_path",
        "view_path",
        "image_path",
    ]
    leading_cols = [col for col in leading_cols if col in df.columns]
    remaining_cols = [
        col
        for col in df.columns
        if col not in leading_cols and not col.startswith("__")
    ]
    return df[leading_cols + remaining_cols].copy()


def run_one(task: dict[str, str], args: argparse.Namespace, helpers) -> None:
    query_id = task.get("task_id") or task.get("query_id")
    if not query_id:
        raise ValueError(f"Task row has no task_id/query_id: {task}")

    selected_terms = [term.strip() for term in args.affective_terms.split(",") if term.strip()] if args.affective_terms else None
    try:
        prompt_banks = helpers.load_affective_prompt_banks(query_id, resolve_project_path(args.parsed_root), selected_terms)
    except FileNotFoundError:
        if args.skip_missing_affective:
            print(f"[SKIP] No affective prompt banks for {query_id}")
            return
        raise
    if not prompt_banks:
        if args.skip_missing_affective:
            print(f"[SKIP] No affective prompt banks for {query_id}")
            return
        raise ValueError(f"No affective prompt banks found for query {query_id}.")

    candidate_csv = resolve_project_path(args.candidate_csv) if args.candidate_csv else infer_m1_csv(resolve_project_path(args.m1_root), query_id)
    if not candidate_csv.exists():
        raise FileNotFoundError(f"M1 candidate CSV not found: {candidate_csv}")

    _, _open_clip, pd, _torch = helpers.import_runtime_deps()
    cand_df = pd.read_csv(candidate_csv)
    cand_df.insert(0, "query_id", query_id)

    print(f"\n=== Affective-only ablation: {query_id} ===")
    print(f"M1 candidates: {candidate_csv}")
    print(f"Affective terms: {', '.join(prompt_banks)}")

    out_df = score_candidates(cand_df, prompt_banks, args, helpers)
    out_dir = resolve_project_path(args.output_root) / query_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{query_id.lower()}_m1_affective_only_reranked.csv"
    compact_output(out_df).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved: {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank M1 CLIP candidates with affective prompts for physical-module ablation.")
    parser.add_argument("--query_id", help="Comma-separated query IDs, e.g. A1,A3,A4,A5,M2,M3,P2,P4.")
    parser.add_argument("--all", action="store_true", help="Run all enabled tasks from the manifest.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--parsed_root", default=str(DEFAULT_PARSED_ROOT))
    parser.add_argument("--m1_root", default=str(DEFAULT_M1_ROOT))
    parser.add_argument("--candidate_csv", help="Optional single-query M1 candidate CSV override.")
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--affective_terms", help="Comma-separated affective terms. Default: all affective prompt banks.")
    parser.add_argument("--skip_missing_affective", action="store_true", help="Skip tasks without affective prompt banks.")
    parser.add_argument("--emb_mmap", default=str(DEFAULT_EMB_MMAP))
    parser.add_argument("--shape_json", default=str(DEFAULT_SHAPE_JSON))
    parser.add_argument("--meta_csv", default=str(DEFAULT_META_CSV))
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    parser.add_argument("--model_name", default="ViT-L-14")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--emb_dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--proxy_weight", type=float, default=0.5, help="Weight for PP2-axis proxy score.")
    parser.add_argument("--prompt_weight", type=float, default=0.5, help="Weight for direct prompt-bank score.")
    parser.add_argument("--affective_weight", type=float, default=1.0, help="Weight for affective score in final ranking.")
    parser.add_argument("--m1_clip_weight", type=float, default=0.0, help="Optional tie-breaking/score weight for original M1 CLIP score.")
    parser.add_argument("--drop_unmatched", action="store_true", help="Drop candidates that cannot be matched to embedding rows.")
    args = parser.parse_args()

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    helpers = import_affective_helpers()
    helpers.import_runtime_deps()

    tasks = select_tasks(resolve_project_path(args.manifest), args.query_id, args.all)
    for task in tasks:
        run_one(task, args, helpers)


if __name__ == "__main__":
    main()
