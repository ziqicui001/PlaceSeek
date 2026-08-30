# python 2.1_PP2CLIP/affective_query.py --query_id M4 --mode m5 --term square

"""
Generic PP2CLIP affective scoring for PlaceSeek query outputs.

This script scores Qwen-verified physical candidates using fine-tuned OpenCLIP
and affective prompt banks generated for each query.

Core idea:
- Each affective term has a prompt bank, e.g. modern_prompts.txt.
- The mean embedding of that prompt bank is projected onto the six PP2 axes.
- Candidate image embeddings are scored against both:
  1) the PP2-projected proxy embedding, and
  2) the direct prompt-bank mean score.
- Per-term scores are averaged into s_affective_final and saved for a later
  reranking step.

Examples:
    python 2.1_PP2CLIP/affective_query.py --query_id M2 --mode m5 --term skyscraper
    python 2.1_PP2CLIP/affective_query.py --query_id M2 --mode m4 --term skyscraper
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLM_PARSED_ROOT = REPO_ROOT / "7_QueryTasks" / "llm_parsed"
DEFAULT_QWEN_ROOT = REPO_ROOT / "1.3_Qwen3" / "Qwen_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "2.1_PP2CLIP" / "PP2CLIP_Results"
DEFAULT_EMB_DIR = REPO_ROOT / "0_M2_fineturned_Clip" / "emb_out"
DEFAULT_EMB_MMAP = DEFAULT_EMB_DIR / "embeddings.f16.mmap"
DEFAULT_SHAPE_JSON = DEFAULT_EMB_DIR / "embeddings.shape.json"
DEFAULT_META_CSV = DEFAULT_EMB_DIR / "emb_meta.csv"
DEFAULT_CKPT = REPO_ROOT / "0_M2_fineturned_Clip" / "epoch04_merged_full.pt"

DEFAULT_PP2_AXES = [
    "a safe place",
    "a lively place",
    "a depressing place",
    "a beautiful place",
    "a boring place",
    "a wealthy place",
]

OUTPUT_METADATA_COLUMNS = [
    "query_id",
    "mode",
    "physical_term",
    "source_row_index",
    "rank",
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


def import_runtime_deps():
    global np, open_clip, pd, torch
    import numpy as np
    import open_clip
    import pandas as pd
    import torch
    return np, open_clip, pd, torch


def l2_normalize(x, dim=-1, eps=1e-12):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def safe_name(value: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned or "term")[:max_len]


def detect_view_col(df: pd.DataFrame) -> str | None:
    candidates = [
        "view_path",
        "image_path",
        "img_path",
        "path",
        "filepath",
        "file_path",
        "filename",
        "file_name",
        "view_file",
        "view_name",
        "image_file_name",
        "best_view_path",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def path_to_key(path_value: str) -> str:
    if pd.isna(path_value):
        return ""
    return Path(str(path_value)).name.lower()


def pano_yaw_key(pano_id: str, yaw) -> str:
    if pd.isna(pano_id):
        return ""
    yaw_str = ""
    if yaw is not None and not pd.isna(yaw):
        try:
            yaw_str = f"_{int(float(yaw)):03d}"
        except Exception:
            yaw_str = f"_{str(yaw)}"
    return f"{str(pano_id)}{yaw_str}".lower()


def read_prompt_lines(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"No prompts found in: {path}")
    return lines


def load_affective_prompt_banks(query_id: str, parsed_root: Path, selected_terms: list[str] | None) -> dict[str, list[str]]:
    affective_dir = parsed_root / query_id / "prompt_banks" / "affective"
    if selected_terms:
        files = [affective_dir / f"{term}_prompts.txt" for term in selected_terms]
    else:
        files = sorted(affective_dir.glob("*_prompts.txt"))

    banks: dict[str, list[str]] = {}
    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Affective prompt bank not found: {path}")
        term = path.stem
        if term.endswith("_prompts"):
            term = term[: -len("_prompts")]
        banks[term] = read_prompt_lines(path)
    return banks


def load_memmap_embeddings(emb_mmap: Path, shape_json: Path, dtype) -> object:
    obj = json.loads(shape_json.read_text(encoding="utf-8"))
    shape_tuple = None
    if isinstance(obj, list) and len(obj) == 2:
        shape_tuple = tuple(obj)
    elif isinstance(obj, dict):
        if "shape" in obj and isinstance(obj["shape"], list) and len(obj["shape"]) == 2:
            shape_tuple = tuple(obj["shape"])
        else:
            n = obj.get("n") or obj.get("N") or obj.get("rows") or obj.get("num_embeddings")
            d = obj.get("d") or obj.get("D") or obj.get("dim") or obj.get("cols") or obj.get("embedding_dim")
            if n is not None and d is not None:
                shape_tuple = (int(n), int(d))
    if shape_tuple is None:
        raise ValueError(f"Cannot parse embedding shape from: {shape_json}")
    return np.memmap(emb_mmap, mode="r", dtype=dtype, shape=shape_tuple)


def load_model(model_name: str, pretrained: str, ckpt: Path | None, device: str):
    model, _, _ = open_clip.create_model_and_transforms(model_name=model_name, pretrained=pretrained, device=device)
    tokenizer = open_clip.get_tokenizer(model_name)

    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {}
        for key, value in state.items():
            new_key = key[len("module.") :] if key.startswith("module.") else key
            cleaned[new_key] = value
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        print(f"[INFO] Loaded ckpt: {ckpt}")
        print(f"[INFO] Missing keys: {len(missing)}")
        print(f"[INFO] Unexpected keys: {len(unexpected)}")

    model.eval()
    return model, tokenizer


def encode_texts(model, tokenizer, prompts: list[str], device: str) -> torch.Tensor:
    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
    return l2_normalize(feats, dim=1)


def cosine_scores(img_embs: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    img_embs = l2_normalize(img_embs, dim=1)
    text_emb = l2_normalize(text_emb.unsqueeze(0), dim=1).squeeze(0)
    return img_embs @ text_emb


def project_query_to_pp2_subspace(v_query: torch.Tensor, axes: torch.Tensor):
    matrix = axes.T
    coeffs = torch.linalg.lstsq(matrix, v_query).solution
    v_proxy = matrix @ coeffs
    query_norm = torch.norm(v_query).clamp_min(1e-12)
    proxy_norm = torch.norm(v_proxy)
    alpha = max(0.0, min(1.0, (proxy_norm / query_norm).item()))
    return coeffs, l2_normalize(v_proxy.unsqueeze(0), dim=1).squeeze(0), alpha


def build_meta_index(meta_df: pd.DataFrame) -> pd.DataFrame:
    meta = meta_df.copy()
    meta["__rowid__"] = np.arange(len(meta))

    view_col = detect_view_col(meta)
    meta["__filekey__"] = meta[view_col].astype(str).map(path_to_key) if view_col else ""

    if "pano_id" in meta.columns:
        yaw_col = "yaw" if "yaw" in meta.columns else ("best_yaw" if "best_yaw" in meta.columns else None)
        if yaw_col:
            meta["__panoyaw__"] = [pano_yaw_key(pid, yaw) for pid, yaw in zip(meta["pano_id"], meta[yaw_col])]
        else:
            meta["__panoyaw__"] = meta["pano_id"].astype(str).str.lower()
    else:
        meta["__panoyaw__"] = ""

    return meta


def attach_embedding_rowids(cand_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    cand = cand_df.copy()
    meta = build_meta_index(meta_df)

    filekey_to_rowid = {}
    for _, row in meta.iterrows():
        key = row["__filekey__"]
        if key and key not in filekey_to_rowid:
            filekey_to_rowid[key] = int(row["__rowid__"])

    panoyaw_to_rowid = {}
    for _, row in meta.iterrows():
        key = row["__panoyaw__"]
        if key and key not in panoyaw_to_rowid:
            panoyaw_to_rowid[key] = int(row["__rowid__"])

    cand["__emb_rowid__"] = -1
    cand["__match_method__"] = ""

    cand_view_col = detect_view_col(cand)
    if cand_view_col:
        for idx, row in cand.iterrows():
            key = path_to_key(row[cand_view_col])
            if key in filekey_to_rowid:
                cand.at[idx, "__emb_rowid__"] = filekey_to_rowid[key]
                cand.at[idx, "__match_method__"] = "file_name"

    yaw_col = "yaw" if "yaw" in cand.columns else ("best_yaw" if "best_yaw" in cand.columns else None)
    if "pano_id" in cand.columns:
        for idx, row in cand.iterrows():
            if cand.at[idx, "__emb_rowid__"] >= 0:
                continue
            key = pano_yaw_key(row["pano_id"], row[yaw_col] if yaw_col else None)
            if key in panoyaw_to_rowid:
                cand.at[idx, "__emb_rowid__"] = panoyaw_to_rowid[key]
                cand.at[idx, "__match_method__"] = "pano_yaw"

    pano_to_rowid = {}
    if "pano_id" in meta.columns:
        for _, row in meta.iterrows():
            key = str(row["pano_id"]).lower()
            if key not in pano_to_rowid:
                pano_to_rowid[key] = int(row["__rowid__"])

    if "pano_id" in cand.columns:
        for idx, row in cand.iterrows():
            if cand.at[idx, "__emb_rowid__"] >= 0:
                continue
            key = str(row["pano_id"]).lower()
            if key in pano_to_rowid:
                cand.at[idx, "__emb_rowid__"] = pano_to_rowid[key]
                cand.at[idx, "__match_method__"] = "pano_id"

    return cand


def infer_candidate_csv(qwen_root: Path, query_id: str, mode: str, physical_term: str) -> Path:
    return qwen_root / query_id / mode / physical_term / f"{query_id.lower()}_{mode}_{physical_term}_qwen_verified.csv"


def compact_affective_output(cand_df: pd.DataFrame) -> pd.DataFrame:
    metadata_cols = [col for col in OUTPUT_METADATA_COLUMNS if col in cand_df.columns]
    final_cols = [col for col in ["s_affective_final", "affective_terms_used", "pp2_axes_used"] if col in cand_df.columns]
    term_score_cols = [
        col
        for col in cand_df.columns
        if col.startswith("s_affective_")
        and col != "s_affective_final"
        and not col.endswith("_proxy")
        and not col.endswith("_prompt")
    ]
    analysis_cols = [col for col in cand_df.columns if col.startswith("affective_")]

    output_cols = []
    for col in metadata_cols + final_cols + term_score_cols + analysis_cols:
        if col not in output_cols:
            output_cols.append(col)
    return cand_df.loc[:, output_cols].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic PP2CLIP affective scoring for one query/mode/physical term.")
    parser.add_argument("--query_id", required=True)
    parser.add_argument("--mode", required=True, choices=["m4", "m5"])
    parser.add_argument("--term", required=True, help="Physical term folder, e.g. skyscraper.")
    parser.add_argument("--candidate_csv", help="Optional Qwen-verified candidate CSV override.")
    parser.add_argument("--affective_terms", help="Comma-separated affective terms. Default: all affective prompt banks.")
    parser.add_argument("--parsed_root", default=str(DEFAULT_LLM_PARSED_ROOT))
    parser.add_argument("--qwen_root", default=str(DEFAULT_QWEN_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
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
    parser.add_argument("--drop_unmatched", action="store_true", help="Drop candidates that cannot be matched to embedding rows.")
    args = parser.parse_args()

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    import_runtime_deps()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        args.device = "cpu"

    parsed_root = Path(args.parsed_root)
    qwen_root = Path(args.qwen_root)
    output_root = Path(args.output_root)
    candidate_csv = Path(args.candidate_csv) if args.candidate_csv else infer_candidate_csv(qwen_root, args.query_id, args.mode, args.term)
    if not candidate_csv.exists():
        raise FileNotFoundError(f"Candidate CSV not found: {candidate_csv}")

    selected_terms = [term.strip() for term in args.affective_terms.split(",") if term.strip()] if args.affective_terms else None
    prompt_banks = load_affective_prompt_banks(args.query_id, parsed_root, selected_terms)
    if not prompt_banks:
        raise ValueError(f"No affective prompt banks found for query {args.query_id}.")

    print(f"[INFO] Affective terms: {', '.join(prompt_banks)}")
    print("[INFO] Loading model and embeddings...")
    model, tokenizer = load_model(args.model_name, args.pretrained, Path(args.ckpt) if args.ckpt else None, args.device)
    np_dtype = np.float16 if args.emb_dtype == "float16" else np.float32
    emb_all = load_memmap_embeddings(Path(args.emb_mmap), Path(args.shape_json), dtype=np_dtype)

    meta_df = pd.read_csv(args.meta_csv)
    cand_df = pd.read_csv(candidate_csv)
    cand_df.insert(0, "source_row_index", np.arange(len(cand_df)))
    cand_df.insert(0, "physical_term", args.term)
    cand_df.insert(0, "mode", args.mode)
    cand_df.insert(0, "query_id", args.query_id)
    cand_df = attach_embedding_rowids(cand_df, meta_df)

    matched_mask = cand_df["__emb_rowid__"] >= 0
    print(f"[INFO] Matched {int(matched_mask.sum())}/{len(cand_df)} candidates")
    if not matched_mask.any():
        raise RuntimeError("No candidates matched fine-tuned embedding rows.")
    if args.drop_unmatched:
        cand_df = cand_df.loc[matched_mask].copy().reset_index(drop=True)

    rowids = cand_df["__emb_rowid__"].to_numpy()
    valid_mask = rowids >= 0
    emb_sel = emb_all[rowids[valid_mask]]
    img_embs = torch.from_numpy(np.asarray(emb_sel, dtype=np.float32)).to(args.device)
    img_embs = l2_normalize(img_embs, dim=1)

    print("[INFO] Encoding PP2 axes...")
    axis_embs = encode_texts(model, tokenizer, DEFAULT_PP2_AXES, args.device)

    term_scores = []
    for affective_term, prompts in prompt_banks.items():
        print(f"[INFO] Scoring affective term: {affective_term}")
        prompt_embs = encode_texts(model, tokenizer, prompts, args.device)
        v_query = l2_normalize(prompt_embs.mean(dim=0, keepdim=True), dim=1).squeeze(0)
        coeffs, v_proxy, alpha = project_query_to_pp2_subspace(v_query, axis_embs)

        s_proxy = cosine_scores(img_embs, v_proxy)
        prompt_component_scores = [cosine_scores(img_embs, prompt_embs[i]) for i in range(prompt_embs.shape[0])]
        s_prompt = torch.stack(prompt_component_scores, dim=0).mean(dim=0)
        s_term = args.proxy_weight * s_proxy + args.prompt_weight * s_prompt

        name = safe_name(affective_term, 40)
        idx_valid = np.where(valid_mask)[0]
        cand_df.loc[idx_valid, f"s_affective_{name}_proxy"] = s_proxy.detach().cpu().numpy()
        cand_df.loc[idx_valid, f"s_affective_{name}_prompt"] = s_prompt.detach().cpu().numpy()
        cand_df.loc[idx_valid, f"s_affective_{name}"] = s_term.detach().cpu().numpy()
        cand_df[f"affective_{name}_alpha"] = float(alpha)
        cand_df[f"affective_{name}_prompts_used"] = " | ".join(prompts)
        for axis_prompt, coeff in zip(DEFAULT_PP2_AXES, coeffs):
            cand_df[f"affective_{name}_coeff_{safe_name(axis_prompt, 30)}"] = float(coeff.detach().cpu().item())

        term_scores.append(s_term)

    s_final = torch.stack(term_scores, dim=0).mean(dim=0)
    cand_df.loc[np.where(valid_mask)[0], "s_affective_final"] = s_final.detach().cpu().numpy()
    cand_df["affective_terms_used"] = " | ".join(prompt_banks.keys())
    cand_df["pp2_axes_used"] = " | ".join(DEFAULT_PP2_AXES)

    out_dir = output_root / args.query_id / args.mode / args.term
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.query_id.lower()}_{args.mode}_{args.term}_pp2clip_affective_scores.csv"
    output_df = compact_affective_output(cand_df)
    output_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved: {out_csv}")


if __name__ == "__main__":
    main()
