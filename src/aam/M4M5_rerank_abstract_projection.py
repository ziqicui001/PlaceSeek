# python D:\AAG\Milano_SVI\lang2img\2.1_PP2CLIP\M4_rerank_abstract_projection.py `
#   --prompt_txt "D:\AAG\Milano_SVI\lang2img\2.1_PP2CLIP\prompts.txt" `
#   --candidate_csv "D:\AAG\Milano_SVI\lang2img\1.3_Clean\1.3_output_M5.csv" `
#   --emb_mmap "D:\AAG\Milano_SVI\lang2img\0_M2_fineturned_Clip\emb_out\embeddings.f16.mmap" `
#   --shape_json "D:\AAG\Milano_SVI\lang2img\0_M2_fineturned_Clip\emb_out\embeddings.shape.json" `
#   --meta_csv "D:\AAG\Milano_SVI\lang2img\0_M2_fineturned_Clip\emb_out\emb_meta.csv" `
#   --ckpt "D:\AAG\Milano_SVI\lang2img\0_M2_fineturned_Clip\epoch04_merged_full.pt" `
#   --model_name "ViT-L-14" `
#   --pretrained "openai" `
#   --emb_dtype float16 `
#   --out_csv "D:\AAG\Milano_SVI\lang2img\2.1_PP2CLIP\M5_reranked_safe_quiet.csv"


import os
import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import open_clip


# =========================================================
# Utils
# =========================================================

def l2_normalize(x: torch.Tensor, dim=-1, eps=1e-12) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def safe_name(s: str, max_len: int = 80) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len]


def cosine_scores(img_embs: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
    """
    img_embs: [N, D]
    text_emb: [D]
    return: [N]
    """
    img_embs = l2_normalize(img_embs, dim=1)
    text_emb = l2_normalize(text_emb.unsqueeze(0), dim=1).squeeze(0)
    return img_embs @ text_emb


def detect_view_col(df: pd.DataFrame) -> str | None:
    candidates = [
        "view_path", "image_path", "img_path", "path", "filepath", "file_path",
        "filename", "file_name", "view_file", "view_name", "image_file_name"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def path_to_key(p: str) -> str:
    if pd.isna(p):
        return ""
    return Path(str(p)).name.lower()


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


# =========================================================
# Prompt file parser
# =========================================================

def parse_prompt_txt(txt_path: str) -> dict:
    """
    支持格式：

    full_query: a safe, quiet place

    safe_prompt: a safe place
    quiet_prompt: a quiet place

    quiet_ensemble:
    a quiet place
    a peaceful place
    a calm place

    pp2_axes:
    a safe place
    a lively place
    a depressing place
    a beautiful place
    a boring place
    a wealthy place
    """
    text = Path(txt_path).read_text(encoding="utf-8").splitlines()

    result = {
        "full_query": None,
        "safe_prompt": None,
        "quiet_prompt": None,
        "quiet_ensemble": [],
        "pp2_axes": []
    }

    current_block = None

    for raw in text:
        line = raw.strip()
        if not line:
            continue

        if ":" in line:
            key, val = line.split(":", 1)
            key = key.strip().lower()
            val = val.strip()

            if key in {"full_query", "safe_prompt", "quiet_prompt"}:
                result[key] = val
                current_block = None
                continue

            if key in {"quiet_ensemble", "pp2_axes"}:
                current_block = key
                if val:
                    result[key].append(val)
                continue

        if current_block in {"quiet_ensemble", "pp2_axes"}:
            result[current_block].append(line)

    if not result["full_query"]:
        raise ValueError("prompt.txt 中缺少 full_query")

    if not result["safe_prompt"]:
        result["safe_prompt"] = "a safe place"

    if not result["quiet_prompt"]:
        result["quiet_prompt"] = "a quiet place"

    if not result["quiet_ensemble"]:
        result["quiet_ensemble"] = [
            "a quiet place",
            "a peaceful place",
            "a calm place"
        ]

    if not result["pp2_axes"]:
        result["pp2_axes"] = [
            "a safe place",
            "a lively place",
            "a depressing place",
            "a beautiful place",
            "a boring place",
            "a wealthy place",
        ]

    if len(result["pp2_axes"]) != 6:
        raise ValueError(f"pp2_axes 必须正好 6 条，当前为 {len(result['pp2_axes'])}")

    return result


# =========================================================
# Embeddings
# =========================================================

def load_memmap_embeddings(emb_mmap: str, shape_json: str, dtype=np.float16) -> np.memmap:
    obj = json.loads(Path(shape_json).read_text(encoding="utf-8"))

    shape_tuple = None

    # 1) 直接是 list: [N, D]
    if isinstance(obj, list):
        if len(obj) == 2:
            shape_tuple = tuple(obj)

    # 2) dict 常见格式
    elif isinstance(obj, dict):
        # {"shape": [N, D]}
        if "shape" in obj:
            shp = obj["shape"]
            if isinstance(shp, list) and len(shp) == 2:
                shape_tuple = tuple(shp)
            elif isinstance(shp, dict):
                n = (
                    shp.get("n") or shp.get("N") or
                    shp.get("rows") or shp.get("num_embeddings")
                )
                d = (
                    shp.get("d") or shp.get("D") or
                    shp.get("dim") or shp.get("cols") or shp.get("embedding_dim")
                )
                if n is not None and d is not None:
                    shape_tuple = (int(n), int(d))

        # 顶层直接写 N/D 或 n/d
        if shape_tuple is None:
            n = (
                obj.get("n") or obj.get("N") or
                obj.get("rows") or obj.get("num_embeddings")
            )
            d = (
                obj.get("d") or obj.get("D") or
                obj.get("dim") or obj.get("cols") or obj.get("embedding_dim")
            )
            if n is not None and d is not None:
                shape_tuple = (int(n), int(d))

    if shape_tuple is None:
        raise ValueError(f"无法从 shape_json 解析 shape，请检查文件内容：{shape_json}")

    print(f"[INFO] Parsed embedding shape: {shape_tuple}, dtype={dtype}")
    arr = np.memmap(emb_mmap, mode="r", dtype=dtype, shape=shape_tuple)
    return arr


def encode_texts(model, tokenizer, prompts, device="cuda"):
    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens)
        feats = l2_normalize(feats, dim=1)
    return feats


# =========================================================
# Projection
# =========================================================

def project_query_to_pp2_subspace(v_query: torch.Tensor, B: torch.Tensor):
    """
    v_query: [D]
    B: [6, D]
    return:
      coeffs: [6]
      v_proxy: [D]
      v_residual: [D]
      alpha: float
    """
    A = B.T  # [D, 6]
    b = v_query  # [D]

    sol = torch.linalg.lstsq(A, b).solution  # [6]
    coeffs = sol

    v_proxy = A @ coeffs
    v_residual = v_query - v_proxy

    qn = torch.norm(v_query).clamp_min(1e-12)
    pn = torch.norm(v_proxy)
    alpha = (pn / qn).item()
    alpha = max(0.0, min(1.0, alpha))

    return coeffs, v_proxy, v_residual, alpha


# =========================================================
# Model loading
# =========================================================

def load_model(model_name: str, pretrained: str, ckpt: str | None, device: str):
    model, _, _ = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained,
        device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)

    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        # 兼容 DataParallel 前缀
        cleaned = {}
        for k, v in state.items():
            nk = k
            if nk.startswith("module."):
                nk = nk[len("module."):]
            cleaned[nk] = v

        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        print(f"[INFO] Loaded ckpt: {ckpt}")
        print(f"[INFO] Missing keys: {len(missing)}")
        print(f"[INFO] Unexpected keys: {len(unexpected)}")

    model.eval()
    return model, tokenizer


# =========================================================
# Candidate matching
# =========================================================

def build_meta_index(meta_df: pd.DataFrame) -> pd.DataFrame:
    meta = meta_df.copy()

    meta["__rowid__"] = np.arange(len(meta))
    view_col = detect_view_col(meta)

    if view_col:
        meta["__filekey__"] = meta[view_col].astype(str).map(path_to_key)
    else:
        meta["__filekey__"] = ""

    if "pano_id" in meta.columns:
        yaw_col = "yaw" if "yaw" in meta.columns else ("best_yaw" if "best_yaw" in meta.columns else None)
        if yaw_col:
            meta["__panoyaw__"] = [
                pano_yaw_key(pid, y) for pid, y in zip(meta["pano_id"], meta[yaw_col])
            ]
        else:
            meta["__panoyaw__"] = meta["pano_id"].astype(str).str.lower()
    else:
        meta["__panoyaw__"] = ""

    return meta


def attach_embedding_rowids(cand_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    cand = cand_df.copy()
    meta = build_meta_index(meta_df)

    filekey_to_rowid = {}
    for _, r in meta.iterrows():
        k = r["__filekey__"]
        if k and k not in filekey_to_rowid:
            filekey_to_rowid[k] = int(r["__rowid__"])

    panoyaw_to_rowid = {}
    for _, r in meta.iterrows():
        k = r["__panoyaw__"]
        if k and k not in panoyaw_to_rowid:
            panoyaw_to_rowid[k] = int(r["__rowid__"])

    cand["__emb_rowid__"] = -1
    cand["__match_method__"] = ""

    cand_view_col = detect_view_col(cand)

    # 1) 优先按图片文件名匹配
    if cand_view_col:
        for i, row in cand.iterrows():
            fk = path_to_key(row[cand_view_col])
            if fk in filekey_to_rowid:
                cand.at[i, "__emb_rowid__"] = filekey_to_rowid[fk]
                cand.at[i, "__match_method__"] = "file_name"

    # 2) 如果还没匹配上，尝试 pano_id + yaw
    yaw_col = "yaw" if "yaw" in cand.columns else ("best_yaw" if "best_yaw" in cand.columns else None)
    if "pano_id" in cand.columns:
        for i, row in cand.iterrows():
            if cand.at[i, "__emb_rowid__"] >= 0:
                continue
            y = row[yaw_col] if yaw_col else None
            pk = pano_yaw_key(row["pano_id"], y)
            if pk in panoyaw_to_rowid:
                cand.at[i, "__emb_rowid__"] = panoyaw_to_rowid[pk]
                cand.at[i, "__match_method__"] = "pano_yaw"

    # 3) 如果还没匹配上，尝试 pano_id
    pano_to_rowid = {}
    if "pano_id" in meta.columns:
        for _, r in meta.iterrows():
            pk = str(r["pano_id"]).lower()
            if pk not in pano_to_rowid:
                pano_to_rowid[pk] = int(r["__rowid__"])

    if "pano_id" in cand.columns:
        for i, row in cand.iterrows():
            if cand.at[i, "__emb_rowid__"] >= 0:
                continue
            pk = str(row["pano_id"]).lower()
            if pk in pano_to_rowid:
                cand.at[i, "__emb_rowid__"] = pano_to_rowid[pk]
                cand.at[i, "__match_method__"] = "pano_id"

    return cand


# =========================================================
# Main scoring
# =========================================================

def zscore_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + 1e-12)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--prompt_txt", type=str, required=True)
    parser.add_argument("--candidate_csv", type=str, required=True)
    parser.add_argument("--emb_mmap", type=str, required=True)
    parser.add_argument("--shape_json", type=str, required=True)
    parser.add_argument("--meta_csv", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)

    parser.add_argument("--model_name", type=str, default="ViT-L-14")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--ckpt", type=str, default="")

    parser.add_argument("--emb_dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--w_safe", type=float, default=0.5)
    parser.add_argument("--w_quiet", type=float, default=0.5)

    parser.add_argument("--keep_unmatched", action="store_true",
                        help="保留未匹配到 embedding 的候选，分数填 NaN；默认丢弃")

    args = parser.parse_args()

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    print("[INFO] Reading prompt txt...")
    prompt_cfg = parse_prompt_txt(args.prompt_txt)

    print("[INFO] Loading model...")
    model, tokenizer = load_model(
        model_name=args.model_name,
        pretrained=args.pretrained,
        ckpt=args.ckpt if args.ckpt else None,
        device=args.device
    )

    print("[INFO] Loading embeddings memmap...")
    np_dtype = np.float16 if args.emb_dtype == "float16" else np.float32
    emb_all = load_memmap_embeddings(args.emb_mmap, args.shape_json, dtype=np_dtype)

    print("[INFO] Reading meta/candidate CSV...")
    meta_df = pd.read_csv(args.meta_csv)
    cand_df = pd.read_csv(args.candidate_csv)

    print("[INFO] Matching candidate rows to embedding rows...")
    cand_df = attach_embedding_rowids(cand_df, meta_df)

    matched_mask = cand_df["__emb_rowid__"] >= 0
    n_matched = int(matched_mask.sum())
    n_total = len(cand_df)
    print(f"[INFO] Matched {n_matched}/{n_total} candidates")

    if n_matched == 0:
        raise RuntimeError("没有任何 candidate 成功匹配到 embedding 行，请检查 candidate_csv / meta_csv 路径列与 pano_id/yaw")

    if not args.keep_unmatched:
        cand_df = cand_df.loc[matched_mask].copy().reset_index(drop=True)

    rowids = cand_df["__emb_rowid__"].to_numpy()
    valid_mask = rowids >= 0

    # 准备结果列
    for c in ["s_safe", "s_quiet_proxy", "s_quiet_prompt", "s_quiet", "s_final"]:
        cand_df[c] = np.nan

    # 取出已匹配 embeddings
    emb_sel = emb_all[rowids[valid_mask]]
    img_embs = torch.from_numpy(np.asarray(emb_sel, dtype=np.float32)).to(args.device)
    img_embs = l2_normalize(img_embs, dim=1)

    # Encode text
    safe_prompt = prompt_cfg["safe_prompt"]
    quiet_prompt = prompt_cfg["quiet_prompt"]
    quiet_ensemble = prompt_cfg["quiet_ensemble"]
    pp2_axes = prompt_cfg["pp2_axes"]

    print("[INFO] Encoding text prompts...")
    axis_embs = encode_texts(model, tokenizer, pp2_axes, device=args.device)               # [6, D]
    sq_embs = encode_texts(model, tokenizer, [safe_prompt, quiet_prompt], device=args.device)
    quiet_prompt_embs = encode_texts(model, tokenizer, quiet_ensemble, device=args.device)

    v_safe = sq_embs[0]
    v_quiet = sq_embs[1]

    # quiet projection
    coeffs, v_proxy, v_residual, alpha = project_query_to_pp2_subspace(v_quiet, axis_embs)
    v_proxy = l2_normalize(v_proxy.unsqueeze(0), dim=1).squeeze(0)

    # scores
    print("[INFO] Computing scores...")
    s_safe = cosine_scores(img_embs, v_safe)
    s_quiet_proxy = cosine_scores(img_embs, v_proxy)

    # quiet prompt ensemble
    qp_scores = []
    for i in range(quiet_prompt_embs.shape[0]):
        qp_scores.append(cosine_scores(img_embs, quiet_prompt_embs[i]))
    s_quiet_prompt = torch.stack(qp_scores, dim=0).mean(dim=0)

    s_quiet = alpha * s_quiet_proxy + (1.0 - alpha) * s_quiet_prompt
    s_final = args.w_safe * s_safe + args.w_quiet * s_quiet

    # 写回
    idx_valid = np.where(valid_mask)[0]
    cand_df.loc[idx_valid, "s_safe"] = s_safe.detach().cpu().numpy()
    cand_df.loc[idx_valid, "s_quiet_proxy"] = s_quiet_proxy.detach().cpu().numpy()
    cand_df.loc[idx_valid, "s_quiet_prompt"] = s_quiet_prompt.detach().cpu().numpy()
    cand_df.loc[idx_valid, "s_quiet"] = s_quiet.detach().cpu().numpy()
    cand_df.loc[idx_valid, "s_final"] = s_final.detach().cpu().numpy()

    cand_df = cand_df.sort_values("s_final", ascending=False, na_position="last").reset_index(drop=True)

    # 附加一些全局信息，方便检查
    coeff_map = {f"quiet_coeff_{safe_name(pp2_axes[i], 30)}": float(coeffs[i].detach().cpu().item()) for i in range(6)}
    alpha_value = float(alpha)

    for k, v in coeff_map.items():
        cand_df[k] = v
    cand_df["quiet_alpha"] = alpha_value
    cand_df["full_query"] = prompt_cfg["full_query"]
    cand_df["safe_prompt_used"] = safe_prompt
    cand_df["quiet_prompt_used"] = quiet_prompt
    cand_df["quiet_ensemble_used"] = " | ".join(quiet_ensemble)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    cand_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    print("[DONE] Saved:", args.out_csv)
    print("[INFO] quiet alpha =", alpha_value)
    print("[INFO] quiet projection coeffs:")
    for i, ax in enumerate(pp2_axes):
        print(f"  {ax}: {float(coeffs[i].detach().cpu().item()):.6f}")


if __name__ == "__main__":
    main()