# python Search_CLIP.py `
#   --emb_mmap "emb_out_4_L/embeddings.f16.mmap" `
#   --shape_json "emb_out_4_L/embeddings.shape.json" `
#   --meta_csv "emb_out_4_L/emb_meta.csv" `
#   --views_dir "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4" `
#   --prompt_file "bench_prompts.txt" `
#   --baseline_n 3000 `
#   --baseline_quantile 0.99 `
#   --batch_size 65536 `
#   --amp

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import open_clip


def safe_name(s: str, max_len: int = 80) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] if len(s) > max_len else s


def detect_view_col(df: pd.DataFrame) -> str | None:
    candidates = [
        "view_path", "image_path", "path", "filepath", "file_path",
        "filename", "file_name", "view_file", "view_name", "img_path"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_yaw_col(df: pd.DataFrame) -> str | None:
    candidates = ["yaw", "heading", "angle", "view_yaw"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_lng_col(df: pd.DataFrame) -> str | None:
    candidates = ["lng", "lon", "longitude", "x"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_lat_col(df: pd.DataFrame) -> str | None:
    candidates = ["lat", "latitude", "y"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_prompts(prompt_file: str) -> list[str]:
    p = Path(prompt_file)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "prompts" in data:
            data = data["prompts"]
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("JSON prompt file must be a list[str] or {'prompts':[...]} ")
        prompts = [x.strip() for x in data if x.strip()]
    else:
        prompts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if len(prompts) < 1:
        raise ValueError("Need at least 1 prompt.")
    return prompts


def encode_texts_vitl14(prompts: list[str], device: str = "cuda", amp: bool = True) -> np.ndarray:
    device = device if (torch.cuda.is_available() and device.startswith("cuda")) else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()

    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        if device.startswith("cuda"):
            with torch.amp.autocast("cuda", enabled=amp):
                z = model.encode_text(tokens)
        else:
            z = model.encode_text(tokens)

        z = z / (z.norm(dim=-1, keepdim=True) + 1e-9)

    return z.detach().cpu().numpy().astype(np.float32)  # (P, D)


def plot_hist(scores: np.ndarray, out_png: str, bins: int, title: str):
    plt.figure()
    plt.hist(scores, bins=bins)
    plt.title(title)
    plt.xlabel("pano best-view score")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_cdf(scores: np.ndarray, out_png: str, title: str):
    s = np.sort(scores)
    y = np.arange(1, len(s) + 1) / len(s)
    plt.figure()
    plt.plot(s, y)
    plt.title(title)
    plt.xlabel("pano best-view score")
    plt.ylabel("CDF")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mmap", required=True, help="emb_out/embeddings.f16.mmap")
    ap.add_argument("--shape_json", required=True, help="emb_out/embeddings.shape.json")
    ap.add_argument("--meta_csv", required=True, help="emb_out/emb_meta.csv")
    ap.add_argument("--views_dir", required=True, help='folder containing cropped views, e.g. "views_4"')
    ap.add_argument("--prompt_file", required=True, help="JSON or TXT prompt bank file")

    ap.add_argument("--baseline_n", type=int, default=3000, help="baseline pano count for tau")
    ap.add_argument("--baseline_quantile", type=float, default=0.99, help="e.g. 0.99")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--batch_size", type=int, default=65536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--bins", type=int, default=80)
    ap.add_argument("--out_dir", default="cand_out_view2pano")
    ap.add_argument("--run_tag", help="Optional output file prefix. Defaults to prompt_file stem.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------
    # Load shape / embeddings
    # ---------------------------
    shape = json.loads(Path(args.shape_json).read_text(encoding="utf-8"))
    N = int(shape["N"])
    D = int(shape["D"])

    emb = np.memmap(args.emb_mmap, dtype=np.float16, mode="r", shape=(N, D))

    # ---------------------------
    # Load meta
    # ---------------------------
    meta = pd.read_csv(args.meta_csv)
    if len(meta) != N:
        print(f"[WARN] meta rows ({len(meta)}) != embeddings N ({N}). Ensure alignment.")

    if "pano_id" not in meta.columns:
        raise ValueError("meta_csv must contain 'pano_id'.")

    view_col = detect_view_col(meta)
    yaw_col = detect_yaw_col(meta)
    lng_col = detect_lng_col(meta)
    lat_col = detect_lat_col(meta)

    if view_col is None:
        raise ValueError("No usable view path column found in meta_csv.")
    if yaw_col is None:
        print("[WARN] No yaw column found. best_yaw will be empty.")
    if lng_col is None:
        print("[WARN] No lng column found.")
    if lat_col is None:
        print("[WARN] No lat column found.")

    views_dir = Path(args.views_dir)

    def to_fullpath(x: str) -> str:
        s = str(x).strip().replace("/", os.sep).replace("\\", os.sep)
        p = Path(s)

        # 已经是绝对路径，直接返回
        if p.is_absolute():
            return str(p)

        # 如果相对路径里已经包含 views_dir 的最后一级目录名，比如 views_4\xxx.jpg
        # 就不要再重复拼一次 views_4
        views_dir_name = views_dir.name.lower()
        parts_lower = [part.lower() for part in p.parts]

        if len(parts_lower) > 0 and parts_lower[0] == views_dir_name:
            return str(views_dir.parent / p)

        return str(views_dir / p)
        

    meta["_view_path"] = meta[view_col].astype(str)
    meta["_view_fullpath"] = meta["_view_path"].apply(to_fullpath)

    if yaw_col is None:
        meta["_yaw"] = np.nan
    else:
        meta["_yaw"] = meta[yaw_col]

    if lng_col is None:
        meta["_lng"] = np.nan
    else:
        meta["_lng"] = meta[lng_col]

    if lat_col is None:
        meta["_lat"] = np.nan
    else:
        meta["_lat"] = meta[lat_col]

    # ---------------------------
    # Factorize pano ids
    # ---------------------------
    pano_ids = meta["pano_id"].astype(str).to_numpy()
    pano_codes, unique_panos = pd.factorize(pano_ids, sort=False)
    PANO_N = len(unique_panos)

    # ---------------------------
    # Load / encode prompts
    # ---------------------------
    prompts = load_prompts(args.prompt_file)
    bank_tag = safe_name(args.run_tag) if args.run_tag else safe_name(Path(args.prompt_file).stem)
    print(f"Loaded {len(prompts)} prompts from {args.prompt_file}")

    device = args.device if (torch.cuda.is_available() and args.device.startswith("cuda")) else "cpu"
    text_emb = encode_texts_vitl14(prompts, device=device, amp=args.amp)  # (P, D)
    P = text_emb.shape[0]
    print(f"Text embeddings: P={P}, D={text_emb.shape[1]} on device={device}")

    # ---------------------------
    # Compute full view-prompt matrix
    # ---------------------------
    scores_full = np.empty((N, P), dtype=np.float32)

    text_emb_t = torch.from_numpy(text_emb).to(device)  # (P, D)
    text_emb_t = text_emb_t / (torch.linalg.norm(text_emb_t, dim=1, keepdim=True) + 1e-9)

    print("\nScoring all views against all prompts...")
    for start in range(0, N, args.batch_size):
        end = min(N, start + args.batch_size)

        x = np.array(emb[start:end], dtype=np.float16, copy=True)

        xt = None
        s = None
        s_np = None
        try:
            xt = torch.from_numpy(x).to(device).to(torch.float32)
            xt = xt / (torch.linalg.norm(xt, dim=1, keepdim=True) + 1e-9)

            with torch.no_grad():
                if device.startswith("cuda"):
                    with torch.amp.autocast("cuda", enabled=args.amp):
                        s = (xt @ text_emb_t.T).to(torch.float32)  # (B, P)
                else:
                    s = (xt @ text_emb_t.T).to(torch.float32)

            s_np = s.detach().cpu().numpy()
            scores_full[start:end] = s_np

        finally:
            if xt is not None:
                del xt
            if s is not None:
                del s
            if s_np is not None:
                del s_np
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        if start % (args.batch_size * 10) == 0 or end == N:
            print(f"  processed {end:,}/{N:,} views")

    # ---------------------------
    # Per-view: best prompt / best score
    # ---------------------------
    view_best_prompt_idx = np.argmax(scores_full, axis=1)
    view_best_score = scores_full[np.arange(N), view_best_prompt_idx]

    meta_view = meta.copy()
    meta_view["view_score_best"] = view_best_score
    meta_view["prompt_best"] = [prompts[i] for i in view_best_prompt_idx]

    # ---------------------------
    # Per-pano: best view
    # ---------------------------
    pano_best_score = np.full(PANO_N, -1e9, dtype=np.float32)
    pano_best_view_idx = np.full(PANO_N, -1, dtype=np.int64)

    for i in range(N):
        code = pano_codes[i]
        s = view_best_score[i]
        if s > pano_best_score[code]:
            pano_best_score[code] = s
            pano_best_view_idx[code] = i

    # pano num_views
    pano_num_views = np.bincount(pano_codes, minlength=PANO_N)

    # ---------------------------
    # Baseline threshold tau from pano best-view score
    # ---------------------------
    rng = np.random.default_rng(args.seed)
    baseline_n = min(args.baseline_n, PANO_N)
    baseline_sel = rng.choice(PANO_N, size=baseline_n, replace=False)
    baseline_scores = pano_best_score[baseline_sel]
    tau = float(np.quantile(baseline_scores, float(args.baseline_quantile)))

    # pano num_views_above_thresh: threshold = tau
    pano_num_views_above_thresh = np.zeros(PANO_N, dtype=np.int32)
    above_mask = view_best_score >= tau
    for i in np.where(above_mask)[0]:
        pano_num_views_above_thresh[pano_codes[i]] += 1

    keep_mask = pano_best_score >= tau
    keep_codes = np.where(keep_mask)[0]

    # ---------------------------
    # Build pano-level main table
    # ---------------------------
    best_rows = pano_best_view_idx[keep_codes]
    pano_out = pd.DataFrame({
        "pano_id": unique_panos[keep_codes].astype(str),
        "best_yaw": meta.loc[best_rows, "_yaw"].to_numpy(),
        "lng": meta.loc[best_rows, "_lng"].to_numpy(),
        "lat": meta.loc[best_rows, "_lat"].to_numpy(),
        "best_view_path": meta.loc[best_rows, "_view_fullpath"].to_numpy(),
        "best_view_score": pano_best_score[keep_codes],
        "prompt_best": meta_view.loc[best_rows, "prompt_best"].to_numpy(),
        "num_views": pano_num_views[keep_codes],
        "num_views_above_thresh": pano_num_views_above_thresh[keep_codes],
    })

    pano_out = pano_out.sort_values("best_view_score", ascending=False).reset_index(drop=True)
    pano_out.insert(0, "rank", np.arange(1, len(pano_out) + 1))

    # ---------------------------
    # Build view-level evidence table
    # ---------------------------
    best_view_mask = np.zeros(N, dtype=bool)
    best_view_mask[pano_best_view_idx[pano_best_view_idx >= 0]] = True

    view_out = pd.DataFrame({
        "pano_id": meta["pano_id"].astype(str),
        "yaw": meta["_yaw"],
        "lng": meta["_lng"],
        "lat": meta["_lat"],
        "view_path": meta["_view_fullpath"],
        "view_score_best": meta_view["view_score_best"],
        "prompt_best": meta_view["prompt_best"],
        "is_best_view_for_pano": best_view_mask.astype(int),
    })

    keep_pano_ids = set(pano_out["pano_id"].astype(str).tolist())
    view_out = view_out[view_out["pano_id"].astype(str).isin(keep_pano_ids)].copy()

    view_out = view_out.sort_values(
        ["pano_id", "view_score_best"],
        ascending=[True, False]
    ).reset_index(drop=True)

    # ---------------------------
    # Build full matrix
    # ---------------------------
    keep_view_mask = meta["pano_id"].astype(str).isin(keep_pano_ids).to_numpy()
    keep_view_idx = np.where(keep_view_mask)[0]

    matrix_base = pd.DataFrame({
        "pano_id": meta.loc[keep_view_idx, "pano_id"].astype(str).to_numpy(),
        "yaw": meta.loc[keep_view_idx, "_yaw"].to_numpy(),
        "lng": meta.loc[keep_view_idx, "_lng"].to_numpy(),
        "lat": meta.loc[keep_view_idx, "_lat"].to_numpy(),
        "view_path": meta.loc[keep_view_idx, "_view_fullpath"].to_numpy(),
    })

    prompt_cols = {f"score_prompt_{k+1:02d}": scores_full[keep_view_idx, k] for k in range(P)}
    matrix_scores = pd.DataFrame(prompt_cols)

    prompt_name_cols = {f"prompt_{k+1:02d}": [prompts[k]] * len(keep_view_idx) for k in range(P)}
    matrix_promptnames = pd.DataFrame(prompt_name_cols)

    full_matrix_out = pd.concat([matrix_base, matrix_scores, matrix_promptnames], axis=1)

    # ---------------------------
    # Save outputs
    # ---------------------------
    pano_csv = out_dir / f"{bank_tag}_pano_ranked_baseline_q{int(args.baseline_quantile*100)}.csv"
    view_csv = out_dir / f"{bank_tag}_view_evidence_baseline_q{int(args.baseline_quantile*100)}.csv"
    matrix_csv = out_dir / f"{bank_tag}_view_prompt_full_matrix_baseline_q{int(args.baseline_quantile*100)}.csv"

    pano_out.to_csv(pano_csv, index=False, encoding="utf-8")
    view_out.to_csv(view_csv, index=False, encoding="utf-8")
    full_matrix_out.to_csv(matrix_csv, index=False, encoding="utf-8")

    # ---------------------------
    # Stats / plots
    # ---------------------------
    stats = {
        "prompt_file": str(args.prompt_file),
        "num_prompts": int(P),
        "aggregation": {
            "view_level": "max over prompts",
            "pano_level": "max over views",
            "ranking_unit": "pano",
        },
        "embeddings": {
            "N_views": int(N),
            "D": int(D),
            "dtype": "float16 mmap",
        },
        "pano_count": int(PANO_N),
        "baseline_n": int(baseline_n),
        "baseline_quantile": float(args.baseline_quantile),
        "tau": tau,
        "num_views_above_thresh_definition": "count of views whose view_score_best >= tau",
        "selected_panos": int(len(pano_out)),
        "selected_ratio": float(len(pano_out) / max(1, PANO_N)),
        "pano_best_view_score_full": {
            "min": float(np.min(pano_best_score)),
            "max": float(np.max(pano_best_score)),
            "mean": float(np.mean(pano_best_score)),
            "std": float(np.std(pano_best_score)),
            "q95": float(np.quantile(pano_best_score, 0.95)),
            "q98": float(np.quantile(pano_best_score, 0.98)),
            "q99": float(np.quantile(pano_best_score, 0.99)),
        }
    }

    out_json = out_dir / f"{bank_tag}_stats.json"
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    hist_png = out_dir / f"{bank_tag}_pano_bestview_hist.png"
    cdf_png = out_dir / f"{bank_tag}_pano_bestview_cdf.png"

    title = (
        f"Prompt bank={Path(args.prompt_file).name} | "
        f"view=max(prompt), pano=max(view)\n"
        f"tau=baseline {int(args.baseline_quantile*100)}th pct = {tau:.4f} | "
        f"selected={len(pano_out):,}/{PANO_N:,}"
    )
    plot_hist(pano_best_score, str(hist_png), bins=args.bins, title=title)
    plot_cdf(pano_best_score, str(cdf_png), title=title)

    print("\nDone.")
    print(f"- pano ranked CSV:    {pano_csv}")
    print(f"- view evidence CSV:  {view_csv}")
    print(f"- full matrix CSV:    {matrix_csv}")
    print(f"- stats JSON:         {out_json}")
    print(f"- hist PNG:           {hist_png}")
    print(f"- cdf PNG:            {cdf_png}")
    print(f"\nTau: {tau:.6f}")
    print(f"Selected panos: {len(pano_out):,} / {PANO_N:,} ({len(pano_out)/max(1,PANO_N)*100:.2f}%)")


if __name__ == "__main__":
    main()