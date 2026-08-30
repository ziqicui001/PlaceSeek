# retrieve_candidates_pctl.py
# Percentile-based candidate set retrieval for a physical-object query.
# Baseline: random sample of panos -> percentile threshold tau
# Retrieve: all panos with score >= tau (pano score = max over 8 views)
# 运行命令： python retrieve_candidates_pctl.py --index "emb_out/faiss_flatip.index" --meta  "emb_out/emb_meta.csv" --query "a street with benches" --top_views -1 --percent 0.05 --baseline_n 3000 --amp
# 这个的筛选逻辑是不管任何query都取前百分之五，30000*5%=1500

import os
# Workaround for Windows OpenMP runtime conflicts (faiss/numpy/torch)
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
import faiss


def safe_name(s: str, max_len: int = 80) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] if len(s) > max_len else s


def load_meta(meta_path: str) -> pd.DataFrame:
    if meta_path.lower().endswith(".parquet"):
        return pd.read_parquet(meta_path)
    return pd.read_csv(meta_path)


def encode_text_vitl14(query: str, device: str = "cuda", amp: bool = True) -> np.ndarray:
    device = device if (torch.cuda.is_available() and device.startswith("cuda")) else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()

    tokens = tokenizer([query]).to(device)
    with torch.no_grad():
        # New autocast API
        if device.startswith("cuda"):
            with torch.amp.autocast("cuda", enabled=amp):
                z = model.encode_text(tokens)
        else:
            z = model.encode_text(tokens)

        z = z / (z.norm(dim=-1, keepdim=True) + 1e-9)

    return z.detach().cpu().numpy().astype(np.float32)  # (1, D)


def pano_max_pool(meta: pd.DataFrame, idxs: np.ndarray, scores: np.ndarray, pano_col: str) -> pd.DataFrame:
    view_hits = meta.iloc[idxs].copy()
    view_hits["view_score"] = scores.astype(np.float32)

    # keep best view per pano
    pano_hits = (
        view_hits.sort_values("view_score", ascending=False)
        .groupby(pano_col, as_index=False)
        .first()
        .sort_values("view_score", ascending=False)
    )
    return pano_hits


def plot_hist(scores: np.ndarray, out_png: str, bins: int, title: str):
    plt.figure()
    plt.hist(scores, bins=bins)
    plt.title(title)
    plt.xlabel("pano score (max over 8 views)")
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
    plt.xlabel("pano score (max over 8 views)")
    plt.ylabel("CDF")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="FAISS index path, e.g. emb_out/faiss_flatip.index")
    ap.add_argument("--meta", required=True, help="emb_out/emb_meta.csv (aligned with embeddings)")
    ap.add_argument("--query", required=True, help='e.g. "a street with benches"')

    ap.add_argument("--pano_col", default="pano_id")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--top_views", type=int, default=-1,
                    help="How many views to retrieve from FAISS. -1 = ALL views (exact full distribution).")
    ap.add_argument("--percent", type=float, default=0.05, help="Top X%% to keep (0.05 = 5%%).")

    ap.add_argument("--out_dir", default="cand_out")
    ap.add_argument("--bins", type=int, default=80)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = safe_name(args.query)

    # Load index & meta
    index = faiss.read_index(args.index)
    meta = load_meta(args.meta)
    if args.pano_col not in meta.columns:
        raise ValueError(f"meta missing column '{args.pano_col}'. columns={list(meta.columns)}")

    if index.ntotal != len(meta):
        print(f"[WARN] index.ntotal ({index.ntotal}) != len(meta) ({len(meta)}). Ensure alignment.")

    # Encode query
    q = encode_text_vitl14(args.query, device=args.device, amp=args.amp)

    # Retrieve views
    if args.top_views == -1:
        k = int(index.ntotal)
    else:
        k = min(int(args.top_views), int(index.ntotal))

    print(f"Searching FAISS: k_views={k:,} / {index.ntotal:,}")
    D, I = index.search(q, k)
    scores = D[0]
    idxs = I[0]

    # Aggregate to pano-level
    pano_hits = pano_max_pool(meta, idxs, scores, pano_col=args.pano_col)
    pano_scores = pano_hits["view_score"].to_numpy()
    n_panos = len(pano_hits)
    print(f"Unique panos in retrieved views: {n_panos:,}")

    # Percentile threshold tau from FULL distribution
    q_level = 1.0 - float(args.percent)
    tau = float(np.quantile(pano_scores, q_level))

    # Retrieve set
    selected = pano_hits[pano_hits["view_score"] >= tau].copy()
    selected = selected.sort_values("view_score", ascending=False)

    # Save outputs
    out_csv = out_dir / f"{tag}_candidates_top{int(args.percent*100)}pct.csv"
    selected.to_csv(out_csv, index=False, encoding="utf-8")

    stats = {
        "query": args.query,
        "percent": args.percent,
        "baseline_n": baseline_n,
        "seed": args.seed,
        "tau_from_baseline_quantile": q_level,
        "tau": tau,
        "index_ntotal_views": int(index.ntotal),
        "meta_rows": int(len(meta)),
        "unique_panos_scored": int(n_panos),
        "selected_panos": int(len(selected)),
        "selected_ratio_over_scored": float(len(selected) / max(1, n_panos)),
        "pano_score_min": float(np.min(pano_scores)),
        "pano_score_max": float(np.max(pano_scores)),
        "pano_score_mean": float(np.mean(pano_scores)),
        "pano_score_std": float(np.std(pano_scores)),
        "pano_score_q95_full": float(np.quantile(pano_scores, 0.95)),
        "pano_score_q98_full": float(np.quantile(pano_scores, 0.98)),
        "pano_score_q99_full": float(np.quantile(pano_scores, 0.99)),
    }
    out_json = out_dir / f"{tag}_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Plots (full distribution + threshold line)
    hist_png = out_dir / f"{tag}_hist.png"
    cdf_png = out_dir / f"{tag}_cdf.png"
    title = f"Query: {args.query}\n(pano=max over 8 views; views used={k:,}; tau={tau:.4f}; top {int(args.percent*100)}%)"
    plot_hist(pano_scores, str(hist_png), bins=args.bins, title=title)
    plot_cdf(pano_scores, str(cdf_png), title=title)

    print("\nDone.")
    print(f"- candidates CSV: {out_csv}")
    print(f"- stats JSON:     {out_json}")
    print(f"- hist PNG:       {hist_png}")
    print(f"- CDF PNG:        {cdf_png}")
    print(f"\nThreshold tau (from baseline {baseline_n} panos @ quantile {q_level:.2f}): {tau:.6f}")
    print(f"Selected panos: {len(selected):,} / {n_panos:,} (~{len(selected)/max(1,n_panos)*100:.2f}%)")


if __name__ == "__main__":
    main()