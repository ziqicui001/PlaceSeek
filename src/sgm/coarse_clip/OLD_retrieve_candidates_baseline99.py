# retrieve_candidates_baseline99.py
# Candidate set retrieval using baseline-calibrated threshold:
# tau = 99th percentile of baseline pano scores (baseline panos sampled randomly)
# pano score = max(view_score) over the 8 views of a pano (implemented via grouping best view in meta hits)
#
# Outputs:
# - candidates CSV: panos with score >= tau (size varies by query)
# - stats JSON: tau, counts, distribution summaries
# - hist & CDF plots (with tau marked)
# 运行命令：python retrieve_candidates_baseline99.py --index "emb_out/faiss_flatip.index" --meta  "emb_out/emb_meta.csv" --query "a street with benches" --top_views -1 --baseline_n 3000 --baseline_quantile 0.99 --amp
# 这个的筛选逻辑是先用3000采样找到前百分之1的阈值，用这个阈值从整个30000个pano中筛选

import os
# Windows OpenMP runtime conflict workaround (faiss/numpy/torch often clash)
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
    """Return L2-normalized text embedding (1, D) float32."""
    device = device if (torch.cuda.is_available() and device.startswith("cuda")) else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model.eval()

    tokens = tokenizer([query]).to(device)
    with torch.no_grad():
        if device.startswith("cuda"):
            with torch.amp.autocast("cuda", enabled=amp):
                z = model.encode_text(tokens)
        else:
            z = model.encode_text(tokens)

        z = z / (z.norm(dim=-1, keepdim=True) + 1e-9)

    return z.detach().cpu().numpy().astype(np.float32)


def pano_max_pool(meta: pd.DataFrame, idxs: np.ndarray, scores: np.ndarray, pano_col: str) -> pd.DataFrame:
    """Given view hits (idxs+scores), group by pano_id and keep the best view (max score)."""
    view_hits = meta.iloc[idxs].copy()
    view_hits["view_score"] = scores.astype(np.float32)

    # sort desc, groupby first => max score per pano (and keeps best-view row as evidence)
    pano_hits = (
        view_hits.sort_values("view_score", ascending=False)
        .groupby(pano_col, as_index=False)
        .first()
        .sort_values("view_score", ascending=False)
    )
    return pano_hits


def plot_hist(scores: np.ndarray, tau: float, out_png: str, bins: int, title: str):
    plt.figure()
    plt.hist(scores, bins=bins)
    plt.axvline(tau)  # threshold line
    plt.title(title)
    plt.xlabel("pano score (max over 8 views)")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_cdf(scores: np.ndarray, tau: float, out_png: str, title: str):
    s = np.sort(scores)
    y = np.arange(1, len(s) + 1) / len(s)
    plt.figure()
    plt.plot(s, y)
    plt.axvline(tau)
    plt.title(title)
    plt.xlabel("pano score (max over 8 views)")
    plt.ylabel("CDF")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="FAISS index path, e.g. emb_out/faiss_flatip.index")
    ap.add_argument("--meta", required=True, help="emb_out/emb_meta.csv (aligned with index)")
    ap.add_argument("--query", required=True, help='e.g. "a street with benches"')
    ap.add_argument("--pano_col", default="pano_id", help="column name of pano id in meta")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--top_views", type=int, default=-1,
                    help="How many views to retrieve from FAISS. -1 = ALL views (exact).")
    ap.add_argument("--baseline_n", type=int, default=3000, help="How many panos to sample for baseline.")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--baseline_quantile", type=float, default=0.99,
                    help="Quantile on baseline scores for tau. Use 0.99 for 99th percentile.")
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

    # Aggregate to pano-level (max pooling)
    pano_hits = pano_max_pool(meta, idxs, scores, pano_col=args.pano_col)
    pano_scores = pano_hits["view_score"].to_numpy()
    n_panos = len(pano_hits)
    print(f"Unique panos scored: {n_panos:,}")

    # Baseline sampling on pano_scores (random panos)
    rng = np.random.default_rng(args.seed)
    baseline_n = min(args.baseline_n, n_panos)
    baseline_idx = rng.choice(n_panos, size=baseline_n, replace=False)
    baseline_scores = pano_scores[baseline_idx]

    # Threshold tau = baseline 99th percentile (or other quantile)
    qlvl = float(args.baseline_quantile)
    tau = float(np.quantile(baseline_scores, qlvl))

    # Retrieve set: all panos with score >= tau
    selected = pano_hits[pano_hits["view_score"] >= tau].copy()
    selected = selected.sort_values("view_score", ascending=False)

    # Save candidates
    out_csv = out_dir / f"{tag}_candidates_baseline_q{int(qlvl*100)}.csv"
    selected.to_csv(out_csv, index=False, encoding="utf-8")

    # Save stats
    stats = {
        "query": args.query,
        "pano_score_definition": "max over views (best-view evidence row kept)",
        "index_ntotal_views": int(index.ntotal),
        "meta_rows": int(len(meta)),
        "views_used_in_search": int(k),
        "unique_panos_scored": int(n_panos),

        "baseline_n": int(baseline_n),
        "baseline_seed": int(args.seed),
        "baseline_quantile": qlvl,
        "tau": tau,

        "selected_panos": int(len(selected)),
        "selected_ratio_over_scored": float(len(selected) / max(1, n_panos)),

        # some distribution summaries (full)
        "full_min": float(np.min(pano_scores)),
        "full_max": float(np.max(pano_scores)),
        "full_mean": float(np.mean(pano_scores)),
        "full_std": float(np.std(pano_scores)),
        "full_q95": float(np.quantile(pano_scores, 0.95)),
        "full_q98": float(np.quantile(pano_scores, 0.98)),
        "full_q99": float(np.quantile(pano_scores, 0.99)),

        # baseline summaries
        "baseline_min": float(np.min(baseline_scores)),
        "baseline_max": float(np.max(baseline_scores)),
        "baseline_mean": float(np.mean(baseline_scores)),
        "baseline_std": float(np.std(baseline_scores)),
        "baseline_q95": float(np.quantile(baseline_scores, 0.95)),
        "baseline_q99": float(np.quantile(baseline_scores, 0.99)),
    }

    out_json = out_dir / f"{tag}_stats_baseline_q{int(qlvl*100)}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Plots (full distribution, with tau line)
    hist_png = out_dir / f"{tag}_hist_baseline_q{int(qlvl*100)}.png"
    cdf_png = out_dir / f"{tag}_cdf_baseline_q{int(qlvl*100)}.png"
    title = (f"Query: {args.query}\n"
             f"pano=max over 8 views; tau=baseline {int(qlvl*100)}th pct = {tau:.4f}; "
             f"selected={len(selected):,}/{n_panos:,}")
    plot_hist(pano_scores, tau, str(hist_png), bins=args.bins, title=title)
    plot_cdf(pano_scores, tau, str(cdf_png), title=title)

    print("\nDone.")
    print(f"- candidates CSV: {out_csv}")
    print(f"- stats JSON:     {out_json}")
    print(f"- hist PNG:       {hist_png}")
    print(f"- CDF PNG:        {cdf_png}")
    print(f"\nTau (baseline {baseline_n} panos @ {int(qlvl*100)}th pct): {tau:.6f}")
    print(f"Selected panos: {len(selected):,} (~{len(selected)/max(1,n_panos)*100:.2f}% of scored panos)")


if __name__ == "__main__":
    main()