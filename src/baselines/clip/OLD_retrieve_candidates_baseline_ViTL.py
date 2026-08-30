#用ViT/L + 用户原始输入跑baseline
# python retrieve_candidates_baseline_ViTL.py --emb_mmap "D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\emb_out_4_L/embeddings.f16.mmap" --shape_json "D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\emb_out_4_L/embeddings.shape.json" --meta_csv "D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\emb_out_4_L/emb_meta.csv" --views_dir "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4" --prompt_file "bench_prompts.txt" --baseline_n 3000 --baseline_quantile 0.99 --batch_size 65536 --amp


import os
# Windows OpenMP runtime conflict workaround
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
    # Try common column names in your emb_meta.csv
    candidates = ["view_path", "image_path", "path", "filepath", "file_path",
                  "filename", "file_name", "view_file", "view_name", "img_path"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_prompts(prompt_file: str) -> list[str]:
    p = Path(prompt_file)
    if p.suffix.lower() in [".json"]:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "prompts" in data:
            data = data["prompts"]
        if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
            raise ValueError("JSON prompt file must be a list of strings or {'prompts': [...]} ")
        prompts = [x.strip() for x in data if x.strip()]
    else:
        # txt: one prompt per line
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
    plt.xlabel("aggregated pano score (Top-2 mean over prompts)")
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
    plt.xlabel("aggregated pano score (Top-2 mean over prompts)")
    plt.ylabel("CDF")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mmap", required=True, help="emb_out/embeddings.f16.mmap")
    ap.add_argument("--shape_json", required=True, help="emb_out/embeddings.shape.json")
    ap.add_argument("--meta_csv", required=True, help="emb_out/emb_meta.csv")
    ap.add_argument("--views_dir", required=True, help='folder containing cropped views, e.g. "views_8"')

    ap.add_argument("--prompt_file", required=True, help="JSON or TXT prompt bank file")
    ap.add_argument("--baseline_n", type=int, default=3000, help="baseline pano count for tau")
    ap.add_argument("--baseline_quantile", type=float, default=0.99, help="e.g. 0.99")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--batch_size", type=int, default=65536, help="views per batch for dot product")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--bins", type=int, default=80)
    ap.add_argument("--out_dir", default="cand_out_ViTL")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load shape
    shape = json.loads(Path(args.shape_json).read_text(encoding="utf-8"))
    N = int(shape["N"])
    D = int(shape["D"])

    # Load embeddings memmap
    emb = np.memmap(args.emb_mmap, dtype=np.float16, mode="r", shape=(N, D))

    # Load meta
    meta = pd.read_csv(args.meta_csv)
    if len(meta) != N:
        print(f"[WARN] meta rows ({len(meta)}) != embeddings N ({N}). Ensure alignment.")
    if "pano_id" not in meta.columns:
        raise ValueError("meta_csv must contain column 'pano_id'.")

    view_col = detect_view_col(meta)
    # If meta has no view path column, we can still output pano_id only (and you can expand to 8 views later)
    if view_col is None:
        print("[WARN] No view path column found in emb_meta.csv. Output CSV will not include view file names.")
    else:
        # Make an absolute/relative view path column for convenience
        views_dir = Path(args.views_dir)
        # meta[view_col] could already include folder; if not, join with views_dir
        meta["_view_fullpath"] = meta[view_col].astype(str).apply(lambda x: str(views_dir / x) if not Path(x).is_absolute() else x)

    # Factorize pano_id -> integer codes for fast aggregation
    pano_ids = meta["pano_id"].astype(str).to_numpy()
    pano_codes, unique_panos = pd.factorize(pano_ids, sort=False)
    PANO_N = len(unique_panos)

    # Load prompts
    prompts = load_prompts(args.prompt_file)
    tag = safe_name("_".join(prompts[:2]))  # just for filenames
    print(f"Loaded {len(prompts)} prompts from {args.prompt_file}")

    # Encode prompts
    device = args.device if (torch.cuda.is_available() and args.device.startswith("cuda")) else "cpu"
    text_emb = encode_texts_vitl14(prompts, device=device, amp=args.amp)  # (P, D)
    P = text_emb.shape[0]
    print(f"Text embeddings: P={P}, D={text_emb.shape[1]} on device={device}")

    # Compute pano_score per prompt: max over views (for each pano)
    pano_prompt_scores = np.full((PANO_N, P), -1e9, dtype=np.float32)

    # We'll do prompt loop to keep GPU memory low
    # (Alternative: do all prompts in one matmul block, but can be larger VRAM.)
    for j in range(P):
        print(f"\nScoring prompt {j+1}/{P}: {prompts[j]}")
        t = torch.from_numpy(text_emb[j]).to(device)  # (D,)
        t = t / (torch.linalg.norm(t) + 1e-9)

        # Per-pano max for this prompt
        pano_max = np.full(PANO_N, -1e9, dtype=np.float32)

        for start in range(0, N, args.batch_size):
            end = min(N, start + args.batch_size)

            # IMPORTANT: emb is a read-only memmap; slices are often non-writable.
            # torch.from_numpy(non_writable) can lead to undefined behavior.
            # Make a writable copy for safety.
            x = np.array(emb[start:end], dtype=np.float16, copy=True)

            xt = None
            s = None
            s_np = None
            try:
                xt = torch.from_numpy(x).to(device)
                xt = xt.to(torch.float32)
                xt = xt / (torch.linalg.norm(xt, dim=1, keepdim=True) + 1e-9)

                with torch.no_grad():
                    if device.startswith("cuda"):
                        with torch.amp.autocast("cuda", enabled=args.amp):
                            s = (xt @ t).to(torch.float32)
                    else:
                        s = (xt @ t).to(torch.float32)

                s_np = s.detach().cpu().numpy()

                # pano-level max pooling (numpy in-place)
                codes_batch = pano_codes[start:end]
                np.maximum.at(pano_max, codes_batch, s_np)

            finally:
                # Free GPU tensors safely even if something failed mid-way
                if xt is not None:
                    del xt
                if s is not None:
                    del s
                if s_np is not None:
                    del s_np
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()

        pano_prompt_scores[:, j] = pano_max

    # Aggregate across prompts
    if P == 1:
        # Single-prompt baseline: use the only prompt score directly
        top2_idx = np.zeros((PANO_N, 2), dtype=np.int64)
        top2_scores = np.zeros((PANO_N, 2), dtype=np.float32)

        top2_idx[:, 0] = 0
        top2_scores[:, 0] = pano_prompt_scores[:, 0]

        # second prompt does not exist; duplicate first for convenience
        top2_idx[:, 1] = 0
        top2_scores[:, 1] = pano_prompt_scores[:, 0]

        agg_score = pano_prompt_scores[:, 0].astype(np.float32)
        aggregation_name = "single prompt; pano_score(prompt)=max over views"
    else:
        # Multi-prompt: Top-2 mean over prompts
        top2_idx = np.argpartition(pano_prompt_scores, kth=-2, axis=1)[:, -2:]  # (PANO_N, 2)
        top2_scores = np.take_along_axis(pano_prompt_scores, top2_idx, axis=1)  # (PANO_N, 2)

        # Order them (descending) so prompt1 is best
        order = np.argsort(-top2_scores, axis=1)
        top2_idx = np.take_along_axis(top2_idx, order, axis=1)
        top2_scores = np.take_along_axis(top2_scores, order, axis=1)

        agg_score = top2_scores.mean(axis=1).astype(np.float32)
        aggregation_name = "Top-2 mean over prompts; pano_score(prompt)=max over views"

    # Baseline threshold tau from baseline panos on agg_score
    rng = np.random.default_rng(args.seed)
    baseline_n = min(args.baseline_n, PANO_N)
    baseline_sel = rng.choice(PANO_N, size=baseline_n, replace=False)
    baseline_scores = agg_score[baseline_sel]
    tau = float(np.quantile(baseline_scores, float(args.baseline_quantile)))

    # Select candidates (variable size)
    keep_mask = agg_score >= tau
    keep_codes = np.where(keep_mask)[0]

    # Build output DataFrame
    out = pd.DataFrame({
        "pano_id": unique_panos[keep_codes].astype(str),
        "score_bank_top2mean": agg_score[keep_codes],
        "prompt_best": [prompts[i] for i in top2_idx[keep_codes, 0]],
        "prompt_second": [prompts[i] for i in top2_idx[keep_codes, 1]],
        "score_best": top2_scores[keep_codes, 0],
        "score_second": top2_scores[keep_codes, 1],
    }).sort_values("score_bank_top2mean", ascending=False)

    # Optional: attach a representative view path (highest-view-score evidence is not tracked here)
    # We leave view selection to the next stage: you can run DINO on all 8 views for selected panos.
    # If you want, you can join later using view_metadata naming pattern.

    # Save outputs
    bank_tag = safe_name(Path(args.prompt_file).stem)
    out_csv = out_dir / f"{bank_tag}_candidates_baseline_q{int(args.baseline_quantile*100)}_top2mean.csv"
    out.to_csv(out_csv, index=False, encoding="utf-8")

    stats = {
        "prompt_file": str(args.prompt_file),
        "num_prompts": int(P),
        "aggregation": aggregation_name,
        "embeddings": {"N_views": int(N), "D": int(D), "dtype": "float16 mmap"},
        "pano_count": int(PANO_N),
        "baseline_n": int(baseline_n),
        "baseline_quantile": float(args.baseline_quantile),
        "tau": tau,
        "selected_panos": int(len(out)),
        "selected_ratio": float(len(out) / max(1, PANO_N)),
        "agg_score_full": {
            "min": float(np.min(agg_score)),
            "max": float(np.max(agg_score)),
            "mean": float(np.mean(agg_score)),
            "std": float(np.std(agg_score)),
            "q95": float(np.quantile(agg_score, 0.95)),
            "q98": float(np.quantile(agg_score, 0.98)),
            "q99": float(np.quantile(agg_score, 0.99)),
        }
    }
    out_json = out_dir / f"{bank_tag}_stats.json"
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Plots of aggregated pano score distribution
    hist_png = out_dir / f"{bank_tag}_hist.png"
    cdf_png = out_dir / f"{bank_tag}_cdf.png"
    title = (f"Prompt bank={Path(args.prompt_file).name} | agg=Top-2 mean\n"
             f"tau=baseline {int(args.baseline_quantile*100)}th pct = {tau:.4f} | "
             f"selected={len(out):,}/{PANO_N:,}")
    plot_hist(agg_score, str(hist_png), bins=args.bins, title=title)
    plot_cdf(agg_score, str(cdf_png), title=title)

    print("\nDone.")
    print(f"- candidates CSV: {out_csv}")
    print(f"- stats JSON:     {out_json}")
    print(f"- hist PNG:       {hist_png}")
    print(f"- CDF PNG:        {cdf_png}")
    print(f"\nTau: {tau:.6f}")
    print(f"Selected panos: {len(out):,} / {PANO_N:,} ({len(out)/max(1,PANO_N)*100:.2f}%)")


if __name__ == "__main__":
    main()