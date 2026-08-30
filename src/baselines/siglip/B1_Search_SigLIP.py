# B1_Search_SigLIP.py  —  SigLIP SO400M/patch14-384 direct-query retrieval baseline
#
# Usage (PowerShell):
#   python D:\AAG\Milano_SVI\lang2img\0_B1_SigLIP\B1_Search_SigLIP.py `
#       --emb_mmap   "D:\AAG\Milano_SVI\lang2img\0_B1_SigLIP\emb_out\embeddings.f16.mmap" `
#       --shape_json "D:\AAG\Milano_SVI\lang2img\0_B1_SigLIP\emb_out\embeddings.shape.json" `
#       --meta_csv   "D:\AAG\Milano_SVI\lang2img\0_B1_SigLIP\emb_out\emb_meta.csv" `
#       --views_dir  "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4" `
#       --prompt_file "D:\AAG\Milano_SVI\lang2img\7_QueryTasks\prompt_banks\P1.txt" `
#       --baseline_n 3000 --baseline_quantile 0.99 --batch_size 65536 --amp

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
from transformers import AutoProcessor, AutoModel


MODEL_ID = "google/siglip-so400m-patch14-384"


# ── Utility helpers (identical to M1) ────────────────────────────────────────

def safe_name(s: str, max_len: int = 80) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:max_len] if len(s) > max_len else s


def detect_view_col(df: pd.DataFrame) -> str | None:
    candidates = ["view_path", "image_path", "path", "filepath", "file_path",
                  "filename", "file_name", "view_file", "view_name", "img_path"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def detect_yaw_col(df: pd.DataFrame) -> str | None:
    for c in ["yaw", "best_yaw", "heading", "angle"]:
        if c in df.columns:
            return c
    return None


def detect_lng_col(df: pd.DataFrame) -> str | None:
    for c in ["lng", "lon", "longitude"]:
        if c in df.columns:
            return c
    return None


def detect_lat_col(df: pd.DataFrame) -> str | None:
    for c in ["lat", "latitude"]:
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
            raise ValueError("JSON prompt file must be a list of strings or {'prompts': [...]}")
        prompts = [x.strip() for x in data if x.strip()]
    else:
        prompts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(prompts) < 1:
        raise ValueError("Need at least 1 prompt.")
    return prompts


def resolve_view_path(raw_path: str, views_dir: Path) -> str:
    """
    Resolve various messy view_path formats to absolute paths.
    Mirrors M1's resolve_view_path for full compatibility.
    """
    s = str(raw_path).strip().replace("/", "\\").strip('"').strip("'")
    if not s:
        return ""

    p = Path(s)
    if p.is_absolute():
        return str(p)

    m = re.search(r'([A-Za-z0-9_\-]+_\d{3}\.jpg)\s*$', s, flags=re.IGNORECASE)
    if m:
        return str(views_dir / m.group(1))

    fname = Path(s).name
    if fname and fname.lower().endswith(".jpg"):
        return str(views_dir / fname)

    marker = views_dir.name + "\\"
    if marker in s:
        idx = s.rfind(marker)
        tail_name = Path(s[idx + len(marker):]).name
        if tail_name:
            return str(views_dir / tail_name)

    return str(views_dir / s.lstrip(".\\"))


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


# ── SigLIP text encoder ───────────────────────────────────────────────────────

def encode_texts_siglip(
    prompts: list[str],
    model_id: str = MODEL_ID,
    device: str = "cuda",
    amp: bool = True,
) -> np.ndarray:
    """
    Encode text prompts with SigLIP and return L2-normalised float32 array (P, D).
    """
    _device = device if (torch.cuda.is_available() and device.startswith("cuda")) else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(_device)
    model.eval()

    inputs = processor(
        text=prompts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=64,
    )
    inputs = {k: v.to(_device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

    with torch.no_grad():
        if _device.startswith("cuda"):
            with torch.amp.autocast("cuda", enabled=amp):
                z = model.get_text_features(**inputs)
        else:
            z = model.get_text_features(**inputs)
        z = z / (z.norm(dim=-1, keepdim=True) + 1e-9)

    return z.detach().cpu().numpy().astype(np.float32)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="SigLIP direct-query retrieval baseline (B1).")
    ap.add_argument("--emb_mmap",           required=True, help="emb_out/embeddings.f16.mmap")
    ap.add_argument("--shape_json",         required=True, help="emb_out/embeddings.shape.json")
    ap.add_argument("--meta_csv",           required=True, help="emb_out/emb_meta.csv")
    ap.add_argument("--views_dir",          required=True, help="Folder with cropped view JPGs")
    ap.add_argument("--prompt_file",        required=True, help="JSON or TXT prompt bank file")
    ap.add_argument("--model_id",           default=MODEL_ID)
    ap.add_argument("--baseline_n",         type=int,   default=3000)
    ap.add_argument("--baseline_quantile",  type=float, default=0.99)
    ap.add_argument("--seed",               type=int,   default=42)
    ap.add_argument("--batch_size",         type=int,   default=65536,
                    help="Views per cosine-similarity batch (CPU/GPU vector ops)")
    ap.add_argument("--device",             default="cuda")
    ap.add_argument("--amp",                action="store_true")
    ap.add_argument("--bins",               type=int,   default=80)
    ap.add_argument("--out_dir",            default="B1_Output")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load embeddings ───────────────────────────────────────────────────────
    shape = json.loads(Path(args.shape_json).read_text(encoding="utf-8"))
    N = int(shape["N"])
    D = int(shape["D"])

    emb = np.memmap(args.emb_mmap, dtype=np.float16, mode="r", shape=(N, D))

    meta = pd.read_csv(args.meta_csv)
    if len(meta) != N:
        print(f"[WARN] meta rows ({len(meta)}) != embeddings N ({N}). Ensure alignment.")
    if "pano_id" not in meta.columns:
        raise ValueError("meta_csv must contain column 'pano_id'.")

    view_col = detect_view_col(meta)
    yaw_col  = detect_yaw_col(meta)
    lng_col  = detect_lng_col(meta)
    lat_col  = detect_lat_col(meta)

    views_dir = Path(args.views_dir)

    if view_col is None:
        print("[WARN] No view path column found in emb_meta.csv. best_view_path will be empty.")
        meta["_view_fullpath"] = ""
    else:
        meta["_view_fullpath"] = (
            meta[view_col].astype(str).apply(lambda x: resolve_view_path(x, views_dir))
        )

    pano_ids              = meta["pano_id"].astype(str).to_numpy()
    pano_codes, unique_panos = pd.factorize(pano_ids, sort=False)
    PANO_N                = len(unique_panos)

    # ── Encode query text ─────────────────────────────────────────────────────
    prompts  = load_prompts(args.prompt_file)
    tag      = safe_name("_".join(prompts[:2]))
    print(f"Loaded {len(prompts)} prompt(s) from {args.prompt_file}")

    device = args.device if (torch.cuda.is_available() and args.device.startswith("cuda")) else "cpu"
    print(f"Encoding text with SigLIP ({args.model_id}) on {device} …")
    text_emb = encode_texts_siglip(prompts, model_id=args.model_id, device=device, amp=args.amp)
    P = text_emb.shape[0]
    print(f"Text embeddings: P={P}, D={text_emb.shape[1]}  |  image D={D}")

    if text_emb.shape[1] != D:
        raise ValueError(
            f"Dimension mismatch: text encoder gives D={text_emb.shape[1]}, "
            f"but image mmap has D={D}. Make sure embeddings were built with the same model."
        )

    print(f"Total views: {N:,}  |  Total panos: {PANO_N:,}")

    # ── Per-prompt cosine similarity → pano max ───────────────────────────────
    pano_prompt_scores        = np.full((PANO_N, P), -1e9, dtype=np.float32)
    pano_prompt_best_view_idx = np.full((PANO_N, P), -1,   dtype=np.int64)

    for j in range(P):
        print(f"\nScoring prompt {j+1}/{P}: {prompts[j]}")
        t = torch.from_numpy(text_emb[j]).to(device)
        t = t / (torch.linalg.norm(t) + 1e-9)

        pano_max      = np.full(PANO_N, -1e9, dtype=np.float32)
        pano_best_idx = np.full(PANO_N, -1,   dtype=np.int64)

        for start in range(0, N, args.batch_size):
            end = min(N, start + args.batch_size)

            x    = np.array(emb[start:end], dtype=np.float16, copy=True)
            xt   = None
            s    = None
            s_np = None

            try:
                xt = torch.from_numpy(x).to(device).to(torch.float32)
                xt = xt / (torch.linalg.norm(xt, dim=1, keepdim=True) + 1e-9)

                with torch.no_grad():
                    if device.startswith("cuda"):
                        with torch.amp.autocast("cuda", enabled=args.amp):
                            s = (xt @ t).to(torch.float32)
                    else:
                        s = (xt @ t).to(torch.float32)

                s_np          = s.detach().cpu().numpy()
                codes_batch   = pano_codes[start:end]
                row_idx_batch = np.arange(start, end, dtype=np.int64)

                for local_i, pano_code in enumerate(codes_batch):
                    score      = s_np[local_i]
                    global_row = row_idx_batch[local_i]
                    if score > pano_max[pano_code]:
                        pano_max[pano_code]      = score
                        pano_best_idx[pano_code] = global_row

            finally:
                if xt   is not None: del xt
                if s    is not None: del s
                if s_np is not None: del s_np
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()

        pano_prompt_scores[:, j]        = pano_max
        pano_prompt_best_view_idx[:, j] = pano_best_idx

    # ── Aggregate across prompts (Top-2 mean) ─────────────────────────────────
    if P == 1:
        top2_idx        = np.zeros((PANO_N, 2), dtype=np.int64)
        top2_scores     = np.zeros((PANO_N, 2), dtype=np.float32)
        top2_scores[:, 0] = pano_prompt_scores[:, 0]
        top2_scores[:, 1] = pano_prompt_scores[:, 0]
        agg_score         = pano_prompt_scores[:, 0].astype(np.float32)
        aggregation_name  = "single prompt; pano_score(prompt)=max over views"
    else:
        top2_idx    = np.argpartition(pano_prompt_scores, kth=-2, axis=1)[:, -2:]
        top2_scores = np.take_along_axis(pano_prompt_scores, top2_idx, axis=1)
        order       = np.argsort(-top2_scores, axis=1)
        top2_idx    = np.take_along_axis(top2_idx,    order, axis=1)
        top2_scores = np.take_along_axis(top2_scores, order, axis=1)
        agg_score   = top2_scores.mean(axis=1).astype(np.float32)
        aggregation_name = "Top-2 mean over prompts; pano_score(prompt)=max over views"

    # ── Threshold: tau from random-pano baseline ──────────────────────────────
    rng          = np.random.default_rng(args.seed)
    baseline_n   = min(args.baseline_n, PANO_N)
    baseline_sel = rng.choice(PANO_N, size=baseline_n, replace=False)
    tau          = float(np.quantile(agg_score[baseline_sel], float(args.baseline_quantile)))

    keep_mask = agg_score >= tau
    keep_codes = np.where(keep_mask)[0]

    # ── Build result rows ─────────────────────────────────────────────────────
    best_prompt_idx        = top2_idx[:, 0]
    representative_view_idx = pano_prompt_best_view_idx[np.arange(PANO_N), best_prompt_idx]

    best_yaw_list      = []
    lng_list           = []
    lat_list           = []
    best_view_path_list = []

    for pano_code in keep_codes:
        row_idx = representative_view_idx[pano_code]
        if row_idx < 0:
            best_yaw_list.append(np.nan)
            lng_list.append(np.nan)
            lat_list.append(np.nan)
            best_view_path_list.append("")
            continue

        row = meta.iloc[row_idx]
        best_yaw_list.append(
            row[yaw_col] if (yaw_col and yaw_col in meta.columns) else np.nan
        )
        lng_list.append(
            row[lng_col] if (lng_col and lng_col in meta.columns) else np.nan
        )
        lat_list.append(
            row[lat_col] if (lat_col and lat_col in meta.columns) else np.nan
        )
        best_view_path_list.append(
            row["_view_fullpath"] if "_view_fullpath" in row else ""
        )

    out = pd.DataFrame({
        "pano_id":            unique_panos[keep_codes].astype(str),
        "best_yaw":           best_yaw_list,
        "lng":                lng_list,
        "lat":                lat_list,
        "best_view_path":     best_view_path_list,
        "score_bank_top2mean": agg_score[keep_codes],
        "prompt_best":        [prompts[i] for i in top2_idx[keep_codes, 0]],
        "prompt_second":      [prompts[i] for i in top2_idx[keep_codes, 1]],
        "score_best":         top2_scores[keep_codes, 0],
        "score_second":       top2_scores[keep_codes, 1],
    }).sort_values("score_bank_top2mean", ascending=False).reset_index(drop=True)

    out.insert(0, "rank", np.arange(1, len(out) + 1))

    # ── Save outputs ──────────────────────────────────────────────────────────
    bank_tag = safe_name(Path(args.prompt_file).stem)
    out_csv  = out_dir / f"{bank_tag}_candidates_baseline_q{int(args.baseline_quantile*100)}_top2mean.csv"
    out.to_csv(out_csv, index=False, encoding="utf-8")

    stats = {
        "model_id":            args.model_id,
        "prompt_file":         str(args.prompt_file),
        "num_prompts":         int(P),
        "aggregation":         aggregation_name,
        "embeddings":          {"N_views": int(N), "D": int(D), "dtype": "float16 mmap"},
        "pano_count":          int(PANO_N),
        "baseline_n":          int(baseline_n),
        "baseline_quantile":   float(args.baseline_quantile),
        "tau":                 tau,
        "selected_panos":      int(len(out)),
        "selected_ratio":      float(len(out) / max(1, PANO_N)),
        "agg_score_full": {
            "min":  float(np.min(agg_score)),
            "max":  float(np.max(agg_score)),
            "mean": float(np.mean(agg_score)),
            "std":  float(np.std(agg_score)),
            "q95":  float(np.quantile(agg_score, 0.95)),
            "q98":  float(np.quantile(agg_score, 0.98)),
            "q99":  float(np.quantile(agg_score, 0.99)),
        },
    }
    out_json = out_dir / f"{bank_tag}_stats.json"
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    hist_png = out_dir / f"{bank_tag}_hist.png"
    cdf_png  = out_dir / f"{bank_tag}_cdf.png"
    title    = (
        f"SigLIP SO400M | Prompt bank={Path(args.prompt_file).name} | agg=Top-2 mean\n"
        f"tau=baseline {int(args.baseline_quantile*100)}th pct = {tau:.4f} | "
        f"selected={len(out):,}/{PANO_N:,}"
    )
    plot_hist(agg_score, str(hist_png), bins=args.bins, title=title)
    plot_cdf(agg_score,  str(cdf_png),  title=title)

    print("\nDone.")
    print(f"  candidates CSV : {out_csv}")
    print(f"  stats JSON     : {out_json}")
    print(f"  hist PNG       : {hist_png}")
    print(f"  CDF PNG        : {cdf_png}")
    print(f"\n  Tau            : {tau:.6f}")
    print(f"  Selected panos : {len(out):,} / {PANO_N:,} "
          f"({len(out) / max(1, PANO_N) * 100:.2f}%)")


if __name__ == "__main__":
    main()
