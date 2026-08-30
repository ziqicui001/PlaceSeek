# embed_siglip.py  —  Encode all street-view images with SigLIP SO400M/patch14-384
#
# Usage (PowerShell from repo root):
#   python 0_B1_SigLIP\embed_siglip.py `
#       --view_meta  "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4\view_metadata.csv" `
#       --out_dir    "D:\AAG\Milano_SVI\lang2img\0_B1_SigLIP\emb_out" `
#       --batch_size 32 `
#       --num_workers 4 `
#       --pin_memory `
#       --amp
#
# Resume a partial run:
#   python 0_B1_SigLIP\embed_siglip.py ... --resume
#
# Outputs (same layout as M1/M2 emb_out):
#   emb_out/
#     embeddings.f16.mmap      float16 row-major (N, D)
#     embeddings.shape.json    {"N": ..., "D": ..., "dtype": "float16"}
#     emb_meta.parquet / .csv  aligned metadata (same row order as mmap)
#     progress.jsonl           {"start": ..., "end": ...} per batch

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from transformers import AutoProcessor, AutoModel


MODEL_ID = "google/siglip-so400m-patch14-384"


class SigLIPViewDataset(Dataset):
    """Load perspective-view JPGs and return pixel_values tensors via the SigLIP processor."""

    def __init__(self, df: pd.DataFrame, path_col: str, processor):
        self.df = df.reset_index(drop=True)
        self.path_col = path_col
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        p = self.df.loc[idx, self.path_col]
        img = Image.open(p).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        # squeeze batch dim → (C, H, W)
        pixel_values = inputs["pixel_values"].squeeze(0)
        return pixel_values, idx


def save_shape_json(path: str, n: int, d: int, dtype: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"N": n, "D": d, "dtype": dtype}, f, ensure_ascii=False, indent=2)


def try_save_parquet(df: pd.DataFrame, out_path: str) -> bool:
    try:
        df.to_parquet(out_path, index=False)
        return True
    except Exception as e:
        print(f"[WARN] Failed to save parquet ({e}). Will save CSV instead.")
        return False


def main():
    ap = argparse.ArgumentParser(description="Build SigLIP image embeddings memmap.")
    ap.add_argument("--view_meta",   required=True, help="Path to view_metadata.csv")
    ap.add_argument("--out_dir",     required=True, help="Output directory for embeddings + meta")
    ap.add_argument("--path_col",    default="view_path", help="Column in meta that stores image path")
    ap.add_argument("--model_id",    default=MODEL_ID, help="HuggingFace model ID for SigLIP")
    ap.add_argument("--device",      default="cuda")
    ap.add_argument("--batch_size",  type=int, default=32,
                    help="Images per batch — SO400M@384 is VRAM-heavy; 32 safe for 16 GB, 64 for 24 GB+")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pin_memory",  action="store_true")
    ap.add_argument("--amp",         action="store_true", help="torch.amp autocast (recommended)")
    ap.add_argument("--resume",      action="store_true", help="Resume from existing partial mmap")
    ap.add_argument("--max_rows",    type=int, default=0, help="Limit rows for testing (0=all)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load metadata ────────────────────────────────────────────────────────
    df = pd.read_csv(args.view_meta)
    if args.path_col not in df.columns:
        raise ValueError(
            f"Missing column '{args.path_col}' in {args.view_meta}. "
            f"Columns: {list(df.columns)}"
        )

    df[args.path_col] = df[args.path_col].astype(str).str.strip()

    # The CSV stores paths like  .\views_4\xxx.jpg  which are relative to the
    # directory where the data-processing script was run (= CSV's parent's parent,
    # i.e. 0_Dataprocessing/).  Try several bases in order:
    #   1. absolute → use as-is
    #   2. relative to CSV's grandparent  (.\views_4\... from 0_Dataprocessing)
    #   3. relative to CSV's parent       (in case CSV and images share a folder)
    #   4. just the filename in CSV's parent (last resort)
    meta_dir       = Path(args.view_meta).resolve().parent        # .../0_Dataprocessing/views_4
    meta_parent    = meta_dir.parent                              # .../0_Dataprocessing

    def resolve_img_path(p: str) -> str:
        pp = Path(p)
        if pp.is_absolute():
            return str(pp)
        for base in (meta_parent, meta_dir):
            candidate = (base / pp).resolve()
            if candidate.exists():
                return str(candidate)
        # fallback: filename only, next to the CSV
        return str((meta_dir / pp.name).resolve())

    df[args.path_col] = df[args.path_col].map(resolve_img_path)

    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    missing = (~df[args.path_col].map(lambda p: os.path.exists(p))).sum()
    if missing:
        # Print a few failing paths to help diagnose
        bad_examples = df.loc[~df[args.path_col].map(os.path.exists), args.path_col].head(3).tolist()
        raise FileNotFoundError(
            f"{missing} image paths do not exist after path resolution.\n"
            f"Examples: {bad_examples}\n"
            f"CSV dir used as base: {meta_dir}"
        )

    # ── Load SigLIP model & processor ────────────────────────────────────────
    device = torch.device(
        args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu"
    )
    print(f"Loading SigLIP: {args.model_id}  on  {device}")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModel.from_pretrained(args.model_id).to(device)
    model.eval()

    # ── Probe embedding dimension ─────────────────────────────────────────────
    with torch.no_grad():
        probe_img = Image.open(df.iloc[0][args.path_col]).convert("RGB")
        probe_in = processor(images=probe_img, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            z0 = model.get_image_features(**probe_in)
        z0 = z0 / (z0.norm(dim=-1, keepdim=True) + 1e-9)
        D = int(z0.shape[-1])

    N = len(df)
    print(f"Dataset size: N={N:,}   embedding dim D={D}")

    # ── Save aligned meta ─────────────────────────────────────────────────────
    meta_parquet = out_dir / "emb_meta.parquet"
    meta_csv     = out_dir / "emb_meta.csv"
    parquet_ok   = try_save_parquet(df, str(meta_parquet))
    if not parquet_ok:
        df.to_csv(meta_csv, index=False, encoding="utf-8")

    # ── Prepare memmap ────────────────────────────────────────────────────────
    emb_path   = out_dir / "embeddings.f16.mmap"
    shape_path = out_dir / "embeddings.shape.json"
    prog_path  = out_dir / "progress.jsonl"

    write_mode  = "r+" if (args.resume and emb_path.exists()) else "w+"
    start_done  = 0

    if write_mode == "w+":
        emb = np.memmap(str(emb_path), dtype=np.float16, mode="w+", shape=(N, D))
        save_shape_json(str(shape_path), N, D, "float16")
        if prog_path.exists():
            prog_path.unlink()
    else:
        if not shape_path.exists():
            raise FileNotFoundError("--resume: embeddings.shape.json not found.")
        info = json.loads(shape_path.read_text(encoding="utf-8"))
        if info["N"] != N or info["D"] != D:
            raise ValueError(
                f"Shape mismatch on resume: file has {(info['N'], info['D'])}, "
                f"current run is {(N, D)}"
            )
        emb = np.memmap(str(emb_path), dtype=np.float16, mode="r+", shape=(N, D))
        if prog_path.exists():
            for line in prog_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    start_done = max(start_done, int(obj.get("end", 0)))
        print(f"[RESUME] Skipping first {start_done:,} rows")

    # ── DataLoader ────────────────────────────────────────────────────────────
    df_run       = df.iloc[start_done:].reset_index(drop=True)
    dataset      = SigLIPViewDataset(df_run, args.path_col, processor)
    loader       = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
        drop_last=False,
    )

    # ── Encoding loop ─────────────────────────────────────────────────────────
    pbar = tqdm(total=(N - start_done), desc="Encoding", unit="img")
    cur  = start_done

    with torch.no_grad():
        for pixel_values, _local_idx in loader:
            bsz          = pixel_values.shape[0]
            pixel_values = pixel_values.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                feats = model.get_image_features(pixel_values=pixel_values)
            feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-9)
            feats_np = feats.detach().cpu().numpy().astype(np.float16)

            start = cur
            end   = cur + bsz
            emb[start:end, :] = feats_np
            emb.flush()

            with open(prog_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"start": int(start), "end": int(end)}) + "\n")

            cur = end
            pbar.update(bsz)

    pbar.close()
    print("\nDone.")
    print(f"  Embeddings mmap : {emb_path}")
    print(f"  Shape JSON      : {shape_path}")
    print(f"  Meta            : {meta_parquet if parquet_ok else meta_csv}")
    print(f"  Progress log    : {prog_path}")


if __name__ == "__main__":
    main()
