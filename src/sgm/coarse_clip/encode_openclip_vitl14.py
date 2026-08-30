# encode_openclip_vitl14.py
 
# python ..\1.1_retrieval_Openclip\encode_openclip_vitl14.py `
#   --view_meta "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4\view_metadata.csv" `
#   --out_dir "D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\emb_out_4_H" `
#   --batch_size 32 `
#   --num_workers 8 `
#   --pin_memory `
#   --amp

# python ..\1.1_retrieval_Openclip\encode_openclip_vitl14.py `
#   --view_meta "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4\view_metadata.csv" `
#   --out_dir "D:\AAG\Milano_SVI\lang2img\1.1_retrieval_Openclip\emb_out_4_L" `
#   --batch_size 128 `
#   --num_workers 8 `
#   --pin_memory `
#   --amp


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

import open_clip


class ViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, path_col: str, preprocess):
        self.df = df.reset_index(drop=True)
        self.path_col = path_col
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        p = self.df.loc[idx, self.path_col]
        img = Image.open(p).convert("RGB")
        img_t = self.preprocess(img)
        return img_t, idx


def save_shape_json(shape_path: str, n: int, d: int, dtype: str):
    with open(shape_path, "w", encoding="utf-8") as f:
        json.dump({"N": n, "D": d, "dtype": dtype}, f, ensure_ascii=False, indent=2)


def try_save_parquet(df: pd.DataFrame, out_path: str) -> bool:
    try:
        df.to_parquet(out_path, index=False)
        return True
    except Exception as e:
        print(f"[WARN] Failed to save parquet ({e}). Will save CSV instead.")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view_meta", required=True, help="Path to view_metadata.csv")
    ap.add_argument("--out_dir", required=True, help="Output directory for embeddings + meta")
    ap.add_argument("--path_col", default="view_path", help="Column in meta that stores image path")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--batch_size", type=int, default=256, help="Batch size (tune for your VRAM)")
    ap.add_argument("--num_workers", type=int, default=8, help="DataLoader workers")
    ap.add_argument("--pin_memory", action="store_true", help="Use pin_memory for faster H2D")
    ap.add_argument("--amp", action="store_true", help="Use autocast mixed precision (recommended)")
    ap.add_argument("--resume", action="store_true", help="Resume if partial embeddings exist")
    ap.add_argument("--max_rows", type=int, default=0, help="For testing: limit N rows (0=all)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    df = pd.read_csv(args.view_meta)
    if args.path_col not in df.columns:
        raise ValueError(f"Missing column '{args.path_col}' in {args.view_meta}. Columns: {list(df.columns)}")

    df[args.path_col] = df[args.path_col].astype(str).str.strip()

    # # ===== 新增：把相对路径转换为绝对路径 =====
    # meta_dir = Path(args.view_meta).resolve().parent

    # def resolve_path(p):
    #     p = Path(p)
    #     if not p.is_absolute():
    #         p = meta_dir / p
    #     return str(p.resolve())

    # df[args.path_col] = df[args.path_col].map(resolve_path)
    

    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    missing = (~df[args.path_col].map(lambda p: os.path.exists(p))).sum()
    if missing:
        raise FileNotFoundError(f"{missing} image paths in metadata do not exist. Fix paths first.")

    # ----- Load OpenCLIP ViT-L/14 -----
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model_name = "ViT-L-14"
    pretrained = "openai"
    # ----- Load OpenCLIP ViT-H/14 -----
    #model_name = "ViT-H-14"
    #pretrained = "laion2b_s32b_b79k"

    print(f"Loading model: {model_name} pretrained={pretrained} on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained,
        device=device,
    )
    model.eval()

    # Determine embedding dimension (D) robustly by encoding 1 real sample
    ds_tmp = ViewDataset(df.head(1), args.path_col, preprocess)
    x0, _ = ds_tmp[0]
    x0 = x0.unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
            z0 = model.encode_image(x0)
        z0 = z0 / (z0.norm(dim=-1, keepdim=True) + 1e-9)
        D = int(z0.shape[-1])

    N = len(df)
    print(f"Dataset size: N={N:,}, embedding dim D={D}")

    # Save aligned metadata copy (order is fixed)
    meta_out_parquet = out_dir / "emb_meta.parquet"
    meta_out_csv = out_dir / "emb_meta.csv"
    parquet_ok = try_save_parquet(df, str(meta_out_parquet))
    if not parquet_ok:
        df.to_csv(meta_out_csv, index=False, encoding="utf-8")

    # Prepare memmap for embeddings
    emb_path = out_dir / "embeddings.f16.mmap"
    shape_path = out_dir / "embeddings.shape.json"
    prog_path = out_dir / "progress.jsonl"

    dtype = np.float16
    write_mode = "r+" if (args.resume and emb_path.exists()) else "w+"
    if write_mode == "w+":
        emb = np.memmap(str(emb_path), dtype=dtype, mode="w+", shape=(N, D))
        save_shape_json(str(shape_path), N, D, "float16")
        start_done = 0
        if prog_path.exists():
            prog_path.unlink()
    else:
        if not shape_path.exists():
            raise FileNotFoundError("Resume requested but embeddings.shape.json not found.")
        with open(shape_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        if info["N"] != N or info["D"] != D:
            raise ValueError(f"Shape mismatch on resume: file has {(info['N'], info['D'])}, current is {(N, D)}")
        emb = np.memmap(str(emb_path), dtype=dtype, mode="r+", shape=(N, D))
        start_done = 0
        if prog_path.exists():
            with open(prog_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        start_done = max(start_done, int(obj.get("end", 0)))
        print(f"[RESUME] Detected completed rows: {start_done}")

    # DataLoader
    if start_done > 0:
        df_run = df.iloc[start_done:].reset_index(drop=True)
        index_offset = start_done
    else:
        df_run = df
        index_offset = 0

    dataset = ViewDataset(df_run, args.path_col, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type == "cuda",
        drop_last=False,
    )

    # Encoding loop
    pbar = tqdm(total=(N - start_done), desc="Encoding", unit="img")
    cur = start_done

    with torch.no_grad():
        for imgs, _local_idx in loader:
            bsz = imgs.shape[0]
            imgs = imgs.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                feats = model.encode_image(imgs)
                feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-9)

            feats_np = feats.detach().cpu().numpy().astype(np.float16)

            start = cur
            end = cur + bsz
            emb[start:end, :] = feats_np
            emb.flush()

            with open(prog_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"start": int(start), "end": int(end)}) + "\n")

            cur = end
            pbar.update(bsz)

    pbar.close()
    print("\nDone.")
    print(f"- Embeddings memmap: {emb_path}")
    print(f"- Shape info:        {shape_path}")
    print(f"- Meta (aligned):    {meta_out_parquet if parquet_ok else meta_out_csv}")
    print(f"- Progress log:      {prog_path}")


if __name__ == "__main__":
    main()