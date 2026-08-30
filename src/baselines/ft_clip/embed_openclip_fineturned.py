# python D:\AAG\Milano_SVI\lang2img\0_GT_fineturned_Clip\embed_openclip_fineturned.py `
#   --view_meta "D:\AAG\Milano_SVI\lang2img\0_Dataprocessing\views_4\view_metadata.csv" `
#   --out_dir "D:\AAG\Milano_SVI\lang2img\0_GT_fineturned_Clip\emb_out" `
#   --model_name "ViT-L-14" `
#   --pretrained "openai" `
#   --ckpt "D:\AAG\Milano_SVI\lang2img\0_GT_fineturned_Clip\epoch04_merged_full.pt" `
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


def load_finetuned_weights(model, ckpt_path, device):
    print(f"Loading fine-tuned checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
    else:
        raise ValueError("Unsupported checkpoint format: checkpoint is not a dict.")

    new_state_dict = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("model."):
            nk = nk[len("model."):]
        new_state_dict[nk] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    print("Checkpoint loaded.")
    if missing:
        print(f"[WARN] Missing keys ({len(missing)}):")
        print(missing[:20], "..." if len(missing) > 20 else "")
    if unexpected:
        print(f"[WARN] Unexpected keys ({len(unexpected)}):")
        print(unexpected[:20], "..." if len(unexpected) > 20 else "")

    return model


def resolve_img_path(p: str, view_meta_path: str) -> str:
    """
    Robustly resolve image path from metadata.

    Handles:
    1. absolute paths
    2. paths relative to current working directory
    3. paths relative to view_metadata.csv directory
    4. paths like .\\views_4\\xxx.jpg that are actually relative to the parent of the CSV directory
       (your current case)
    """
    p = str(p).strip()
    if not p:
        return p

    pp = Path(p)
    meta_path = Path(view_meta_path).resolve()
    meta_dir = meta_path.parent              # .../views_4
    meta_parent = meta_dir.parent            # .../0_Dataprocessing

    # 1) already absolute
    if pp.is_absolute():
        return str(pp.resolve())

    # 2) relative to current working directory
    cand0 = pp
    if cand0.exists():
        return str(cand0.resolve())

    # 3) relative to csv directory
    cand1 = meta_dir / pp
    if cand1.exists():
        return str(cand1.resolve())

    # 4) relative to parent of csv directory
    cand2 = meta_parent / pp
    if cand2.exists():
        return str(cand2.resolve())

    # 5) special fallback:
    # if path starts with ".\\views_4\\", strip the redundant folder name and join to meta_dir
    p_norm = p.replace("/", "\\")
    prefix1 = ".\\views_4\\"
    prefix2 = "views_4\\"
    if p_norm.startswith(prefix1):
        cand3 = meta_dir / p_norm[len(prefix1):]
        if cand3.exists():
            return str(cand3.resolve())
    if p_norm.startswith(prefix2):
        cand4 = meta_dir / p_norm[len(prefix2):]
        if cand4.exists():
            return str(cand4.resolve())

    # default: return the most likely candidate for debugging
    return str((meta_parent / pp).resolve())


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
    ap.add_argument("--model_name", default="ViT-L-14", help="OpenCLIP model name, e.g. ViT-L-14")
    ap.add_argument("--pretrained", default="openai", help="Base pretrained tag, e.g. openai")
    ap.add_argument("--ckpt", default="", help="Path to your fine-tuned checkpoint (.pt). If empty, use base pretrained only.")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    df = pd.read_csv(args.view_meta)
    if args.path_col not in df.columns:
        raise ValueError(f"Missing column '{args.path_col}' in {args.view_meta}. Columns: {list(df.columns)}")

    df[args.path_col] = df[args.path_col].astype(str).str.strip()

    # Resolve relative paths to absolute paths
    df[args.path_col] = df[args.path_col].map(lambda p: resolve_img_path(p, args.view_meta))

    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()

    # Validate paths
    exists_mask = df[args.path_col].map(lambda p: os.path.exists(p))
    missing = int((~exists_mask).sum())
    if missing:
        print("[ERROR] First missing paths:")
        bad_paths = df.loc[~exists_mask, args.path_col].head(10).tolist()
        for bp in bad_paths:
            print("   ", bp)
        raise FileNotFoundError(f"{missing} image paths in metadata do not exist. Fix paths first.")

    # Load model
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    print(f"Loading model: {args.model_name}, pretrained={args.pretrained}, device={device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=args.model_name,
        pretrained=args.pretrained,
        device=device,
    )

    if args.ckpt and str(args.ckpt).strip():
        model = load_finetuned_weights(model, args.ckpt, device)

    model.eval()

    # Determine embedding dimension (D)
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

    # Save aligned metadata copy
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
    else:
        df_run = df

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