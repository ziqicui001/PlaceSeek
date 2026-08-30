# build_faiss_index.py
# Build a FAISS index from embeddings saved as a float16 memmap.
# 运行命令：python build_faiss_index.py --emb_mmap "emb_out/embeddings.f16.mmap" --shape_json "emb_out/embeddings.shape.json" --out_index "emb_out/faiss_flatip.index"

import os
import json
import argparse
from pathlib import Path

import numpy as np

try:
    import faiss  # faiss-cpu or faiss-gpu
except ImportError as e:
    raise ImportError("FAISS not installed. Try: pip install faiss-cpu") from e


def load_memmap(mmap_path: str, shape_json: str) -> np.memmap:
    with open(shape_json, "r", encoding="utf-8") as f:
        info = json.load(f)
    N, D = int(info["N"]), int(info["D"])
    dtype = info.get("dtype", "float16")
    np_dtype = np.float16 if "16" in dtype else np.float32
    emb = np.memmap(mmap_path, dtype=np_dtype, mode="r", shape=(N, D))
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_mmap", required=True, help="Path to embeddings.f16.mmap")
    ap.add_argument("--shape_json", required=True, help="Path to embeddings.shape.json")
    ap.add_argument("--out_index", required=True, help="Output FAISS index path, e.g. emb_out/faiss.index")
    ap.add_argument("--use_ivf", action="store_true", help="Use IVF index (faster build/search, approximate)")
    ap.add_argument("--nlist", type=int, default=4096, help="IVF nlist (only if --use_ivf)")
    ap.add_argument("--train_size", type=int, default=200000, help="IVF train sample size (only if --use_ivf)")
    ap.add_argument("--batch_add", type=int, default=50000, help="Add vectors in batches to reduce RAM")
    args = ap.parse_args()

    out_index = Path(args.out_index)
    out_index.parent.mkdir(parents=True, exist_ok=True)

    emb = load_memmap(args.emb_mmap, args.shape_json)
    N, D = emb.shape
    print(f"Loaded memmap embeddings: N={N:,}, D={D}, dtype={emb.dtype}")

    # FAISS expects float32
    # We'll add in batches to control RAM.
    if not args.use_ivf:
        print("Building IndexFlatIP (exact cosine / inner product)...")
        index = faiss.IndexFlatIP(D)

        # Add vectors in batches
        for start in range(0, N, args.batch_add):
            end = min(N, start + args.batch_add)
            xb = emb[start:end].astype(np.float32)
            index.add(xb)
            print(f"  added {end:,}/{N:,}")

    else:
        print(f"Building IVF index: nlist={args.nlist}")
        quantizer = faiss.IndexFlatIP(D)
        index = faiss.IndexIVFFlat(quantizer, D, args.nlist, faiss.METRIC_INNER_PRODUCT)

        # Train on a sample
        train_n = min(args.train_size, N)
        # Uniform sample of indices
        sample_idx = np.linspace(0, N - 1, train_n, dtype=np.int64)
        x_train = np.array(emb[sample_idx], dtype=np.float32, copy=False)
        print(f"Training IVF on {train_n:,} vectors...")
        index.train(x_train)

        # Add all
        for start in range(0, N, args.batch_add):
            end = min(N, start + args.batch_add)
            xb = emb[start:end].astype(np.float32)
            index.add(xb)
            print(f"  added {end:,}/{N:,}")

        # Default search params; you can tune at query time too
        index.nprobe = min(32, args.nlist)

    print(f"Index ntotal: {index.ntotal:,}")
    faiss.write_index(index, str(out_index))
    print(f"Saved index to: {out_index}")


if __name__ == "__main__":
    main()