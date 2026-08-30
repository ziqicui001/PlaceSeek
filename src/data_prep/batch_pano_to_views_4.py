# batch_pano_to_views.py
# Read pano ids + coordinates from CSV, find matching pano images in a folder,
# slice each equirect panorama into 8 perspective views, and save to a flat output dir.
#
# Example:
#   python batch_pano_to_views.py ^
#     --csv panoid-coordinates.csv ^
#     --pano_dir pano_all ^
#     --out_dir views_8 ^
#     --n_views 8 --fov 90 --out_size 640 --workers 8
#
# Notes:
# - GPU is NOT required for this slicing step (OpenCV remap runs on CPU by default).
# - This script will:
#   1) index pano_all by basename (without extension)
#   2) read CSV rows and match "File Name" to an image file
#   3) write views to out_dir with names: {pano_id}_{yaw:03d}.jpg
#   4) write view_metadata.csv for downstream embedding/indexing
# 咋跑，激活的命令 python batch_pano_to_views.py --csv panoid-coordinates.csv --pano_dir pano_all --out_dir views_8 --n_views 8 --fov 90 --out_size 640 --workers 8
# 先跑前8张 python batch_pano_to_views.py --csv panoid-coordinates.csv --pano_dir pano_all --out_dir views_8_test --limit 8 --workers 4
#  
# python .\batch_pano_to_views.py `
#   --csv ..\panoid-coordinates.csv `
#   --pano_dir ..\pano_all `
#   --out_dir .\views_4 `
#   --n_views 4 `
#   --fov 100 `
#   --out_size 640 `
#   --jpeg_quality 92 `
#   --workers 8


import os
import math
import argparse
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


def equirect_to_perspective(
    img_bgr: np.ndarray,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    fov_deg: float = 90.0,
    out_w: int = 640,
    out_h: int = 640,
) -> np.ndarray:
    """Convert equirectangular panorama (BGR) to a perspective view."""
    h, w = img_bgr.shape[:2]
    fov = np.deg2rad(fov_deg)

    fx = (out_w / 2.0) / np.tan(fov / 2.0)
    fy = (out_h / 2.0) / np.tan(fov / 2.0)

    xs = np.linspace(0, out_w - 1, out_w, dtype=np.float32)
    ys = np.linspace(0, out_h - 1, out_h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)

    # Camera coords: X right, Y down, Z forward
    x_cam = (xv - out_w / 2.0) / fx
    y_cam = (yv - out_h / 2.0) / fy
    z_cam = np.ones_like(x_cam)

    dirs = np.stack([x_cam, y_cam, z_cam], axis=-1)
    dirs /= (np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-9)

    # Convert to Y-up convention
    dirs_yup = np.stack([dirs[..., 0], -dirs[..., 1], dirs[..., 2]], axis=-1)

    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)

    # Rotation matrices (Y-up): yaw about Y, pitch about X
    Ry = np.array(
        [[math.cos(yaw), 0.0, math.sin(yaw)],
         [0.0,          1.0, 0.0],
         [-math.sin(yaw), 0.0, math.cos(yaw)]],
        dtype=np.float32,
    )
    Rx = np.array(
        [[1.0, 0.0, 0.0],
         [0.0, math.cos(pitch), -math.sin(pitch)],
         [0.0, math.sin(pitch),  math.cos(pitch)]],
        dtype=np.float32,
    )
    R = Ry @ Rx

    dirs_rot = dirs_yup @ R.T
    xw, yw, zw = dirs_rot[..., 0], dirs_rot[..., 1], dirs_rot[..., 2]

    lon = np.arctan2(xw, zw)  # [-pi, pi]
    lat = np.arcsin(np.clip(yw, -1.0, 1.0))  # [-pi/2, pi/2]

    u = (lon / (2.0 * np.pi) + 0.5) * (w - 1)
    v = (0.5 - lat / np.pi) * (h - 1)

    map_x = u.astype(np.float32)
    map_y = v.astype(np.float32)

    persp = cv2.remap(
        img_bgr, map_x, map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_WRAP,  # important for 360 seam
    )
    return persp


def yaws_for_n(n_views: int) -> List[int]:
    step = 360 // n_views
    return list(range(0, 360, step))


def index_panos(pano_dir: str) -> Dict[str, str]:
    """
    Build mapping: pano_id (basename without extension) -> full file path.
    If duplicates exist, the first encountered wins.
    """
    mapping: Dict[str, str] = {}
    for root, _, files in os.walk(pano_dir):
        for fn in files:
            if fn.lower().endswith(SUPPORTED_EXTS):
                pano_id = os.path.splitext(fn)[0]
                full_path = os.path.join(root, fn)
                if pano_id not in mapping:
                    mapping[pano_id] = full_path
    return mapping


def _process_one(
    pano_id: str,
    pano_path: str,
    lng: float,
    lat: float,
    out_dir: str,
    n_views: int,
    fov: float,
    pitch: float,
    out_size: int,
    jpeg_quality: int,
) -> Tuple[str, List[Tuple[str, int, float, float, str]]]:
    """
    Worker: slice one pano into views. Returns (pano_id, rows_for_metadata).
    metadata row tuple: (pano_id, yaw, lng, lat, out_path)
    """
    img = cv2.imread(pano_path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {pano_path}")

    yaws = yaws_for_n(n_views)
    rows = []
    for yaw in yaws:
        view = equirect_to_perspective(
            img, yaw_deg=yaw, pitch_deg=pitch, fov_deg=fov, out_w=out_size, out_h=out_size
        )
        out_name = f"{pano_id}_{yaw:03d}.jpg"
        out_path = os.path.join(out_dir, out_name)
        ok = cv2.imwrite(out_path, view, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError(f"Failed to write: {out_path}")
        rows.append((pano_id, yaw, lng, lat, out_path))
    return pano_id, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="panoid-coordinates.csv")
    ap.add_argument("--pano_dir", required=True, help="Folder containing all panoramas (equirectangular 360)")
    ap.add_argument("--out_dir", required=True, help="Output folder for flat view images")
    ap.add_argument("--col_id", default="File Name", help="Column name for pano id in CSV")
    ap.add_argument("--col_lng", default="Lng", help="Column name for longitude in CSV")
    ap.add_argument("--col_lat", default="Lat", help="Column name for latitude in CSV")
    ap.add_argument("--n_views", type=int, default=4, help="Number of views (default 8)")
    ap.add_argument("--fov", type=float, default=100.0, help="FOV degrees (default 90)")
    ap.add_argument("--pitch", type=float, default=0.0, help="Pitch degrees (default 0)")
    ap.add_argument("--out_size", type=int, default=640, help="Output view size (square)")
    ap.add_argument("--jpeg_quality", type=int, default=92, help="JPEG quality 1-100")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2), help="Process workers")
    ap.add_argument("--limit", type=int, default=0, help="For testing: process only first N rows (0=all)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Indexing pano directory (this may take a bit)...")
    pano_map = index_panos(args.pano_dir)
    print(f"Found {len(pano_map):,} pano image files in {args.pano_dir}")

    df = pd.read_csv(args.csv)
    for c in (args.col_id, args.col_lng, args.col_lat):
        if c not in df.columns:
            raise ValueError(f"CSV missing column '{c}'. Found columns: {list(df.columns)}")

    if args.limit and args.limit > 0:
        df = df.head(args.limit)

    # Match CSV ids to image files
    tasks = []
    missing = 0
    for _, row in df.iterrows():
        pano_id = str(row[args.col_id]).strip()
        pano_path = pano_map.get(pano_id)
        if pano_path is None:
            missing += 1
            continue
        lng = float(row[args.col_lng])
        lat = float(row[args.col_lat])
        tasks.append((pano_id, pano_path, lng, lat))

    print(f"Matched {len(tasks):,} / {len(df):,} CSV rows to pano images.")
    if missing:
        print(f"WARNING: {missing:,} pano ids in CSV not found in pano_dir (skipped).")

    # Process in parallel
    all_rows = []
    failed = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [
            ex.submit(
                _process_one,
                pano_id, pano_path, lng, lat,
                args.out_dir,
                args.n_views, args.fov, args.pitch, args.out_size, args.jpeg_quality
            )
            for pano_id, pano_path, lng, lat in tasks
        ]

        for fu in tqdm(as_completed(futures), total=len(futures), desc="Slicing panos"):
            try:
                pano_id, rows = fu.result()
                all_rows.extend(rows)
            except Exception as e:
                failed.append(str(e))

    # Save view-level metadata
    meta_path = os.path.join(args.out_dir, "view_metadata.csv")
    meta_df = pd.DataFrame(all_rows, columns=["pano_id", "yaw", "lng", "lat", "view_path"])
    meta_df.to_csv(meta_path, index=False, encoding="utf-8")

    print(f"\nDone.")
    print(f"- Views written to: {args.out_dir}")
    print(f"- view_metadata.csv: {meta_path}  (rows: {len(meta_df):,})")
    if failed:
        fail_path = os.path.join(args.out_dir, "failures.txt")
        with open(fail_path, "w", encoding="utf-8") as f:
            f.write("\n".join(failed))
        print(f"- Failures: {len(failed)} (see {fail_path})")


if __name__ == "__main__":
    main()