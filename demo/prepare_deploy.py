"""
prepare_deploy.py
-----------------
Run ONCE before pushing to GitHub / deploying to Render.

What it does:
  1. Copies every referenced image into static/images/
     (named {pano_id}_{yaw:03d}.jpg — same convention as the raw dataset)
  2. Copies the two needed CSV files into data/
     so the deployed app is fully self-contained.

Usage:
    cd D:\\AAG\\Milano_SVI\\lang2img\\Visualization
    python prepare_deploy.py
"""

import os
import shutil
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT  = os.path.normpath(os.path.join(BASE_DIR, '..'))

DASHBOARD_DIR = os.path.join(
    PROJECT, '5_Evaluation_Annotated', 'outputs',
    'ML_una_ZQ_Z01_L01_majority_dashboard'
)

CSV_RANKINGS = os.path.join(DASHBOARD_DIR, 'final_rankings_with_labels_2.csv')
CSV_VIS_ID   = os.path.join(DASHBOARD_DIR, 'Query_task_vis_ID.csv')

OUT_DATA   = os.path.join(BASE_DIR, 'data')
OUT_IMAGES = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(OUT_DATA,   exist_ok=True)
os.makedirs(OUT_IMAGES, exist_ok=True)

# ── Step 1: copy CSVs ────────────────────────────────────────
for src in [CSV_RANKINGS, CSV_VIS_ID]:
    dst = os.path.join(OUT_DATA, os.path.basename(src))
    shutil.copy2(src, dst)
    print(f'[CSV]   {os.path.basename(src)}  →  data/')

# ── Step 2: copy images ──────────────────────────────────────
df = pd.read_csv(CSV_RANKINGS)

copied  = 0
skipped = 0   # already exists
missing = 0   # source not found

for _, row in df.iterrows():
    src = str(row.get('image_path', ''))
    if not src or not os.path.isfile(src):
        missing += 1
        continue

    pano_id  = str(row['pano_id'])
    yaw      = int(row['yaw'])
    dst_name = f"{pano_id}_{yaw:03d}.jpg"
    dst      = os.path.join(OUT_IMAGES, dst_name)

    if os.path.exists(dst):
        skipped += 1
        continue

    shutil.copy2(src, dst)
    copied += 1
    if copied % 50 == 0:
        print(f'  ... copied {copied} images so far')

print(f'\n[Images] copied={copied}  skipped(exists)={skipped}  missing={missing}')
print(f'         total in static/images: {len(os.listdir(OUT_IMAGES))}')
print('\nDone. You can now commit and push the Visualization/ folder to GitHub.')
