# train_logging.py 保存训练中的log
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional, List

import matplotlib.pyplot as plt


class CSVLogger:
    def __init__(self, csv_path: Path, fieldnames: List[str]):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames

        self._fh = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames)
        self._writer.writeheader()
        self._fh.flush()

    def log(self, row: Dict):
        # only keep known fields
        out = {k: row.get(k, "") for k in self.fieldnames}
        self._writer.writerow(out)
        self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass


def plot_loss_curve(csv_path: Path, out_png: Path):
    """
    Expect columns: global_step, train_loss
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    if "global_step" not in df.columns or "train_loss" not in df.columns:
        raise ValueError("CSV must contain columns: global_step, train_loss")

    df = df.dropna(subset=["global_step", "train_loss"])
    if len(df) == 0:
        raise ValueError("No rows to plot")

    plt.figure()
    plt.plot(df["global_step"].values, df["train_loss"].values)
    plt.xlabel("global_step")
    plt.ylabel("train_loss")
    plt.title("Training loss curve")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()