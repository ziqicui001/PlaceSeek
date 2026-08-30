# evaluate_one_lora_checkpoint_vitl14.py
#
# 用法示例：
# python evaluate_one_lora_checkpoint_vitl14.py `
#   --root . `
#   --processed_dir processed_73 `
#   --image_dir image `
#   --checkpoint checkpoints_lora_vitl14\epoch04_lora.pt `
#   --prompt_bank_main prompt_bank_main.json `
#   --prompt_k_eval 3 `
#   --eval_batch_size 48 `
#   --amp `
#   --out_json eval_results\fullval_epoch04.json `
#   --out_csv eval_results\fullval_epoch04.csv
#
# 再跑 epoch05：
# python evaluate_one_lora_checkpoint_vitl14.py `
#   --root . `
#   --processed_dir processed_73 `
#   --image_dir image `
#   --checkpoint checkpoints_lora_vitl14\epoch05_lora.pt `
#   --prompt_bank_main prompt_bank_main.json `
#   --prompt_k_eval 3 `
#   --eval_batch_size 48 `
#   --amp `
#   --out_json eval_results\fullval_epoch05.json `
#   --out_csv eval_results\fullval_epoch05.csv

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip


from pp2_dataset import PP2PairDataset, pp2_collate_fn
from lora_utils import LoRAConfig, inject_lora_into_openclip_visual


@torch.no_grad()
def eval_winrate_k(
    model,
    loader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, float]:
    """
    Full validation with K-prompt ensembling.
    loader returns:
        imgs_pos, imgs_neg, toks, concepts
    where toks is [B, K, ctx]
    """
    model.eval()
    wins = defaultdict(int)
    total = defaultdict(int)

    amp_enabled = use_amp and (device.type == "cuda")

    for imgs_pos, imgs_neg, toks, concepts in tqdm(loader, desc="full_val", leave=True):
        imgs_pos = imgs_pos.to(device, non_blocking=True)
        imgs_neg = imgs_neg.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)  # [B,K,ctx]

        B, K, ctx = toks.shape

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)  # [B,D]
            img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)  # [B,D]

            toks_flat = toks.view(B * K, ctx)
            txt_feat = F.normalize(model.encode_text(toks_flat), dim=-1).view(B, K, -1)

            sim_pos = (txt_feat * img_pos_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]
            sim_neg = (txt_feat * img_neg_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]
            margin = (sim_pos - sim_neg).mean(dim=1)  # [B]

        correct = (margin > 0).to(torch.int32).cpu().tolist()

        for c, ok in zip(concepts, correct):
            wins[c] += int(ok)
            total[c] += 1

    per_concept = {c: wins[c] / total[c] for c in sorted(total.keys())}
    macro_avg = sum(per_concept.values()) / len(per_concept) if per_concept else float("nan")
    per_concept["macro_avg"] = macro_avg
    return per_concept


def load_lora_model_for_eval(
    checkpoint_path: Path,
    device: torch.device,
    verbose: bool = True,
):
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    model_name = ckpt["model"]
    pretrained = ckpt["pretrained"]
    lora_cfg = LoRAConfig(**ckpt["lora_cfg"])
    lora_target = ckpt.get("lora_target", "attn_out_mlp")

    if verbose:
        print("Checkpoint:", checkpoint_path)
        print("model:", model_name)
        print("pretrained:", pretrained)
        print("lora_target:", lora_target)
        print("saved_epoch:", ckpt.get("epoch"))
        print("saved_macro_avg:", ckpt.get("macro_avg"))

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
    )
    tokenizer = open_clip.get_tokenizer(model_name)

    replaced = inject_lora_into_openclip_visual(
        model,
        lora_cfg,
        target=lora_target,
        verbose=verbose,
    )
    if replaced == 0:
        raise RuntimeError("No LoRA layers were injected when loading checkpoint.")

    missing, unexpected = model.load_state_dict(ckpt["state_lora"], strict=False)

    # strict=False 下，base model 大量 missing 是正常的；
    # unexpected 一般应为空或极少
    if verbose:
        print(f"[LOAD] missing keys: {len(missing)}")
        print(f"[LOAD] unexpected keys: {len(unexpected)}")
        if len(unexpected) > 0:
            print("[LOAD] unexpected sample:", unexpected[:10])

    model = model.to(device)
    model.eval()

    return model, preprocess, tokenizer, ckpt


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def save_json(result: dict, out_json: Path):
    ensure_parent(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def save_csv(result: dict, out_csv: Path):
    ensure_parent(out_csv)

    metric_keys = []
    for k in result["metrics"].keys():
        metric_keys.append(k)

    base_fields = [
        "checkpoint",
        "epoch",
        "saved_macro_avg",
        "model",
        "pretrained",
        "lora_target",
        "prompt_k_eval",
        "eval_batch_size",
        "val_size",
    ]
    fieldnames = base_fields + metric_keys

    row = {
        "checkpoint": result["checkpoint"],
        "epoch": result.get("epoch"),
        "saved_macro_avg": result.get("saved_macro_avg"),
        "model": result["model"],
        "pretrained": result["pretrained"],
        "lora_target": result["lora_target"],
        "prompt_k_eval": result["prompt_k_eval"],
        "eval_batch_size": result["eval_batch_size"],
        "val_size": result["val_size"],
    }
    row.update(result["metrics"])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--processed_dir", type=str, default="processed_73")
    ap.add_argument("--image_dir", type=str, default="image")

    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--prompt_bank_main", type=str, default="prompt_bank_main.json")
    ap.add_argument("--prompt_k_eval", type=int, default=3)

    ap.add_argument("--eval_batch_size", type=int, default=48)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--out_csv", type=str, required=True)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = Path(args.root).resolve()
    data_dir = root / args.processed_dir
    img_dir = root / args.image_dir
    checkpoint_path = root / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    pb_main = root / args.prompt_bank_main
    out_json = root / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)
    out_csv = root / args.out_csv if not Path(args.out_csv).is_absolute() else Path(args.out_csv)

    val_jsonl = data_dir / "pairs_val.jsonl"

    print("ROOT:", root)
    print("VAL  :", val_jsonl, val_jsonl.exists())
    print("IMG  :", img_dir, img_dir.exists())
    print("PB_MAIN:", pb_main, pb_main.exists())
    print("CKPT :", checkpoint_path, checkpoint_path.exists())
    print("device:", args.device, "cuda:", torch.cuda.is_available())
    print("prompt_k_eval:", args.prompt_k_eval)
    print("eval_batch_size:", args.eval_batch_size)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not val_jsonl.exists():
        raise FileNotFoundError(f"Validation file not found: {val_jsonl}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Image dir not found: {img_dir}")
    if not pb_main.exists():
        raise FileNotFoundError(f"Prompt bank main not found: {pb_main}")

    device = torch.device(args.device)

    model, preprocess, tokenizer, ckpt = load_lora_model_for_eval(
        checkpoint_path=checkpoint_path,
        device=device,
        verbose=True,
    )

    val_ds = PP2PairDataset(
        jsonl_path=val_jsonl,
        image_dir=img_dir,
        preprocess=preprocess,
        tokenizer=tokenizer,
        prompt_bank_main_path=pb_main,
        prompt_bank_train_aug_path=None,
        prompt_mode="eval",
        prompt_k=args.prompt_k_eval,
        seed=args.seed,
    )

    print("Val samples:", len(val_ds))

    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=pp2_collate_fn,
    )

    metrics = eval_winrate_k(
        model=model,
        loader=val_loader,
        device=device,
        use_amp=args.amp,
    )

    print("\n[FULL VAL RESULT]")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    result = {
        "checkpoint": str(checkpoint_path),
        "epoch": ckpt.get("epoch"),
        "saved_macro_avg": ckpt.get("macro_avg"),
        "model": ckpt["model"],
        "pretrained": ckpt["pretrained"],
        "lora_target": ckpt.get("lora_target", "attn_out_mlp"),
        "prompt_k_eval": args.prompt_k_eval,
        "eval_batch_size": args.eval_batch_size,
        "val_size": len(val_ds),
        "metrics": metrics,
    }

    save_json(result, out_json)
    save_csv(result, out_csv)

    print(f"\n[SAVED] json -> {out_json}")
    print(f"[SAVED] csv  -> {out_csv}")


if __name__ == "__main__":
    main()