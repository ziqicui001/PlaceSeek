# eval_baseline_EVA_CLIP.py
from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from pp2_dataset import PP2PairDataset, pp2_collate_fn


@torch.no_grad()
def evaluate_winrate_k_ensemble(model, loader, device: torch.device):
    """
    toks shape: [B, K, ctx_len]
    margin_k = sim(pos, text_k) - sim(neg, text_k)
    margin   = mean_k(margin_k)
    win if margin > 0
    """
    model.eval()
    wins = defaultdict(int)
    total = defaultdict(int)

    for imgs_pos, imgs_neg, toks, concepts in tqdm(loader, desc="eval", leave=True):
        imgs_pos = imgs_pos.to(device, non_blocking=True)
        imgs_neg = imgs_neg.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)  # [B,K,ctx]

        B, K, ctx = toks.shape

        img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)  # [B,D]
        img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)  # [B,D]

        toks_flat = toks.view(B * K, ctx)  # [B*K, ctx]
        txt_feat = F.normalize(model.encode_text(toks_flat), dim=-1)  # [B*K, D]
        txt_feat = txt_feat.view(B, K, -1)  # [B,K,D]

        sim_pos = (txt_feat * img_pos_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]
        sim_neg = (txt_feat * img_neg_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]

        margin = (sim_pos - sim_neg).mean(dim=1)  # [B]
        correct = (margin > 0).to(torch.int32).cpu().tolist()

        for c, ok in zip(concepts, correct):
            wins[c] += int(ok)
            total[c] += 1

    per_concept = {c: wins[c] / total[c] for c in sorted(total.keys())}
    macro_avg = sum(per_concept.values()) / len(per_concept) if per_concept else float("nan")
    return per_concept, macro_avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".", help="PP2 project root")
    ap.add_argument("--processed_dir", type=str, default="processed_73")
    ap.add_argument("--image_dir", type=str, default="image")
    ap.add_argument("--split", type=str, default="val", choices=["val", "test", "train"])

    # ===== EVA-CLIP (EVA02) baseline defaults =====
    # Your environment listed:
    # ('EVA02-L-14-336', 'merged2b_s6b_b61k')
    # ('EVA02-L-14',     'merged2b_s4b_b131k')
    # etc.
    ap.add_argument("--model", type=str, default="EVA02-L-14-336")
    ap.add_argument("--pretrained", type=str, default="merged2b_s6b_b61k")

    # safer defaults for 8GB VRAM (adjust as needed)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--prompt_bank_main", type=str, default="prompt_bank_main.json")
    ap.add_argument("--prompt_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    data_dir = root / args.processed_dir
    img_dir = root / args.image_dir
    jsonl_path = data_dir / f"pairs_{args.split}.jsonl"
    pb_main = root / args.prompt_bank_main

    print("ROOT:", root)
    print("JSONL:", jsonl_path, "exists:", jsonl_path.exists())
    print("IMG_DIR:", img_dir, "exists:", img_dir.exists())
    print("PROMPT_BANK_MAIN:", pb_main, "exists:", pb_main.exists())
    print("prompt_k:", args.prompt_k)
    print("batch_size:", args.batch_size)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("device:", args.device)
    print("model:", args.model, "| pretrained:", args.pretrained)

    # (Optional) sanity: ensure this (model, pretrained) exists in open_clip registry
    # Comment out if you don't want the check.
    available = set(open_clip.list_pretrained())
    if (args.model, args.pretrained) not in available:
        print("\n[WARNING] (model, pretrained) not found in open_clip.list_pretrained().")
        print("          You provided:", (args.model, args.pretrained))
        print("          Available EVA02 entries:")
        for m, p in open_clip.list_pretrained():
            if "EVA02" in m:
                print("           ", (m, p))
        raise SystemExit(2)

    # Load EVA-CLIP via open_clip (same API as your ViT baselines)
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    tokenizer = open_clip.get_tokenizer(args.model)

    device = torch.device(args.device)
    model = model.to(device)

    ds = PP2PairDataset(
        jsonl_path=jsonl_path,
        image_dir=img_dir,
        preprocess=preprocess,
        tokenizer=tokenizer,
        prompt_bank_main_path=pb_main,
        prompt_bank_train_aug_path=None,
        prompt_mode="eval",
        prompt_k=args.prompt_k,
        seed=args.seed
    )

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=pp2_collate_fn
    )

    per_concept, macro_avg = evaluate_winrate_k_ensemble(model, loader, device)

    print(f"\n[BASELINE] split={args.split}  model={args.model}  pretrained={args.pretrained}  K={args.prompt_k}")
    for c, v in per_concept.items():
        print(f"  {c:16s}: {v:.4f}")
    print(f"  {'macro_avg':16s}: {macro_avg:.4f}")


if __name__ == "__main__":
    main()