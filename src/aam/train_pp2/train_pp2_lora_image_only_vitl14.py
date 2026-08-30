# train_pp2_lora_image_only_vitl14.py
#
# python train_pp2_lora_image_only_vitl14.py `
#   --root . `
#   --processed_dir processed_73 `
#   --image_dir image `
#   --amp `
#   --epochs 5 `
#   --steps_per_epoch 200 `
#   --per_concept 4 `
#   --lr 5e-5 `
#   --prompt_k_eval 1 `
#   --fast_val_size 2000 `
#   --eval_batch_size 48 `
#   --save_every_epoch

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import open_clip

from pp2_dataset import PP2PairDataset, pp2_collate_fn
from balanced_sampler import BalancedBatchSampler
from lora_utils import (
    LoRAConfig,
    inject_lora_into_openclip_visual,
    mark_only_lora_trainable,
    get_merged_model_copy,
)
from train_logging import CSVLogger, plot_loss_curve


@torch.no_grad()
def eval_winrate_k(
    model,
    loader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, float]:
    """
    Evaluate win-rate with K-prompt ensembling.
    loader returns toks: [B,K,ctx]
    """
    model.eval()
    wins = defaultdict(int)
    total = defaultdict(int)

    amp_enabled = use_amp and (device.type == "cuda")

    for imgs_pos, imgs_neg, toks, concepts in tqdm(loader, desc="fast_eval", leave=False):
        imgs_pos = imgs_pos.to(device, non_blocking=True)
        imgs_neg = imgs_neg.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)  # [B,K,ctx]

        B, K, ctx = toks.shape

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)
            img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)

            toks_flat = toks.view(B * K, ctx)
            txt_feat = F.normalize(model.encode_text(toks_flat), dim=-1).view(B, K, -1)

            sim_pos = (txt_feat * img_pos_feat.unsqueeze(1)).sum(dim=-1)
            sim_neg = (txt_feat * img_neg_feat.unsqueeze(1)).sum(dim=-1)
            margin = (sim_pos - sim_neg).mean(dim=1)

        correct = (margin > 0).to(torch.int32).cpu().tolist()

        for c, ok in zip(concepts, correct):
            wins[c] += int(ok)
            total[c] += 1

    per_concept = {c: wins[c] / total[c] for c in sorted(total.keys())}
    macro_avg = sum(per_concept.values()) / len(per_concept) if per_concept else float("nan")
    per_concept["macro_avg"] = macro_avg
    return per_concept


def pairwise_logistic_loss(model, img_pos_feat, img_neg_feat, txt_feat):
    sim_pos = (img_pos_feat * txt_feat).sum(dim=-1)
    sim_neg = (img_neg_feat * txt_feat).sum(dim=-1)
    margin = sim_pos - sim_neg

    if hasattr(model, "logit_scale"):
        scale = model.logit_scale.exp().clamp(1e-3, 100.0)
        margin = margin * scale

    return (-F.logsigmoid(margin)).mean()


def count_trainable_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def collect_lora_state(model, train_logit_scale: bool = False):
    to_save = {}
    for name, p in model.named_parameters():
        if "lora_A.weight" in name or "lora_B.weight" in name:
            to_save[name] = p.detach().cpu()
        if train_logit_scale and name == "logit_scale":
            to_save[name] = p.detach().cpu()
    return to_save


def save_lora_checkpoint(model, lcfg, args, epoch, macro, ckpt_path: Path):
    to_save = collect_lora_state(model, train_logit_scale=args.train_logit_scale)
    torch.save(
        {
            "epoch": epoch,
            "macro_avg": macro,
            "lora_cfg": vars(lcfg),
            "model": args.model,
            "pretrained": args.pretrained,
            "lora_target": args.lora_target,
            "state_lora": to_save,
        },
        ckpt_path,
    )


def maybe_save_merged(model, args, epoch, macro, save_dir: Path):
    if not args.save_merged:
        return

    print("[MERGE] creating merged full model ...")
    merged_model = get_merged_model_copy(model, verbose=False)
    merged_model = merged_model.to("cpu")
    merged_model.eval()

    merged_path = save_dir / args.merged_name
    torch.save(
        {
            "epoch": epoch,
            "macro_avg": macro,
            "model": args.model,
            "pretrained": args.pretrained,
            "state_dict": merged_model.state_dict(),
        },
        merged_path,
    )
    print(f"[CKPT] saved merged full model -> {merged_path}")

    del merged_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--processed_dir", type=str, default="processed_73")
    ap.add_argument("--image_dir", type=str, default="image")

    # Model
    ap.add_argument("--model", type=str, default="ViT-L-14")
    ap.add_argument("--pretrained", type=str, default="openai")

    # Prompt banks
    ap.add_argument("--prompt_bank_main", type=str, default="prompt_bank_main.json")
    ap.add_argument("--prompt_bank_train_aug", type=str, default="prompt_bank_train_aug.json")
    ap.add_argument("--prompt_k_eval", type=int, default=1)

    # Training schedule
    ap.add_argument("--per_concept", type=int, default=4)
    ap.add_argument("--steps_per_epoch", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=5)

    # Optimization
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    # LoRA
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument(
        "--lora_target",
        type=str,
        default="attn_out_mlp",
        choices=["attn_out", "mlp", "attn_out_mlp", "all_visual_linear"],
    )
    ap.add_argument("--train_logit_scale", action="store_true")

    # Runtime
    ap.add_argument("--batch_size", type=int, default=0, help="0 means auto = n_concepts * per_concept")
    ap.add_argument("--eval_batch_size", type=int, default=48)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    # Fast validation
    ap.add_argument("--fast_val_size", type=int, default=4000, help="fixed validation subset size for lightweight trend monitoring")
    ap.add_argument("--eval_every", type=int, default=1, help="run fast validation every N epochs")

    # Logging & saving
    ap.add_argument("--save_dir", type=str, default="checkpoints_lora_vitl14")
    ap.add_argument("--log_dir", type=str, default="logs_vitl14")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every_epoch", action="store_true")

    # Optional merged save (not recommended during training unless really needed)
    ap.add_argument("--save_merged", action="store_true")
    ap.add_argument("--merged_name", type=str, default="best_merged_model.pt")

    args = ap.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = Path(args.root).resolve()
    data_dir = root / args.processed_dir
    img_dir = root / args.image_dir

    train_jsonl = data_dir / "pairs_train.jsonl"
    val_jsonl = data_dir / "pairs_val.jsonl"

    pb_main = root / args.prompt_bank_main
    pb_aug = root / args.prompt_bank_train_aug

    print("ROOT:", root)
    print("TRAIN:", train_jsonl, train_jsonl.exists())
    print("VAL  :", val_jsonl, val_jsonl.exists())
    print("IMG  :", img_dir, img_dir.exists())
    print("PB_MAIN:", pb_main, pb_main.exists())
    print("PB_AUG :", pb_aug, pb_aug.exists())
    print("device:", args.device, "cuda:", torch.cuda.is_available())
    print("model:", args.model, "pretrained:", args.pretrained)
    print("lora_target:", args.lora_target)
    print("prompt_k_eval (fast val):", args.prompt_k_eval)
    print("fast_val_size:", args.fast_val_size)
    print("eval_batch_size:", args.eval_batch_size)

    device = torch.device(args.device)

    # Load model
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer(args.model)
    model = model.to(device)

    # Inject LoRA into visual branch
    lcfg = LoRAConfig(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    replaced = inject_lora_into_openclip_visual(
        model,
        lcfg,
        target=args.lora_target,
        verbose=True,
    )
    model = model.to(device)

    print(f"[LoRA] total replaced linear layers: {replaced}")
    if replaced == 0:
        raise RuntimeError(
            "No visual linear layers were replaced by LoRA. "
            "Please check model architecture compatibility or lora_target setting."
        )

    # Freeze everything, unfreeze only LoRA (+ optional logit_scale)
    mark_only_lora_trainable(model, train_logit_scale=args.train_logit_scale)

    # Datasets
    train_ds = PP2PairDataset(
        jsonl_path=train_jsonl,
        image_dir=img_dir,
        preprocess=preprocess,
        tokenizer=tokenizer,
        prompt_bank_main_path=pb_main,
        prompt_bank_train_aug_path=pb_aug,
        prompt_mode="train",
        prompt_k=1,
        seed=args.seed,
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

    concepts = train_ds.concepts
    print("Concepts:", concepts)

    per_concept = args.per_concept
    auto_bs = len(concepts) * per_concept
    batch_size = auto_bs if args.batch_size == 0 else args.batch_size
    if batch_size != auto_bs:
        raise ValueError(
            f"For BalancedBatchSampler, batch_size must equal len(concepts)*per_concept = {auto_bs}, got {batch_size}"
        )

    print(f"Train samples: {len(train_ds)} | Full val samples: {len(val_ds)}")
    print(f"Steps/epoch: {args.steps_per_epoch} | Train batch: {batch_size} ({per_concept} per concept)")

    # Fixed fast validation subset
    if args.fast_val_size <= 0:
        raise ValueError("--fast_val_size must be > 0 for lightweight validation")

    if args.fast_val_size >= len(val_ds):
        fast_val_ds = val_ds
        print(f"[FAST VAL] using full val set because fast_val_size >= len(val_ds): {len(fast_val_ds)}")
    else:
        g = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(val_ds), generator=g).tolist()[:args.fast_val_size]
        fast_val_ds = Subset(val_ds, indices)
        print(f"[FAST VAL] using fixed subset: {len(fast_val_ds)} / {len(val_ds)}")

    # Train loader
    sampler = BalancedBatchSampler(
        dataset=train_ds,
        concepts=concepts,
        per_concept=per_concept,
        steps_per_epoch=args.steps_per_epoch,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=pp2_collate_fn,
    )

    fast_val_loader = DataLoader(
        fast_val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=pp2_collate_fn,
    )

    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    trainable_n = count_trainable_params(model)
    print("Trainable params:", trainable_n)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    # Logging
    log_dir = root / args.log_dir
    log_csv = log_dir / "train_log.csv"
    log_png = log_dir / "loss_curve.png"

    fieldnames = [
        "epoch", "global_step", "step_in_epoch",
        "train_loss", "lr",
        "val_macro_avg",
        "val_livelier", "val_more beautiful", "val_more boring",
        "val_more depressing", "val_safer", "val_wealthier",
    ]
    logger = CSVLogger(log_csv, fieldnames=fieldnames)
    print(f"[LOG] writing -> {log_csv}")

    # Saving
    save_dir = root / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    best_fast_macro = -1.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, total=args.steps_per_epoch, desc=f"epoch {epoch}/{args.epochs}")

        running = 0.0

        for step, (imgs_pos, imgs_neg, toks, concepts_batch) in enumerate(pbar, start=1):
            imgs_pos = imgs_pos.to(device, non_blocking=True)
            imgs_neg = imgs_neg.to(device, non_blocking=True)
            toks = toks.to(device, non_blocking=True)  # [B,1,ctx]
            toks = toks.squeeze(1)                     # [B,ctx]

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)
                img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)
                txt_feat = F.normalize(model.encode_text(toks), dim=-1)
                loss = pairwise_logistic_loss(model, img_pos_feat, img_neg_feat, txt_feat)

            scaler.scale(loss).backward()

            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            running += loss.item()
            avg_loss = running / step
            pbar.set_postfix(loss=avg_loss)

            if (global_step % args.log_every) == 0:
                lr = optimizer.param_groups[0]["lr"]
                logger.log({
                    "epoch": epoch,
                    "global_step": global_step,
                    "step_in_epoch": step,
                    "train_loss": float(loss.item()),
                    "lr": float(lr),
                })

        # Save epoch checkpoint
        if args.save_every_epoch:
            epoch_ckpt = save_dir / f"epoch{epoch:02d}_lora.pt"
            save_lora_checkpoint(model, lcfg, args, epoch, float("nan"), epoch_ckpt)
            print(f"[CKPT] saved epoch checkpoint -> {epoch_ckpt}")

        # Lightweight validation
        if args.eval_every > 0 and (epoch % args.eval_every == 0):
            print(f"\n[FAST VAL] epoch {epoch}: running lightweight validation ...")
            fast_scores = eval_winrate_k(
                model,
                fast_val_loader,
                device=device,
                use_amp=args.amp,
            )
            fast_macro = float(fast_scores.get("macro_avg", float("nan")))

            print("[FAST VAL] epoch {}: {}".format(
                epoch,
                ", ".join([f"{k}={v:.4f}" for k, v in fast_scores.items()])
            ))

            lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "step_in_epoch": args.steps_per_epoch,
                "train_loss": "",
                "lr": float(lr),
                "val_macro_avg": fast_macro,
            }
            for c in ["livelier", "more beautiful", "more boring", "more depressing", "safer", "wealthier"]:
                row[f"val_{c}"] = float(fast_scores.get(c, float("nan")))
            logger.log(row)

            # Optional: track best on fast val only as a convenience
            if fast_macro > best_fast_macro:
                best_fast_macro = fast_macro
                best_ckpt = save_dir / f"best_fastval_epoch{epoch}_macro{fast_macro:.4f}.pt"
                save_lora_checkpoint(model, lcfg, args, epoch, fast_macro, best_ckpt)
                print(f"[CKPT] saved best FAST-VAL checkpoint -> {best_ckpt}")

                # Usually not recommended during training, but kept optional
                maybe_save_merged(model, args, epoch, fast_macro, save_dir)
        else:
            print(f"\n[FAST VAL] epoch {epoch}: skipped")

    logger.close()
    print(f"\nDone. Best fast-val macro_avg = {best_fast_macro:.4f}")

    try:
        plot_loss_curve(log_csv, log_png)
        print(f"[PLOT] saved -> {log_png}")
    except Exception as e:
        print("[PLOT] failed:", e)


if __name__ == "__main__":
    main()