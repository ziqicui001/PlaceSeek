# eval_pp2_all_metrics.py
# python eval_pp2_all_metrics.py --split test --processed_dir processed_73 --image_dir image --prompt_bank_main prompt_bank
#得到D:\AAG\PP2\results\per_concept.csv 这个csv


from __future__ import annotations

import argparse
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from pp2_dataset import PP2PairDataset, pp2_collate_fn
from lora_utils import LoRAConfig, inject_lora_into_openclip_visual


# ---------- core evaluation ----------

@torch.no_grad()
def eval_model_on_pairs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Returns dict with:
      - concepts: list[str] per sample
      - correct : np.array[int] (1 if margin>0 else 0)
      - margin  : np.array[float] (mean over K prompts)
      - per_concept_winrate, per_concept_margin_mean, per_concept_n
      - macro_avg, overall_winrate, overall_margin_mean, n_total
    """
    model.eval()

    concepts_all = []
    correct_all = []
    margin_all = []

    for imgs_pos, imgs_neg, toks, concepts in tqdm(loader, desc="eval", leave=False):
        imgs_pos = imgs_pos.to(device, non_blocking=True)
        imgs_neg = imgs_neg.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)  # [B,K,ctx]

        B, K, ctx = toks.shape

        img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)  # [B,D]
        img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)  # [B,D]

        toks_flat = toks.view(B * K, ctx)
        txt_feat = F.normalize(model.encode_text(toks_flat), dim=-1).view(B, K, -1)  # [B,K,D]

        sim_pos = (txt_feat * img_pos_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]
        sim_neg = (txt_feat * img_neg_feat.unsqueeze(1)).sum(dim=-1)  # [B,K]

        margin = (sim_pos - sim_neg).mean(dim=1)  # [B]
        correct = (margin > 0).to(torch.int32)

        concepts_all.extend([str(c) for c in concepts])
        correct_all.extend(correct.cpu().tolist())
        margin_all.extend(margin.detach().cpu().tolist())

    concepts_all = np.array(concepts_all, dtype=object)
    correct_all = np.array(correct_all, dtype=np.int32)
    margin_all = np.array(margin_all, dtype=np.float32)

    # per concept stats
    per_concept_n = {}
    per_concept_win = {}
    per_concept_margin = {}
    for c in sorted(set(concepts_all.tolist())):
        mask = (concepts_all == c)
        n = int(mask.sum())
        per_concept_n[c] = n
        per_concept_win[c] = float(correct_all[mask].mean()) if n > 0 else float("nan")
        per_concept_margin[c] = float(margin_all[mask].mean()) if n > 0 else float("nan")

    macro_avg = float(np.mean([per_concept_win[c] for c in sorted(per_concept_win.keys())]))
    overall_winrate = float(correct_all.mean()) if len(correct_all) else float("nan")
    overall_margin_mean = float(margin_all.mean()) if len(margin_all) else float("nan")

    return {
        "concepts": concepts_all,
        "correct": correct_all,
        "margin": margin_all,
        "per_concept_n": per_concept_n,
        "per_concept_winrate": per_concept_win,
        "per_concept_margin_mean": per_concept_margin,
        "macro_avg": macro_avg,
        "overall_winrate": overall_winrate,
        "overall_margin_mean": overall_margin_mean,
        "n_total": int(len(correct_all)),
    }


# ---------- bootstrap CI (stratified by concept) ----------

def stratified_bootstrap_macro_ci(
    concepts: np.ndarray,
    correct: np.ndarray,
    concept_list: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Stratified bootstrap over pairs: within each concept, sample with replacement same size.
    Returns: (point_est_macro, lo95, hi95)
    """
    rng = np.random.default_rng(seed)

    # indices per concept
    idxs = {c: np.where(concepts == c)[0] for c in concept_list}
    sizes = {c: len(idxs[c]) for c in concept_list}
    assert all(sizes[c] > 0 for c in concept_list), f"Some concept has 0 samples: {sizes}"

    # point estimate
    per = [correct[idxs[c]].mean() for c in concept_list]
    point = float(np.mean(per))

    boots = np.empty(n_boot, dtype=np.float32)
    for b in range(n_boot):
        per_b = []
        for c in concept_list:
            sel = rng.choice(idxs[c], size=sizes[c], replace=True)
            per_b.append(correct[sel].mean())
        boots[b] = float(np.mean(per_b))

    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return point, lo, hi


def stratified_bootstrap_delta_macro_ci(
    concepts: np.ndarray,
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    concept_list: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Paired stratified bootstrap for delta macro: (B - A).
    Returns: (delta_point, lo95, hi95)
    """
    rng = np.random.default_rng(seed)
    idxs = {c: np.where(concepts == c)[0] for c in concept_list}
    sizes = {c: len(idxs[c]) for c in concept_list}
    assert all(sizes[c] > 0 for c in concept_list)

    # point estimate
    per_a = [correct_a[idxs[c]].mean() for c in concept_list]
    per_b = [correct_b[idxs[c]].mean() for c in concept_list]
    delta_point = float(np.mean(per_b) - np.mean(per_a))

    boots = np.empty(n_boot, dtype=np.float32)
    for i in range(n_boot):
        per_da = []
        per_db = []
        for c in concept_list:
            sel = rng.choice(idxs[c], size=sizes[c], replace=True)
            per_da.append(correct_a[sel].mean())
            per_db.append(correct_b[sel].mean())
        boots[i] = float(np.mean(per_db) - np.mean(per_da))

    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    return delta_point, lo, hi


# ---------- McNemar (df=1 chi-square approx, p=erfc(sqrt(x/2))) ----------

def mcnemar_stats(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    correct_a/b are 0/1 correctness per sample aligned on same instances.
    a=baseline, b=finetuned in your use case.

    b_count: baseline correct, finetuned wrong
    c_count: baseline wrong, finetuned correct
    chi2 with continuity correction:
        (|b-c|-1)^2 / (b+c)
    p-value for df=1: erfc(sqrt(chi2/2))
    """
    a = correct_a.astype(np.int32)
    b = correct_b.astype(np.int32)
    assert a.shape == b.shape

    b_count = int(np.sum((a == 1) & (b == 0)))
    c_count = int(np.sum((a == 0) & (b == 1)))
    n = b_count + c_count

    if n == 0:
        return {"b": b_count, "c": c_count, "chi2_cc": 0.0, "p": 1.0}

    chi2_cc = ((abs(b_count - c_count) - 1.0) ** 2) / n
    p = math.erfc(math.sqrt(chi2_cc / 2.0))
    return {"b": b_count, "c": c_count, "chi2_cc": float(chi2_cc), "p": float(p)}


# ---------- model loaders ----------

def build_dataset_and_loader(
    jsonl: Path,
    image_dir: Path,
    preprocess,
    tokenizer,
    prompt_bank_main: Path,
    prompt_k: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int = 42,
):
    ds = PP2PairDataset(
        jsonl_path=jsonl,
        image_dir=image_dir,
        preprocess=preprocess,
        tokenizer=tokenizer,
        prompt_bank_main_path=prompt_bank_main,
        prompt_bank_train_aug_path=None,
        prompt_mode="eval",
        prompt_k=prompt_k,
        seed=seed,
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=pp2_collate_fn,
    )
    return ds, dl


def load_openclip(model_name: str, pretrained: str, device: torch.device):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()
    return model, preprocess, tokenizer


def load_openclip_lora_finetuned(
    model_name: str,
    pretrained: str,
    ckpt_path: Path,
    device: torch.device,
):
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    lora_cfg_dict = ckpt.get("lora_cfg", {"r": 8, "alpha": 16, "dropout": 0.0})
    cfg = LoRAConfig(**lora_cfg_dict)

    _ = inject_lora_into_openclip_visual(model, cfg, target="attn_out_mlp", verbose=False)
    model = model.to(device)
    model.eval()

    state_lora = ckpt["state_lora"]
    model.load_state_dict(state_lora, strict=False)

    # sanity: ensure some LoRA tensors exist on model
    matched = sum(1 for k in state_lora.keys() if k in model.state_dict())
    if matched == 0:
        raise RuntimeError("LoRA ckpt didn't match model state_dict. Check injection target and ckpt.")
    print(f"[LoRA] matched tensors: {matched}/{len(state_lora)}")

    return model, preprocess, tokenizer


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--processed_dir", type=str, default="processed_73")
    ap.add_argument("--image_dir", type=str, default="image")
    ap.add_argument("--split", type=str, default="test", choices=["val", "test"])

    ap.add_argument("--prompt_bank_main", type=str, default="prompt_bank_main.json")
    ap.add_argument("--prompt_k", type=int, default=3)

    ap.add_argument("--batch_size", type=int, default=60)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--b32_model", type=str, default="ViT-B-32")
    ap.add_argument("--l14_model", type=str, default="ViT-L-14")
    ap.add_argument("--pretrained", type=str, default="openai")

    ap.add_argument("--lora_ckpt_b32", type=str, required=True)

    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--out_dir", type=str, default="results")

    args = ap.parse_args()

    root = Path(args.root).resolve()
    processed_dir = root / args.processed_dir
    image_dir = root / args.image_dir
    jsonl = processed_dir / f"pairs_{args.split}.jsonl"
    prompt_bank_main = root / args.prompt_bank_main
    ckpt_b32 = (root / args.lora_ckpt_b32).resolve()

    assert jsonl.exists(), f"Missing {jsonl}"
    assert image_dir.exists(), f"Missing {image_dir}"
    assert prompt_bank_main.exists(), f"Missing {prompt_bank_main}"
    assert ckpt_b32.exists(), f"Missing {ckpt_b32}"

    device = torch.device(args.device)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("ROOT:", root)
    print("JSONL:", jsonl)
    print("IMG_DIR:", image_dir)
    print("PB_MAIN:", prompt_bank_main)
    print("SPLIT:", args.split)
    print("device:", device)

    # concept list is fixed to your 6 dimensions (from your dataset sanity check)
    # We'll infer from evaluated data to avoid mismatch.
    # ---------------------------------------------------------

    # 1) baseline B/32
    b32_base, pre_b32, tok_b32 = load_openclip(args.b32_model, args.pretrained, device)
    _, dl_b32 = build_dataset_and_loader(
        jsonl, image_dir, pre_b32, tok_b32, prompt_bank_main,
        args.prompt_k, args.batch_size, args.num_workers, device, seed=args.seed
    )
    res_b32_base = eval_model_on_pairs(b32_base, dl_b32, device)

    # 2) finetuned B/32 (LoRA)
    b32_ft, pre_b32_ft, tok_b32_ft = load_openclip_lora_finetuned(
        args.b32_model, args.pretrained, ckpt_b32, device
    )
    _, dl_b32_ft = build_dataset_and_loader(
        jsonl, image_dir, pre_b32_ft, tok_b32_ft, prompt_bank_main,
        args.prompt_k, args.batch_size, args.num_workers, device, seed=args.seed
    )
    res_b32_ft = eval_model_on_pairs(b32_ft, dl_b32_ft, device)

    # 3) baseline L/14
    l14_base, pre_l14, tok_l14 = load_openclip(args.l14_model, args.pretrained, device)
    _, dl_l14 = build_dataset_and_loader(
        jsonl, image_dir, pre_l14, tok_l14, prompt_bank_main,
        args.prompt_k, args.batch_size, args.num_workers, device, seed=args.seed
    )
    res_l14_base = eval_model_on_pairs(l14_base, dl_l14, device)

    # Ensure alignment for paired tests (baseline vs finetuned must be same order)
    # PP2PairDataset should be deterministic; we still verify:
    if not np.array_equal(res_b32_base["concepts"], res_b32_ft["concepts"]):
        raise RuntimeError("Concept order mismatch between baseline B32 and finetuned B32. Check dataset determinism.")
    concepts = res_b32_base["concepts"]
    concept_list = sorted(list(set(concepts.tolist())))

    # ---------- bootstrap CI ----------
    boot = int(args.bootstrap)
    seed = int(args.seed)

    b32_base_macro, b32_base_lo, b32_base_hi = stratified_bootstrap_macro_ci(
        concepts, res_b32_base["correct"], concept_list, n_boot=boot, seed=seed
    )
    b32_ft_macro, b32_ft_lo, b32_ft_hi = stratified_bootstrap_macro_ci(
        concepts, res_b32_ft["correct"], concept_list, n_boot=boot, seed=seed
    )
    l14_base_macro, l14_base_lo, l14_base_hi = stratified_bootstrap_macro_ci(
        concepts, res_l14_base["correct"], concept_list, n_boot=boot, seed=seed
    )

    delta_point, delta_lo, delta_hi = stratified_bootstrap_delta_macro_ci(
        concepts,
        res_b32_base["correct"],
        res_b32_ft["correct"],
        concept_list,
        n_boot=boot,
        seed=seed,
    )

    # ---------- McNemar (baseline B32 vs finetuned B32) ----------
    mcn_overall = mcnemar_stats(res_b32_base["correct"], res_b32_ft["correct"])
    mcn_per = []
    for c in concept_list:
        mask = (concepts == c)
        m = mcnemar_stats(res_b32_base["correct"][mask], res_b32_ft["correct"][mask])
        mcn_per.append({"scope": "per_concept", "concept": c, **m, "n_pairs": int(mask.sum())})
    mcn_overall_row = {"scope": "overall", "concept": "__all__", **mcn_overall, "n_pairs": int(len(concepts))}

    # ---------- write CSVs ----------
    # summary csv: 1 row per model
    summary_rows = []
    def add_summary(name: str, res: dict, macro_ci: tuple[float, float, float]):
        point, lo, hi = macro_ci
        summary_rows.append({
            "model": name,
            "split": args.split,
            "prompt_k": args.prompt_k,
            "n_total": res["n_total"],
            "overall_winrate": res["overall_winrate"],
            "macro_avg": res["macro_avg"],
            "macro_boot_lo95": lo,
            "macro_boot_hi95": hi,
            "overall_margin_mean": res["overall_margin_mean"],
        })

    add_summary("openclip_ViT-B-32_baseline", res_b32_base, (b32_base_macro, b32_base_lo, b32_base_hi))
    add_summary("openclip_ViT-B-32_finetuned_lora", res_b32_ft, (b32_ft_macro, b32_ft_lo, b32_ft_hi))
    add_summary("openclip_ViT-L-14_baseline", res_l14_base, (l14_base_macro, l14_base_lo, l14_base_hi))

    metrics_summary = pd.DataFrame(summary_rows)
    metrics_summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    # per concept csv: rows = model x concept
    per_rows = []
    def add_per(name: str, res: dict):
        for c in concept_list:
            per_rows.append({
                "model": name,
                "split": args.split,
                "concept": c,
                "n_pairs": res["per_concept_n"].get(c, 0),
                "win_rate": res["per_concept_winrate"].get(c, float("nan")),
                "margin_mean": res["per_concept_margin_mean"].get(c, float("nan")),
            })
        per_rows.append({
            "model": name,
            "split": args.split,
            "concept": "macro_avg",
            "n_pairs": res["n_total"],
            "win_rate": res["macro_avg"],
            "margin_mean": res["overall_margin_mean"],
        })

    add_per("openclip_ViT-B-32_baseline", res_b32_base)
    add_per("openclip_ViT-B-32_finetuned_lora", res_b32_ft)
    add_per("openclip_ViT-L-14_baseline", res_l14_base)

    per_concept = pd.DataFrame(per_rows)
    per_concept.to_csv(out_dir / "per_concept.csv", index=False)

    # delta CI csv (macro delta only)
    delta_df = pd.DataFrame([{
        "delta_name": "finetuned_B32_minus_baseline_B32",
        "split": args.split,
        "prompt_k": args.prompt_k,
        "delta_macro_point": delta_point,
        "delta_macro_lo95": delta_lo,
        "delta_macro_hi95": delta_hi,
        "bootstrap_n": boot,
    }])
    delta_df.to_csv(out_dir / "delta_ci.csv", index=False)

    # mcnemar csv
    mcn_df = pd.DataFrame([mcn_overall_row] + mcn_per)
    mcn_df.to_csv(out_dir / "mcnemar.csv", index=False)

    print("\nSaved:")
    print(" -", out_dir / "metrics_summary.csv")
    print(" -", out_dir / "per_concept.csv")
    print(" -", out_dir / "delta_ci.csv")
    print(" -", out_dir / "mcnemar.csv")

    # print quick terminal summary
    print("\n[SUMMARY]")
    print(metrics_summary.to_string(index=False))
    print("\n[DELTA macro] finetuned_B32 - baseline_B32:")
    print(delta_df.to_string(index=False))
    print("\n[McNemar overall] baseline_B32 vs finetuned_B32:")
    print(pd.DataFrame([mcn_overall_row]).to_string(index=False))


if __name__ == "__main__":
    main()