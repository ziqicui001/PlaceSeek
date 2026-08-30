# python D:\AAG\PP2\eval_all_model\eval_pp2_compare_all_models.py `
#   --root "D:\AAG\PP2" `
#   --processed_dir "processed_73" `
#   --image_dir "image" `
#   --split "test" `
#   --prompt_bank_main "prompt_bank_main.json" `
#   --prompt_k 3 `
#   --batch_size 16 `
#   --num_workers 0 `
#   --lora_ckpt_b32 "D:\AAG\PP2\checkpoints_lora\best_lora_epoch5_macro0.6519.pt" `
#   --lora_ckpt_l14 "D:\AAG\PP2\merged_models\epoch04_merged_full.pt" `
#   --out_dir "D:\AAG\PP2\eval_all_model\results_compare_all"

from __future__ import annotations

import sys
from pathlib import Path

FILE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FILE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import math
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from pp2_dataset import PP2PairDataset, pp2_collate_fn
from lora_utils import LoRAConfig, inject_lora_into_openclip_visual
from torch.utils.data import DataLoader, Subset


# =========================================================
# Core evaluation
# =========================================================

@torch.no_grad()
def eval_model_on_pairs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc: str = "eval",
) -> dict:
    """
    Returns dict with:
      - concepts: np.array[str] per sample
      - correct : np.array[int] (1 if margin>0 else 0)
      - margin  : np.array[float] (mean over K prompts)
      - per_concept_winrate, per_concept_margin_mean, per_concept_n
      - macro_avg, overall_winrate, overall_margin_mean, n_total
    """
    model.eval()

    concepts_all = []
    correct_all = []
    margin_all = []

    for imgs_pos, imgs_neg, toks, concepts in tqdm(loader, desc=desc, leave=False):
        imgs_pos = imgs_pos.to(device, non_blocking=True)
        imgs_neg = imgs_neg.to(device, non_blocking=True)
        toks = toks.to(device, non_blocking=True)  # [B,K,ctx]

        B, K, ctx = toks.shape

        img_pos_feat = F.normalize(model.encode_image(imgs_pos), dim=-1)  # [B,D]
        img_neg_feat = F.normalize(model.encode_image(imgs_neg), dim=-1)  # [B,D]

        toks_flat = toks.view(B * K, ctx)  # [B*K,ctx]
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


# =========================================================
# Bootstrap CI (stratified by concept)
# =========================================================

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

    idxs = {c: np.where(concepts == c)[0] for c in concept_list}
    sizes = {c: len(idxs[c]) for c in concept_list}
    assert all(sizes[c] > 0 for c in concept_list), f"Some concept has 0 samples: {sizes}"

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


# =========================================================
# McNemar
# =========================================================

def mcnemar_stats(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """
    correct_a/b are 0/1 correctness per sample aligned on same instances.
    a = model_a, b = model_b

    b_count: a correct, b wrong
    c_count: a wrong, b correct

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


# =========================================================
# Dataset / Loader
# =========================================================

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
    max_pairs: int = 0,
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

    if max_pairs is not None and int(max_pairs) > 0:
        n = min(len(ds), int(max_pairs))
        ds = Subset(ds, list(range(n)))
        print(f"[DEBUG] Using subset: first {n} pairs")

    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=pp2_collate_fn,
    )
    return ds, dl


# =========================================================
# Model loaders
# =========================================================

def check_model_available_or_raise(model_name: str, pretrained: str):
    available = set(open_clip.list_pretrained())
    if (model_name, pretrained) not in available:
        msg = [
            f"(model, pretrained) not found in open_clip.list_pretrained(): {(model_name, pretrained)}",
            "You should first verify this pair in your environment."
        ]
        raise RuntimeError("\n".join(msg))


def load_openclip(model_name: str, pretrained: str, device: torch.device):
    check_model_available_or_raise(model_name, pretrained)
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
    """
    Supports two checkpoint formats:
    1) LoRA-only checkpoint:
       {
         "lora_cfg": ...,
         "state_lora": ...
       }

    2) merged full checkpoint:
       a full model.state_dict() already merged into backbone
       OR a dict containing "state_dict" / "model"
    """
    check_model_available_or_raise(model_name, pretrained)

    ckpt = torch.load(ckpt_path, map_location="cpu")

    # --------------------------------------------------
    # Case 1: LoRA-only checkpoint
    # --------------------------------------------------
    if isinstance(ckpt, dict) and "state_lora" in ckpt:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_name)

        lora_cfg_dict = ckpt.get("lora_cfg", {"r": 8, "alpha": 16, "dropout": 0.0})
        cfg = LoRAConfig(**lora_cfg_dict)

        _ = inject_lora_into_openclip_visual(model, cfg, target="attn_out_mlp", verbose=False)
        model = model.to(device)
        model.eval()

        state_lora = ckpt["state_lora"]
        missing, unexpected = model.load_state_dict(state_lora, strict=False)

        matched = sum(1 for k in state_lora.keys() if k in model.state_dict())
        if matched == 0:
            raise RuntimeError(
                f"LoRA ckpt didn't match model state_dict for {model_name}. "
                f"Check backbone / injection target / ckpt."
            )

        print(f"[LoRA-only] {model_name} matched tensors: {matched}/{len(state_lora)}")
        if len(missing) > 0:
            print(f"[LoRA-only] {model_name} missing keys count: {len(missing)}")
        if len(unexpected) > 0:
            print(f"[LoRA-only] {model_name} unexpected keys count: {len(unexpected)}")

        return model, preprocess, tokenizer

    # --------------------------------------------------
    # Case 2: merged full checkpoint
    # --------------------------------------------------
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)

    # possible common wrappers
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_full = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_full = ckpt["model"]
    else:
        state_full = ckpt

    # remove common prefixes if present
    cleaned = {}
    for k, v in state_full.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("model."):
            nk = nk[len("model."):]
        cleaned[nk] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    model = model.to(device)
    model.eval()

    matched = sum(1 for k in cleaned.keys() if k in model.state_dict())
    if matched == 0:
        raise RuntimeError(
            f"Merged/full ckpt didn't match model state_dict for {model_name}. "
            f"Please inspect checkpoint keys."
        )

    print(f"[Merged/full] {model_name} matched tensors: {matched}/{len(cleaned)}")
    if len(missing) > 0:
        print(f"[Merged/full] {model_name} missing keys count: {len(missing)}")
    if len(unexpected) > 0:
        print(f"[Merged/full] {model_name} unexpected keys count: {len(unexpected)}")

    return model, preprocess, tokenizer


def pick_default_siglip() -> tuple[str, str]:
    """
    Pick a SigLIP model/tag from open_clip registry on this machine.
    Preference: larger models first (SO400M > L > B), if available.
    """
    all_pairs = open_clip.list_pretrained()
    siglip_pairs = [(m, p) for (m, p) in all_pairs if "siglip" in m.lower()]
    if not siglip_pairs:
        raise RuntimeError("No SigLIP entries found in open_clip.list_pretrained().")

    def score(name: str) -> int:
        n = name.lower()
        if "so400m" in n:
            return 3
        if "-l-" in n or "vit-l" in n:
            return 2
        if "-b-" in n or "vit-b" in n:
            return 1
        return 0

    siglip_pairs.sort(key=lambda x: score(x[0]), reverse=True)
    return siglip_pairs[0]


def pick_default_eva() -> tuple[str, str]:
    """
    Prefer larger EVA02 entries if available.
    """
    all_pairs = open_clip.list_pretrained()
    eva_pairs = [(m, p) for (m, p) in all_pairs if "eva" in m.lower()]
    if not eva_pairs:
        raise RuntimeError("No EVA/EVA02 entries found in open_clip.list_pretrained().")

    def score(name: str) -> int:
        n = name.lower()
        s = 0
        if "336" in n:
            s += 2
        if "-l-" in n:
            s += 2
        if "eva02" in n:
            s += 1
        return s

    eva_pairs.sort(key=lambda x: score(x[0]), reverse=True)
    return eva_pairs[0]


# =========================================================
# CSV writers
# =========================================================

def build_summary_row(name: str, split: str, prompt_k: int, res: dict, macro_ci: tuple[float, float, float]):
    point, lo, hi = macro_ci
    return {
        "model": name,
        "split": split,
        "prompt_k": prompt_k,
        "n_total": res["n_total"],
        "overall_winrate": res["overall_winrate"],
        "macro_avg": res["macro_avg"],
        "macro_boot_lo95": lo,
        "macro_boot_hi95": hi,
        "overall_margin_mean": res["overall_margin_mean"],
    }


def build_per_rows(name: str, split: str, res: dict, concept_list: list[str]):
    rows = []
    for c in concept_list:
        rows.append({
            "model": name,
            "split": split,
            "concept": c,
            "n_pairs": res["per_concept_n"].get(c, 0),
            "win_rate": res["per_concept_winrate"].get(c, float("nan")),
            "margin_mean": res["per_concept_margin_mean"].get(c, float("nan")),
        })
    rows.append({
        "model": name,
        "split": split,
        "concept": "macro_avg",
        "n_pairs": res["n_total"],
        "win_rate": res["macro_avg"],
        "margin_mean": res["overall_margin_mean"],
    })
    return rows


# =========================================================
# Main
# =========================================================

def main():
    ap = argparse.ArgumentParser()

    # ----- data -----
    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--processed_dir", type=str, default="processed_73")
    ap.add_argument("--image_dir", type=str, default="image")

    # Final report should use TEST, not val/train
    ap.add_argument("--split", type=str, default="test", choices=["val", "test"])

    ap.add_argument("--prompt_bank_main", type=str, default="prompt_bank_main.json")
    ap.add_argument("--prompt_k", type=int, default=3)

    # ----- runtime -----
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="results_compare_all")

    # ----- baseline OpenCLIP -----
    ap.add_argument("--b32_model", type=str, default="ViT-B-32")
    ap.add_argument("--b32_pretrained", type=str, default="openai")

    ap.add_argument("--l14_model", type=str, default="ViT-L-14")
    ap.add_argument("--l14_pretrained", type=str, default="openai")

    # ----- LoRA ckpts -----
    ap.add_argument("--lora_ckpt_b32", type=str, required=True)
    ap.add_argument("--lora_ckpt_l14", type=str, required=True)

    # ----- EVA -----
    ap.add_argument("--eva_model", type=str, default="")
    ap.add_argument("--eva_pretrained", type=str, default="")

    # ----- SigLIP -----
    ap.add_argument("--siglip_model", type=str, default="")
    ap.add_argument("--siglip_pretrained", type=str, default="")

    # ----- debug subset -----
    ap.add_argument(
        "--max_pairs",
        type=int,
        default=0,
        help="If >0, only evaluate the first N pairs from the selected split for debugging."
    )

    args = ap.parse_args()

    root = Path(args.root).resolve()
    processed_dir = root / args.processed_dir
    image_dir = root / args.image_dir
    jsonl = processed_dir / f"pairs_{args.split}.jsonl"
    prompt_bank_main = root / args.prompt_bank_main
    ckpt_b32 = Path(args.lora_ckpt_b32).resolve()
    ckpt_l14 = Path(args.lora_ckpt_l14).resolve()

    assert jsonl.exists(), f"Missing {jsonl}"
    assert image_dir.exists(), f"Missing {image_dir}"
    assert prompt_bank_main.exists(), f"Missing {prompt_bank_main}"
    assert ckpt_b32.exists(), f"Missing {ckpt_b32}"
    assert ckpt_l14.exists(), f"Missing {ckpt_l14}"

    if not args.siglip_model or not args.siglip_pretrained:
        m, p = pick_default_siglip()
        args.siglip_model = args.siglip_model or m
        args.siglip_pretrained = args.siglip_pretrained or p

    if not args.eva_model or not args.eva_pretrained:
        m, p = pick_default_eva()
        args.eva_model = args.eva_model or m
        args.eva_pretrained = args.eva_pretrained or p

    device = torch.device(args.device)
    out_dir = Path(args.out_dir).resolve() if Path(args.out_dir).is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("ROOT:", root)
    print("JSONL:", jsonl)
    print("IMG_DIR:", image_dir)
    print("PROMPT_BANK_MAIN:", prompt_bank_main)
    print("SPLIT:", args.split)
    print("device:", device)
    print("prompt_k:", args.prompt_k)
    print("batch_size:", args.batch_size)
    print("max_pairs:", args.max_pairs)
    print("SigLIP:", args.siglip_model, "|", args.siglip_pretrained)
    print("EVA:", args.eva_model, "|", args.eva_pretrained)

    # ---------------------------------------------------------
    # Define models to compare
    # ---------------------------------------------------------
    model_specs = [
        {
            "name": "openclip_ViT-B-32_baseline",
            "loader": "openclip",
            "model_name": args.b32_model,
            "pretrained": args.b32_pretrained,
            "ckpt": None,
        },
        {
            "name": "openclip_ViT-B-32_finetuned_lora",
            "loader": "openclip_lora",
            "model_name": args.b32_model,
            "pretrained": args.b32_pretrained,
            "ckpt": ckpt_b32,
        },
        {
            "name": "openclip_ViT-L-14_baseline",
            "loader": "openclip",
            "model_name": args.l14_model,
            "pretrained": args.l14_pretrained,
            "ckpt": None,
        },
        {
            "name": "openclip_ViT-L-14_finetuned_lora",
            "loader": "openclip_lora",
            "model_name": args.l14_model,
            "pretrained": args.l14_pretrained,
            "ckpt": ckpt_l14,
        },
        {
            "name": f"eva_baseline__{args.eva_model}__{args.eva_pretrained}",
            "loader": "openclip",
            "model_name": args.eva_model,
            "pretrained": args.eva_pretrained,
            "ckpt": None,
        },
        {
            "name": f"siglip_baseline__{args.siglip_model}__{args.siglip_pretrained}",
            "loader": "openclip",
            "model_name": args.siglip_model,
            "pretrained": args.siglip_pretrained,
            "ckpt": None,
        },
    ]

    all_results = {}
    concept_ref = None
    concept_list = None
    successful_specs = []

    # ---------------------------------------------------------
    # Evaluate each model
    # ---------------------------------------------------------
    for spec in model_specs:
        print(f"\n=== Evaluating {spec['name']} ===")

        model = None
        dl = None
        preprocess = None
        tokenizer = None

        try:
            if spec["loader"] == "openclip":
                model, preprocess, tokenizer = load_openclip(
                    spec["model_name"], spec["pretrained"], device
                )
            elif spec["loader"] == "openclip_lora":
                model, preprocess, tokenizer = load_openclip_lora_finetuned(
                    spec["model_name"], spec["pretrained"], spec["ckpt"], device
                )
            else:
                raise ValueError(f"Unknown loader: {spec['loader']}")

            _, dl = build_dataset_and_loader(
                jsonl=jsonl,
                image_dir=image_dir,
                preprocess=preprocess,
                tokenizer=tokenizer,
                prompt_bank_main=prompt_bank_main,
                prompt_k=args.prompt_k,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
                seed=args.seed,
                max_pairs=args.max_pairs,
            )

            res = eval_model_on_pairs(model, dl, device, desc=spec["name"])

            if concept_ref is None:
                concept_ref = res["concepts"]
                concept_list = sorted(list(set(concept_ref.tolist())))
            else:
                if not np.array_equal(concept_ref, res["concepts"]):
                    raise RuntimeError(
                        f"Concept/sample order mismatch for {spec['name']}. "
                        "Check dataset determinism and loader settings."
                    )

            all_results[spec["name"]] = res
            successful_specs.append(spec)

            # -------------------------------------------------
            # Save intermediate results immediately
            # -------------------------------------------------
            single_summary = pd.DataFrame([{
                "model": spec["name"],
                "split": args.split,
                "prompt_k": args.prompt_k,
                "n_total": res["n_total"],
                "overall_winrate": res["overall_winrate"],
                "macro_avg": res["macro_avg"],
                "overall_margin_mean": res["overall_margin_mean"],
            }])
            single_summary.to_csv(
                out_dir / f"tmp_summary__{spec['name']}.csv",
                index=False
            )

            single_per_rows = []
            for c in concept_list:
                single_per_rows.append({
                    "model": spec["name"],
                    "split": args.split,
                    "concept": c,
                    "n_pairs": res["per_concept_n"].get(c, 0),
                    "win_rate": res["per_concept_winrate"].get(c, float("nan")),
                    "margin_mean": res["per_concept_margin_mean"].get(c, float("nan")),
                })

            pd.DataFrame(single_per_rows).to_csv(
                out_dir / f"tmp_per_concept__{spec['name']}.csv",
                index=False
            )

            tmp_sample_rows = []
            for i in range(len(res["concepts"])):
                tmp_sample_rows.append({
                    "sample_idx": i,
                    "concept": res["concepts"][i],
                    "correct": int(res["correct"][i]),
                    "margin": float(res["margin"][i]),
                })

            pd.DataFrame(tmp_sample_rows).to_csv(
                out_dir / f"tmp_per_sample__{spec['name']}.csv",
                index=False
            )

            print(f"[Saved intermediate] {spec['name']}")

        except Exception as e:
            print(f"\n[ERROR] Failed on model: {spec['name']}")
            print(f"[ERROR] {type(e).__name__}: {e}")

        finally:
            if dl is not None:
                del dl
            if model is not None:
                del model
            if preprocess is not None:
                del preprocess
            if tokenizer is not None:
                del tokenizer
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if len(successful_specs) == 0:
        raise RuntimeError("No model finished successfully. Check earlier errors.")

    # ---------------------------------------------------------
    # metrics_summary.csv
    # ---------------------------------------------------------
    summary_rows = []
    for spec in successful_specs:
        name = spec["name"]
        res = all_results[name]
        macro_ci = stratified_bootstrap_macro_ci(
            concepts=concept_ref,
            correct=res["correct"],
            concept_list=concept_list,
            n_boot=int(args.bootstrap),
            seed=int(args.seed),
        )
        summary_rows.append(
            build_summary_row(name, args.split, args.prompt_k, res, macro_ci)
        )

    metrics_summary = pd.DataFrame(summary_rows)
    metrics_summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    # ---------------------------------------------------------
    # per_concept.csv
    # ---------------------------------------------------------
    per_rows = []
    for spec in successful_specs:
        name = spec["name"]
        res = all_results[name]
        per_rows.extend(build_per_rows(name, args.split, res, concept_list))

    per_concept = pd.DataFrame(per_rows)
    per_concept.to_csv(out_dir / "per_concept.csv", index=False)

    # ---------------------------------------------------------
    # pairwise_comparisons.csv
    # Only among successful models
    # ---------------------------------------------------------
    pairwise_rows = []
    if len(successful_specs) >= 2:
        for spec_a, spec_b in combinations(successful_specs, 2):
            name_a = spec_a["name"]
            name_b = spec_b["name"]
            res_a = all_results[name_a]
            res_b = all_results[name_b]

            delta_point, delta_lo, delta_hi = stratified_bootstrap_delta_macro_ci(
                concepts=concept_ref,
                correct_a=res_a["correct"],
                correct_b=res_b["correct"],
                concept_list=concept_list,
                n_boot=int(args.bootstrap),
                seed=int(args.seed),
            )
            mcn = mcnemar_stats(res_a["correct"], res_b["correct"])

            pairwise_rows.append({
                "model_a": name_a,
                "model_b": name_b,
                "split": args.split,
                "prompt_k": args.prompt_k,
                "macro_a": res_a["macro_avg"],
                "macro_b": res_b["macro_avg"],
                "delta_macro_b_minus_a": delta_point,
                "delta_macro_lo95": delta_lo,
                "delta_macro_hi95": delta_hi,
                "mcnemar_b_count": mcn["b"],
                "mcnemar_c_count": mcn["c"],
                "mcnemar_chi2_cc": mcn["chi2_cc"],
                "mcnemar_p": mcn["p"],
                "n_total": res_a["n_total"],
            })

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df.to_csv(out_dir / "pairwise_comparisons.csv", index=False)

    # ---------------------------------------------------------
    # per_sample_predictions.csv
    # ---------------------------------------------------------
    sample_rows = []
    n = len(concept_ref)
    for i in range(n):
        row = {
            "sample_idx": i,
            "concept": concept_ref[i],
        }
        for spec in successful_specs:
            name = spec["name"]
            row[f"{name}__correct"] = int(all_results[name]["correct"][i])
            row[f"{name}__margin"] = float(all_results[name]["margin"][i])
        sample_rows.append(row)

    per_sample_df = pd.DataFrame(sample_rows)
    per_sample_df.to_csv(out_dir / "per_sample_predictions.csv", index=False)

    # ---------------------------------------------------------
    # failed_models.csv
    # ---------------------------------------------------------
    successful_names = set(s["name"] for s in successful_specs)
    failed_rows = []
    for spec in model_specs:
        if spec["name"] not in successful_names:
            failed_rows.append({
                "model": spec["name"],
                "status": "failed",
            })
    pd.DataFrame(failed_rows).to_csv(out_dir / "failed_models.csv", index=False)

    # ---------------------------------------------------------
    # Terminal summary
    # ---------------------------------------------------------
    print("\nSaved:")
    print(" -", out_dir / "metrics_summary.csv")
    print(" -", out_dir / "per_concept.csv")
    print(" -", out_dir / "pairwise_comparisons.csv")
    print(" -", out_dir / "per_sample_predictions.csv")
    print(" -", out_dir / "failed_models.csv")

    print("\n[SUCCESSFUL MODELS]")
    for spec in successful_specs:
        print(" -", spec["name"])

    print("\n[SUMMARY]")
    if len(metrics_summary) > 0:
        print(metrics_summary.sort_values("macro_avg", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()