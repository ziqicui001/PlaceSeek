# merge_one_lora_checkpoint_vitl14.py
#
# 用法示例：
# python .\train_ViTL14\merge_one_lora_checkpoint_vitl14.py `
#   --root . `
#   --checkpoint checkpoints_lora_vitl14\epoch04_lora.pt `
#   --out_path merged_models\epoch04_merged_full.pt
#
# 如果想 merge epoch05：
# python .\train_ViTL14\merge_one_lora_checkpoint_vitl14.py `
#   --root . `
#   --checkpoint checkpoints_lora_vitl14\epoch05_lora.pt `
#   --out_path merged_models\epoch05_merged_full.pt

from __future__ import annotations

import os
import sys
from pathlib import Path
import argparse
import torch
import open_clip

# 允许 Windows 下 OpenMP 重复加载，避免退出时报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 让脚本能从项目根目录导入模块
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lora_utils import (
    LoRAConfig,
    inject_lora_into_openclip_visual,
    get_merged_model_copy,
)


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--checkpoint", type=str, required=True, help="LoRA checkpoint path, e.g. checkpoints_lora_vitl14\\epoch04_lora.pt")
    ap.add_argument("--out_path", type=str, required=True, help="Output merged model path")
    ap.add_argument("--device", type=str, default="cpu", help="Recommended: cpu")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ckpt_path = root / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    out_path = root / args.out_path if not Path(args.out_path).is_absolute() else Path(args.out_path)

    print("ROOT:", root)
    print("CKPT:", ckpt_path, ckpt_path.exists())
    print("OUT :", out_path)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device)

    # 1) Load LoRA checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")

    model_name = ckpt["model"]
    pretrained = ckpt["pretrained"]
    lora_cfg = LoRAConfig(**ckpt["lora_cfg"])
    lora_target = ckpt.get("lora_target", "attn_out_mlp")

    print("model:", model_name)
    print("pretrained:", pretrained)
    print("lora_target:", lora_target)
    print("saved_epoch:", ckpt.get("epoch"))
    print("saved_macro_avg:", ckpt.get("macro_avg"))

    # 2) Load base model
    model, _, _ = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
    )
    model = model.to(device)

    # 3) Inject LoRA structure
    replaced = inject_lora_into_openclip_visual(
        model,
        lora_cfg,
        target=lora_target,
        verbose=True,
    )
    if replaced == 0:
        raise RuntimeError("No LoRA layers were injected. Please check architecture / lora_target.")

    # 4) Load LoRA weights
    missing, unexpected = model.load_state_dict(ckpt["state_lora"], strict=False)

    print(f"[LOAD] missing keys: {len(missing)}")
    print(f"[LOAD] unexpected keys: {len(unexpected)}")
    if len(unexpected) > 0:
        print("[LOAD] unexpected sample:", unexpected[:10])

    model.eval()

    # 5) Merge LoRA into base weights
    print("[MERGE] merging LoRA weights into full model ...")
    merged_model = get_merged_model_copy(model, verbose=True)
    merged_model = merged_model.to("cpu")
    merged_model.eval()

    # 6) Save merged full model
    ensure_parent(out_path)
    torch.save(
        {
            "epoch": ckpt.get("epoch"),
            "macro_avg": ckpt.get("macro_avg"),
            "model": model_name,
            "pretrained": pretrained,
            "state_dict": merged_model.state_dict(),
            "source_lora_checkpoint": str(ckpt_path),
        },
        out_path,
    )

    print(f"[SAVED] merged full model -> {out_path}")


if __name__ == "__main__":
    main()