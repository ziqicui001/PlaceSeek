# lora_utils.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0


class LoRALinear(nn.Module):
    """
    Wrap an nn.Linear with LoRA adapters.

    IMPORTANT:
    - Must expose .weight and .bias attributes because torch.nn.MultiheadAttention
      accesses out_proj.weight/out_proj.bias directly.
    """
    def __init__(self, base: nn.Linear, cfg: LoRAConfig):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        self.cfg = cfg

        in_f = base.in_features
        out_f = base.out_features
        r = cfg.r
        self.scaling = cfg.alpha / r

        self.lora_A = nn.Linear(in_f, r, bias=False)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        self.lora_drop = nn.Dropout(p=cfg.dropout)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.in_features = in_f
        self.out_features = out_f

    # ---- Make it Linear-like for MultiheadAttention ----
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        # x: [*, in_features]
        y = F.linear(x, self.weight, self.bias)  # use weight/bias explicitly
        delta = self.lora_B(self.lora_A(self.lora_drop(x))) * self.scaling
        return y + delta


def _get_parent_module(root: nn.Module, full_name: str) -> tuple[nn.Module, str]:
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_lora_into_openclip_visual(
    model: nn.Module,
    cfg: LoRAConfig,
    target: str = "attn_out_mlp",
    verbose: bool = True,
) -> int:
    """
    OpenCLIP ViT (openai) often uses MultiheadAttention:
      - attn.out_proj is Linear
    and MLP linears (names vary across implementations):
      - mlp.c_fc / mlp.c_proj
      - mlp.fc1 / mlp.fc2
      - sometimes just "c_fc"/"c_proj" under mlp

    target options:
      - "attn_out": only attention out_proj
      - "mlp": only MLP linears
      - "attn_out_mlp": both (recommended)
      - "all_visual_linear": all nn.Linear under visual (largest, not recommended first)
    """
    target = target.lower().strip()
    replaced = 0

    def in_visual(name: str) -> bool:
        return name.startswith("visual.") or ".visual." in name

    def want(name: str) -> bool:
        n = name.lower()
        if not in_visual(name):
            return False

        if target == "all_visual_linear":
            return True

        # attention out proj
        is_attn_out = ("attn" in n) and (n.endswith("out_proj") or n.endswith("out_proj.base") or n.endswith("out_proj.weight") is False) and ("out_proj" in n)

        # more robust: match leaf exactly later
        # mlp linears
        is_mlp = ("mlp" in n) and (n.endswith("c_fc") or n.endswith("c_proj") or n.endswith("fc1") or n.endswith("fc2"))

        if target == "attn_out":
            return ("attn" in n) and n.endswith("out_proj")
        if target == "mlp":
            return is_mlp
        # default: both
        return (("attn" in n) and n.endswith("out_proj")) or is_mlp

    # collect linear module names first
    linear_names = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]

    for n, m in linear_names:
        if not want(n):
            continue
        parent, leaf = _get_parent_module(model, n)
        base = getattr(parent, leaf)
        if not isinstance(base, nn.Linear):
            continue
        setattr(parent, leaf, LoRALinear(base, cfg))
        replaced += 1
        if verbose:
            print(f"[LoRA] replaced: {n}")

    return replaced


def mark_only_lora_trainable(model: nn.Module, train_logit_scale: bool = True) -> None:
    # freeze all
    for p in model.parameters():
        p.requires_grad = False

    # unfreeze LoRA params
    for n, p in model.named_parameters():
        if "lora_A.weight" in n or "lora_B.weight" in n:
            p.requires_grad = True

    # optional: train logit_scale
    if train_logit_scale and hasattr(model, "logit_scale"):
        model.logit_scale.requires_grad = True

#新增保存merged模型
import copy

def merge_lora_linear_module(module: LoRALinear) -> nn.Linear:
    """
    Merge a LoRALinear module into a plain nn.Linear for inference.

    Effective weight:
        W_merged = W_base + scaling * (B @ A)

    Bias stays the same as base.bias.
    """
    assert isinstance(module, LoRALinear)

    base = module.base
    merged = nn.Linear(
        base.in_features,
        base.out_features,
        bias=(base.bias is not None),
    )

    # base weight/bias
    with torch.no_grad():
        merged.weight.copy_(base.weight.data)

        if base.bias is not None:
            merged.bias.copy_(base.bias.data)

        # LoRA delta: [out, r] @ [r, in] -> [out, in]
        delta_w = module.lora_B.weight.data @ module.lora_A.weight.data
        delta_w = delta_w * module.scaling
        merged.weight.add_(delta_w)

    return merged


def merge_lora_weights_inplace(model: nn.Module, verbose: bool = True) -> int:
    """
    Recursively replace all LoRALinear modules in a model with merged nn.Linear modules.
    Returns the number of merged modules.
    """
    replaced = 0

    def _merge_in_module(parent: nn.Module):
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                merged_linear = merge_lora_linear_module(child)
                merged_linear = merged_linear.to(
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                setattr(parent, name, merged_linear)
                replaced += 1
                if verbose:
                    print(f"[MERGE] merged LoRA into: {name}")
            else:
                _merge_in_module(child)

    _merge_in_module(model)
    return replaced


def get_merged_model_copy(model: nn.Module, verbose: bool = True) -> nn.Module:
    """
    Return a deep-copied model where all LoRALinear modules are merged into nn.Linear.
    The original model is not modified.
    """
    model_copy = copy.deepcopy(model)
    n = merge_lora_weights_inplace(model_copy, verbose=verbose)
    if verbose:
        print(f"[MERGE] total merged modules: {n}")
    return model_copy