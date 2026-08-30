from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


@dataclass
class PromptBank:
    prompts: Dict[str, List[str]]

    @staticmethod
    def load(path: str | Path) -> "PromptBank":
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        # normalize keys + ensure list[str]
        norm = {}
        for k, v in data.items():
            kk = str(k).strip().lower()
            vv = [str(x).strip() for x in v]
            norm[kk] = vv
        return PromptBank(norm)

    def get_list(self, concept: str) -> List[str]:
        c = str(concept).strip().lower()
        if c not in self.prompts or len(self.prompts[c]) == 0:
            # fallback
            return [f"a {c} street"]
        return self.prompts[c]


class PP2PairDataset(Dataset):
    """
    Reads jsonl with fields:
      - concept (str)
      - img_pos (image_id)
      - img_neg (image_id)

    Images at: image_dir/<image_id>.jpg

    Prompt handling:
      - prompt_mode="train": randomly sample ONE prompt from train_aug bank for each sample
      - prompt_mode="eval": deterministically use first K prompts from main bank (K=prompt_k),
                            returns token tensor of shape [K, ctx_len]
      - For training convenience, train also returns tokens shape [1, ctx_len]
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        image_dir: str | Path,
        preprocess,
        tokenizer,
        prompt_bank_main_path: str | Path,
        prompt_bank_train_aug_path: Optional[str | Path] = None,
        prompt_mode: str = "train",     # "train" or "eval"
        prompt_k: int = 1,              # used in eval; also returns [1, ctx] in train
        seed: int = 42,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.image_dir = Path(image_dir)
        self.preprocess = preprocess
        self.tokenizer = tokenizer

        self.samples = self._load_jsonl(self.jsonl_path)
        self.concepts = sorted({s["concept"] for s in self.samples})

        self.prompt_bank_main = PromptBank.load(prompt_bank_main_path)
        self.prompt_bank_train_aug = PromptBank.load(prompt_bank_train_aug_path) if prompt_bank_train_aug_path else self.prompt_bank_main

        self.prompt_mode = prompt_mode.lower().strip()
        assert self.prompt_mode in ("train", "eval"), "prompt_mode must be 'train' or 'eval'"

        self.prompt_k = int(prompt_k)
        assert self.prompt_k >= 1, "prompt_k must be >= 1"

        self._g = torch.Generator()
        self._g.manual_seed(int(seed))

    @staticmethod
    def _load_jsonl(path: Path) -> List[dict]:
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("concept") is None or obj.get("img_pos") is None or obj.get("img_neg") is None:
                    continue
                out.append({
                    "concept": str(obj["concept"]).strip().lower(),
                    "img_pos": str(obj["img_pos"]).strip(),
                    "img_neg": str(obj["img_neg"]).strip(),
                })
        return out

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, image_id: str) -> Image.Image:
        p = self.image_dir / f"{image_id}.jpg"
        if not p.exists():
            raise FileNotFoundError(f"Missing image: {p}")
        return Image.open(p).convert("RGB")

    def _select_prompts(self, concept: str) -> List[str]:
        concept = str(concept).strip().lower()

        if self.prompt_mode == "train":
            plist = self.prompt_bank_train_aug.get_list(concept)
            idx = torch.randint(low=0, high=len(plist), size=(1,), generator=self._g).item()
            return [plist[idx]]  # one prompt for training

        # eval: deterministic first K from main bank
        plist = self.prompt_bank_main.get_list(concept)
        k = self.prompt_k
        if len(plist) >= k:
            return plist[:k]
        # if fewer than k, cycle (deterministic)
        reps = (k + len(plist) - 1) // len(plist)
        expanded = (plist * reps)[:k]
        return expanded

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        concept = s["concept"]

        img_pos = self.preprocess(self._load_image(s["img_pos"]))
        img_neg = self.preprocess(self._load_image(s["img_neg"]))

        prompts = self._select_prompts(concept)
        toks = self.tokenizer(prompts)  # [K, ctx_len] tensor (open_clip tokenizer supports list[str])

        return img_pos, img_neg, toks, concept


def pp2_collate_fn(batch):
    """
    Batch items: (img_pos, img_neg, toks[K,ctx], concept)
    Returns:
      imgs_pos: [B,3,H,W]
      imgs_neg: [B,3,H,W]
      toks:     [B,K,ctx]
      concepts: list[str]
    """
    imgs_pos, imgs_neg, toks, concepts = zip(*batch)
    imgs_pos = torch.stack(imgs_pos, dim=0)
    imgs_neg = torch.stack(imgs_neg, dim=0)
    toks = torch.stack(toks, dim=0)
    return imgs_pos, imgs_neg, toks, list(concepts)