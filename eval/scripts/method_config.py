"""Method rank-column discovery and display labels."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    rank_col: str
    score_col: str | None
    label: str


LABEL_ALIASES = {
    "overall": ["overall_match", "human_overall_label"],
    "physical": ["physical_match", "human_physical_label"],
    "affective": ["affective_match", "human_affective_label"],
}


def resolve_label_column(df: pd.DataFrame, kind: str) -> str:
    for col in LABEL_ALIASES[kind]:
        if col in df.columns:
            return col
    raise ValueError(f"No {kind} label column found. Tried: {LABEL_ALIASES[kind]}")


def format_method_label(rank_col: str) -> str:
    """Turn e.g. m1_clip_rank -> M1 CLIP."""
    stem = rank_col[: -len("_rank")] if rank_col.endswith("_rank") else rank_col
    parts = stem.split("_")
    out: list[str] = []
    for part in parts:
        if re.fullmatch(r"[mb]\d+", part, flags=re.IGNORECASE):
            out.append(part.upper())
        elif part.lower() in {"clip", "siglip", "qwen", "rerank", "finetuned", "semantic", "affective", "placeseek"}:
            _known = {"clip": "CLIP", "siglip": "SigLIP", "qwen": "Qwen"}
            out.append(_known.get(part.lower(), part.capitalize()))
        else:
            out.append(part.upper() if len(part) <= 3 else part.capitalize())
    return " ".join(out)


def discover_methods(df: pd.DataFrame, rank_suffix: str = "_rank") -> list[MethodSpec]:
    specs: list[MethodSpec] = []
    for col in df.columns:
        if not col.endswith(rank_suffix):
            continue
        method_id = col[: -len(rank_suffix)]
        score_col = f"{method_id}_score"
        specs.append(
            MethodSpec(
                method_id=method_id,
                rank_col=col,
                score_col=score_col if score_col in df.columns else None,
                label=format_method_label(col),
            )
        )
    specs.sort(key=lambda s: s.label.lower())
    return specs
