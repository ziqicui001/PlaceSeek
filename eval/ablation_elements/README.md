# Semantic Grounded Module Ablation

This folder runs the PlaceSeek physical-element ablation for the Semantic Grounded Module.

It compares three retrieval pipelines:

1. `clip_only`: OpenCLIP prompt-bank retrieval.
2. `clip_dino`: OpenCLIP candidates plus GroundingDINO physical evidence detection.
3. `clip_dino_qwen`: CLIP + DINO plus Qwen3-VL verification on DINO crop evidence.

## Folder Layout

```text
8_Ablation_SemanticGrounded/
  prompts/physical/      # physical element prompt banks
  configs/               # experiment paths and parameters
  scripts/               # runners and evaluation utilities
  results/               # generated retrieval outputs
  annotations/           # manual annotation sheets
  metrics/               # Precision@K summaries
```

Each element writes results as:

```text
results/<element>/clip_only/ranking.csv
results/<element>/clip_dino/ranking.csv
results/<element>/clip_dino_qwen/ranking.csv
```

## Quick Debug Run

Run only a small number of rows first:

```powershell
python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench tree --methods all --max_rows 20 --qwen_limit 20
```

Run only CLIP retrieval:

```powershell
python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench tree --methods clip_only
```

Reuse existing stage outputs when continuing an interrupted run:

```powershell
python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench --methods all --reuse_existing
```

## Full Run

```powershell
python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --methods all
```

Before a full run, check `configs/ablation_config.json`, especially:

- DINO config and weights paths.
- Qwen model name or local model path.
- CLIP embedding paths.

## Manual Annotation

After retrieval, generate the top-k annotation sheet:

```powershell
python 8_Ablation_SemanticGrounded/scripts/make_annotation_sheet.py --top_k 20
```

Fill `annotations/semantic_grounded_annotation_sheet.csv` using:

```text
1 = not match
2 = may not match
3 = probably match
4 = absolutely match
```

## Precision Summary

After annotation:

```powershell
python 8_Ablation_SemanticGrounded/scripts/summarize_precision.py --k_values 5 10 20
```

The summary is written to:

```text
metrics/precision_summary.csv
```

By default, labels `3` and `4` count as positive matches.
