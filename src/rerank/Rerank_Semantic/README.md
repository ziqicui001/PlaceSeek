# Semantic Rerank

Generic reranking utility for PlaceSeek physical-evidence retrieval outputs.

It can rerank:

- Semantic Grounded ablation results under `8_Ablation_SemanticGrounded/results`.
- Main PlaceSeek pipeline results after the CLIP + DINO + Qwen semantic stage.

## Ranking Logic

The script preserves original rows and adds:

```text
clip_rank
dino_rank
qwen_rank
final_rank
original_rank
semantic_rerank_mode
```

`clip_rank`:

```text
clip_best_view_score desc
```

`dino_rank`:

```text
has_dino_bbox desc
dino_max_score desc
dino_num_boxes desc
clip_best_view_score desc
```

`qwen_rank` / semantic final rank:

```text
qwen label: yes > uncertain > no > missing
qwen_confidence desc
dino_max_score desc
dino_num_boxes desc
clip_best_view_score desc
```

This treats Qwen as a semantic validity gate, DINO as physical evidence strength, and CLIP as the final tie-breaker.

## Single CSV

```powershell
python 3_Rerank/Rerank_Semantic/rerank_semantic.py `
  --input_csv 8_Ablation_SemanticGrounded/results/bench/clip_dino_qwen/ranking.csv `
  --output_csv 8_Ablation_SemanticGrounded/results/bench/clip_dino_qwen/ranking_reranked.csv
```

## Batch Ablation Results

```powershell
python 3_Rerank/Rerank_Semantic/rerank_semantic.py `
  --input_root 8_Ablation_SemanticGrounded/results `
  --output_name ranking_reranked.csv
```

## Force A Final Mode

By default, `--final_mode auto` uses Qwen rank if Qwen columns are present, otherwise DINO rank, otherwise CLIP rank.

You can force a mode:

```powershell
python 3_Rerank/Rerank_Semantic/rerank_semantic.py `
  --input_csv path/to/ranking.csv `
  --final_mode dino
```

Valid modes:

```text
auto
clip
dino
qwen
```
