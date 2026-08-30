# Paper to artifact

The conference version is four pages, so most parameters, prompts and
intermediate results were removed from it. This page is the index back: every
specific claim, constant and figure in the paper, and where in this repository
it comes from.

Section numbers refer to the SIGSPATIAL '26 paper.

## Framework (Section 2)

| Paper says | Value | Artifact |
|---|---|---|
| Intent parser is ChatGPT-4o with a task-specific prompt | actually `gpt-4.1` | `prompts/intent_parser.md`, `src/intent/parse_queries_v2.py` — the paper names the wrong model, see `docs/known-gaps.md` |
| Parser returns physical evidence, affective preferences, activities, constraints, each with a source label | — | `queries/parsed/*/parsed_intent.json` |
| Requiredness levels | must-have, more-better, less-better, not-exist | `queries/parsed/*/prompt_banks/physical/rules.txt` |
| The intent parser prompt itself is "omitted for space" | — | `prompts/intent_parser.md` (full text) |
| Output schema shown in Appendix D is illustrative, not a real parse | — | `queries/parsed/A2/parsed_intent.json` (the actual AO2 parse) |

### Semantic Grounding Module (Section 2.2)

| Paper says | Value | Artifact |
|---|---|---|
| Encoder for coarse filtering | OpenCLIP ViT-L/14 | `configs/models.yaml` → `openclip_vit_l14` |
| Score is the mean of the top two prompt–image cosines | — | `src/sgm/coarse_clip/run_clip_prompt.py` |
| Candidate set is the top 1% of the score distribution | 99th percentile of a 3,000-panorama baseline sample | `configs/pipeline.yaml` → `coarse_filter` |
| GroundingDINO localizes regions | box 0.35, text 0.25 | `configs/pipeline.yaml` → `object_grounding` |
| Qwen3-VL verifies each cropped region | `Qwen/Qwen3-VL-2B-Instruct`, greedy, 180 new tokens | `configs/models.yaml`, `prompts/qwen3vl_verification.txt` |
| Fusion weight η | 0.65 MLLM / 0.35 detector | `configs/pipeline.yaml` → `presence_score` |
| MLLM label scores | yes 1, uncertain 0.5, otherwise 0 | `configs/pipeline.yaml` → `label_scores` |
| Must-have and not-exist terms form a hard gate | must-have needs an explicit yes | `configs/pipeline.yaml` → `hard_gate` |
| Soft preferences aggregate into a rule-aware physical score | — | `src/rerank/Rerank_Semantic/rerank_physical_rules.py` |

### Affective Alignment Module (Section 2.3)

| Paper says | Value | Artifact |
|---|---|---|
| LoRA adapters on the image encoder, text encoder frozen | r=8, α=16, dropout 0, on `attn.out_proj` + `mlp.c_fc` + `mlp.c_proj` | `configs/lora_pp2.yaml`, `src/aam/train_pp2/lora_utils.py` |
| Supervision is Place Pulse 2.0, six dimensions | safer, livelier, more beautiful, wealthier, more depressing, more boring | `configs/lora_pp2.yaml` → `supervision` |
| LoRA learning rate and batch size | actually 5e-5; batch unresolved | `results/pp2_winrate/train_log.csv` — the paper's 1e-4 is wrong, see `docs/known-gaps.md` |
| Adapted model reaches 65.7% macro-average win rate vs 50.6–53.1% | 0.6569 vs 0.5058–0.5309 | `results/pp2_winrate/metrics_summary.csv` |
| Terms are represented by PP2 axis projection plus direct prompt similarity | — | `src/aam/M4M5_rerank_abstract_projection.py` |
| Final weights (ω_phys, ω_aff, ω_clip) | (0.65, 0.25, 0.10) | `configs/pipeline.yaml` → `final_ranking` |
| Ties broken by raw affective then CLIP similarity | — | `configs/pipeline.yaml` → `tie_break` |

### Appendix A constants

| Paper says | Value | Artifact |
|---|---|---|
| Box-count normalization, log(1+n)/log(1+5) | saturation 5 | `configs/pipeline.yaml` → `box_count_saturation` |
| Box-area normalization, min(a/0.25, 1) | saturation 0.25 | `configs/pipeline.yaml` → `box_area_saturation` |
| Detector weights (α₁, α₂, α₃) | (0.45, 0.25, 0.30) | `configs/pipeline.yaml` → `detector_weights` |
| Forbidden term violated above fused score | 0.45 | `configs/pipeline.yaml` → `not_exist_violation_threshold` |
| Physical rule score weights | 0.45 / 0.20 / 0.20 / 0.20 / 0.10, renormalized over active components | `configs/pipeline.yaml` → `physical_rule_score` |
| Missing affective scores filled with 0 before normalization | — | `configs/pipeline.yaml` → `missing_affective_value` |

Each of these was read back out of the script named in
`configs/pipeline.yaml`, not retyped from the paper, so the config and the code
that produced the results cannot silently disagree.

## Experimental setup (Section 3)

| Paper says | Value | Artifact |
|---|---|---|
| 31,956 locations, four directions, 127,824 images, 100 m spacing, Milan | — | `data/svi_index.csv`, `data/README.md` |
| Ten diagnostic queries across four intent types | — | `queries/queries.csv` |
| "The full set with intent labels is in the repository" | — | `queries/queries.csv` and `queries/README.md` |
| Four baselines: CLIP, FT-CLIP, SigLIP SO400M, VQA (Qwen3) | — | `src/baselines/{clip,ft_clip,siglip,vqa_qwen3}/` |
| Five annotators rate the top 20 per method–query pair, blind and shuffled | — | `eval/annotation-protocol.md`, `eval/annotation_tool/` |
| Match scored 1–4; 3–4 counts as a match; majority needs 3 of 5 | — | `eval/scripts/build_three_annotator_gt.py` |
| Fleiss' κ 0.522 / 0.631 / 0.430 over 903 pairs | — | same script |
| nDCG gain g = max(r − 2, 0) | — | `eval/scripts/metrics.py` |

## Results (Section 4)

| Paper element | Artifact |
|---|---|
| Table 1, all rows and cutoffs | `results/main_table.csv`, regenerated by `eval/scripts/run_evaluation.py` |
| Element-level SGM test, 73.3 → 80.0 → 88.9 | `results/element_ablation.csv`, `eval/ablation_elements/` |
| Per-query physical and affective breakdowns, including MI1 | `eval/scripts/build_final_dashboard.py` |
| Figure 3 (pipeline diagram) | not in this repository; see the paper |
| Figure 6 (geolocated top-5 maps) | `demo/`, live at <https://placeseek-map-production-51f3.up.railway.app> |
| Appendix B, prompt-bank summary for all ten queries | `queries/parsed/*/prompt_banks/` |
| Appendix C, per-query component heatmaps | `eval/scripts/plots.py` |
| Appendix D, Qwen3-VL verification prompt | `prompts/qwen3vl_verification.txt` |

## Prompt banks by query

Appendix B summarizes prompt-bank families in prose. The literal prompts are
one file per term:

- physical — `queries/parsed/<id>/prompt_banks/physical/<term>_prompts.txt`
- affective — `queries/parsed/<id>/prompt_banks/affective/<term>_prompts.txt`
- rules — `queries/parsed/<id>/prompt_banks/physical/rules.txt`

with `<id>` the workspace identifier from `queries/queries.csv`. For example
Appendix B's AO2 row, "Greenery (must); bench / public seating (must; inferred
from reading outdoors)", is `queries/parsed/A2/prompt_banks/physical/`.
