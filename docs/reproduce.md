# Reproducing

Three levels, depending on how much compute and data access you have. Start at
the top; each level is a superset of the one above.

## 1. Verify the reported numbers (no GPU, no imagery, minutes)

The ranked lists and the human ratings are both in this repository, so every
metric in Table 1 can be recomputed from scratch:

```bash
pip install numpy pandas matplotlib openpyxl
python eval/scripts/run_evaluation.py
```

This reads `results/per_query_top20/` together with the annotations under
`eval/`, applies the aggregation rule from the paper (majority of three out of
five, graded relevance as the mean rating within the majority category) and
writes the metrics. Compare against `results/main_table.csv`.

`eval/scripts/build_three_annotator_gt.py` recomputes the Fleiss' κ values, and
`eval/scripts/build_final_dashboard.py` produces the per-query physical and
affective breakdowns quoted in the Results section.

## 2. Re-run ranking from cached evidence (no GPU, needs intermediate files)

Given the per-term Qwen3-VL verification CSVs, the two ranking stages are pure
table operations and rerunning them exercises every constant in
`configs/pipeline.yaml`:

```bash
# hard physical gate plus rule-aware physical score
python src/rerank/Rerank_Semantic/rerank_physical_rules.py --all_queries --mode m5

# perception-informed reranking within the verified set
python src/rerank/Rerank_Affective/rerank_physical_affective.py --query_id A1 --mode m5
```

The verification CSVs are not in version control because of their size; see
`docs/known-gaps.md`. Both scripts take `--query_id` using the workspace
identifiers in `queries/queries.csv`, not the paper's labels.

## 3. Run the full pipeline (GPU, Street View quota, days)

```
data/svi_index.csv
  └─ src/data_prep/batch_pano_to_views_4.py      fetch panoramas, render 4 views
     └─ src/sgm/coarse_clip/encode_openclip_vitl14.py     embed the corpus
        └─ src/intent/parse_queries_v2.py                 parse the query
           └─ src/sgm/coarse_clip/run_clip_prompt.py      top 1% per term
              └─ src/sgm/grounding_dino/M5_DINO_on_views.py    localize
                 └─ src/sgm/mllm_verify/run_qwen_query.py      verify crops
                    └─ src/rerank/Rerank_Semantic/...          physical gate
                       └─ src/aam/affective_query.py           affective score
                          └─ src/rerank/Rerank_Affective/...   final ranking
                             └─ src/select_top20/                for annotation
```

Prerequisites beyond `requirements.txt`:

- a Google Street View Static API key with enough quota for 31,956 panoramas
- GroundingDINO installed from source (see `requirements.txt`)
- an OpenAI API key for intent parsing, supplied through the environment and
  never committed
- the LoRA-adapted OpenCLIP checkpoint, which is currently unavailable — the
  affective stage cannot be run today, see `docs/known-gaps.md`

Every fixed constant these scripts use is in `configs/pipeline.yaml`, and each
block there names the script it was read from.

## Retraining the perception encoder

The LoRA adaptation on Place Pulse 2.0 is independent of the street-view
pipeline and needs only PP2 imagery and a GPU:

```bash
cd src/aam/train_pp2
python train_pp2_lora_image_only_vitl14.py --root /path/to/pp2 --amp \
  --epochs 5 --steps_per_epoch 200 --lr 5e-5 --save_every_epoch
python eval_pp2_compare_all_models.py     # adapted model vs four baselines
```

`src/aam/train_pp2/README.md` explains the setup, and every hyper-parameter is
in `configs/lora_pp2.yaml`. Two caveats: the PP2 pair files are not
redistributed here, and the batch size used for the released checkpoint is
unresolved, so a retrained encoder may not exactly match the reported 65.7%.

## Baselines

The four comparison methods are independent entry points, each embedding the
corpus and ranking by similarity to the full query:

| Paper name | Script |
|---|---|
| CLIP | `src/baselines/clip/run_m1_queries.py` |
| FT-CLIP | `src/baselines/ft_clip/run_m2_queries.py` |
| SigLIP | `src/baselines/siglip/run_b1_queries.py` |
| VQA (Qwen3) | `src/baselines/vqa_qwen3/run_m3_queries.py` |
