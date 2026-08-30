# Perception adaptation on Place Pulse 2.0

The training run behind the Affective Alignment Module. OpenCLIP ViT-L/14 is
adapted with LoRA on pairwise human perception judgments, which is what lets
the encoder score abstract qualities like "safe" or "lively" better than an
off-the-shelf dual encoder.

Every hyper-parameter is in `configs/lora_pp2.yaml`, read back from the adapter
checkpoint and the training log rather than retyped from the paper.

## What each file does

| File | Role |
|---|---|
| `train_pp2_lora_image_only_vitl14.py` | the training loop |
| `lora_utils.py` | LoRA injection, freezing, and merge — hand-rolled, not `peft` |
| `pp2_dataset.py` | PP2 comparison pairs, prompt sampling |
| `balanced_sampler.py` | draws equal numbers of pairs per perception concept |
| `train_logging.py` | CSV logging and the loss curve |
| `merge_one_lora_checkpoint_vitl14.py` | folds the adapter into base weights |
| `evaluate_one_lora_checkpoint_vitl14.py` | win rate for one checkpoint |
| `eval_pp2_compare_all_models.py` | the adapted model against four baselines |
| `eval_baseline*.py` | single-baseline entry points |
| `prompt_bank_main.json` | prompts used at evaluation |
| `prompt_bank_train_aug.json` | prompt augmentation used during training |
| `splits/image_ids_*.txt` | image ids in each split |

## How it trains

LoRA goes into the visual tower only, on each block's attention output
projection and both MLP linears — 144 adapter tensors, 9 MB total. Everything
else including the text encoder is frozen, so zero-shot text retrieval is
unaffected.

Each batch is balanced across the six PP2 concepts, and the loss is a pairwise
logistic on the similarity margin between the winning and losing image of a
comparison, scaled by the CLIP logit scale:

```
loss = -logsigmoid(logit_scale * (sim_pos - sim_neg))
```

Five epochs of 200 steps, AdamW at a constant 5e-5, weight decay 0.05, gradient
clipping at 1.0, seed 42. Epoch 4 was selected on a 2,000-pair fast validation
subset (0.6847 macro win rate, against 0.6801 at epoch 5).

## Results

On the held-out test split, 29,878 pairs with 3-prompt ensembling:

| Model | Macro win rate |
|---|---|
| EVA02-L-14-336 | 0.5058 |
| OpenCLIP ViT-B-32 | 0.5259 |
| OpenCLIP ViT-L-14 | 0.5283 |
| SigLIP SO400M-14 | 0.5309 |
| **ViT-L-14 + LoRA (ours)** | **0.6569** |

Full tables, including per-concept breakdowns and bootstrap intervals, are in
`results/pp2_winrate/`.

## Running it

These scripts expect to sit at the root of a standalone PP2 project with
`processed_73/` and `image/` beside them, which is not the layout here. Pass
`--root` explicitly, and note that the pair files and PP2 imagery are not
redistributed — see `docs/known-gaps.md`.

```bash
python train_pp2_lora_image_only_vitl14.py \
  --root /path/to/pp2 --processed_dir processed_73 --image_dir image \
  --amp --epochs 5 --steps_per_epoch 200 --lr 5e-5 \
  --save_every_epoch
```
