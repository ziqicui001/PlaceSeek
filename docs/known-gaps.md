# Known gaps

Things the paper states that this repository does not fully support, and the
places where the paper and the recorded runs disagree. Keeping the list
explicit is more useful than letting a reader discover the holes one directory
at a time.

## The paper's LoRA learning rate does not match the run

Section 2.3 says "LoRA uses a learning rate of $10^{-4}$ and batch size 60."
The training log disagrees on the learning rate: all 105 logged steps across
five epochs record `5e-05`, and there is no scheduler anywhere in the training
loop, so the rate never changed. The evidence is in
`results/pp2_winrate/train_log.csv`, column `lr`.

`configs/lora_pp2.yaml` records 5e-5. The paper text is what needs correcting.

## The batch size cannot be confirmed either way

Batches are class-balanced: `BalancedBatchSampler` draws `per_concept` examples
from each of the six PP2 concepts, so the batch is always `6 * per_concept`.
The paper's 60 implies `per_concept 10`; the invocation documented at the top
of `train_pp2_lora_image_only_vitl14.py` uses `per_concept 4`, which gives 24.

That documented invocation agrees with the log on learning rate, epoch count
and steps per epoch, which is weak evidence for 24. But the run arguments were
never saved to the checkpoint, and `per_concept` leaves no trace in the log, so
neither value can be confirmed. `configs/lora_pp2.yaml` marks it unresolved
rather than guessing.

## The paper names the wrong intent parser

Section 2.1 states that intent parsing uses ChatGPT-4o and cites the GPT-4o
system card. The released parses disagree: all thirteen `parsed_intent.json`
files under `queries/parsed/`, covering every one of the ten evaluation
queries, record `"model": "gpt-4.1"`, and `gpt-4.1` is also the default in
`src/intent/parse_queries_v2.py`. No run used a GPT-4o model.

`configs/models.yaml` records `gpt-4.1` because that is what the evidence
supports. The paper text is the thing that needs correcting.

## Model weights are not released

Two artifacts exist and neither is currently published:

- the LoRA adapter, `epoch04_lora.pt`, 9.0 MB — small enough to commit directly
- the merged full model, `epoch04_merged_full.pt`, 1.6 GB

Without one of them, three rows of Table 1 cannot be reproduced: FT-CLIP,
PlaceSeek w/o SGM, and the full model. Training from scratch is possible with
the code in `src/aam/train_pp2/`, but the unresolved batch size above means a
retrained encoder would not exactly match the released numbers.

## Place Pulse pair files are not redistributed

`src/aam/train_pp2/splits/` gives the image ids in each split, but the pair
files that pair them with vote outcomes (`pairs_{train,val,test}.jsonl`,
9–206 MB) are derived Place Pulse 2.0 data and are not included here. Rebuild
them from the original PP2 release, or ask the authors.

The consequence is that the 65.7% test-split win rate can be inspected in
`results/pp2_winrate/metrics_summary.csv` but not recomputed from this
repository alone.

## GroundingDINO checkpoint variant is unrecorded

`configs/models.yaml` pins every other model exactly, but the specific
GroundingDINO checkpoint (`groundingdino_swint_ogc` or otherwise) does not
appear in any script or output. Detection thresholds are known; the weights are
not.

## Scripts still assume the original workspace layout

The pipeline scripts were written against a flat research workspace with
directories named `1.1_retrieval_Openclip`, `7_QueryTasks`, `3_Rerank` and so
on, and several resolve paths as `REPO_ROOT / "7_QueryTasks" / ...`. The
training code under `src/aam/train_pp2/` similarly expects to sit at the root
of a separate PP2 project with `processed_73/` and `image/` beside it. None of
this matches the layout here, so most scripts need their input and output roots
passed explicitly. Every script exposes flags for it; none has been re-pointed
at the new tree.

## Nothing runs end to end without imagery

Every stage from coarse retrieval onward needs the 127,824 rendered views,
which cannot be redistributed. `data/README.md` explains how to rebuild them
from `data/svi_index.csv`, but that needs a Street View quota and a GPU. What
can be checked without imagery is limited to the ranked lists, the human
ratings and the metric computation.

## Intermediate artifacts are out of band

GroundingDINO detections, cropped regions and Qwen3-VL verification CSVs are
tens of gigabytes and are not in version control. Available from the authors on
request.

## The demo serves images that are not in the repository

`demo/` expects a `static/` directory of street-view thumbnails, excluded for
the licensing reason above. Running it locally therefore renders the map and
the rankings but not the imagery. The hosted instance at
<https://placeseek-map-production-51f3.up.railway.app> has them.
