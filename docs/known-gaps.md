# Known gaps

Things the paper states that this repository does not yet fully support.
Keeping the list explicit is more useful than letting a reader discover the
holes one directory at a time.

## LoRA training is not included

The paper reports that adapting OpenCLIP ViT-L/14 with LoRA on Place Pulse 2.0
raises the macro-average pairwise win rate to 65.7%. The released pipeline
loads the resulting checkpoint (`epoch04_merged_full.pt`, LoRA already merged
into the base weights) but the training script that produced it is not in this
repository, and neither is the checkpoint itself.

The consequence is concrete: `configs/lora_pp2.yaml` records the learning rate
and batch size from the paper and infers four epochs from the checkpoint name,
but rank, alpha, dropout, target modules, optimizer, schedule, loss
formulation, data split and seed are all marked `TODO`. Nobody can currently
reproduce the adapted encoder, and therefore nobody can reproduce the AAM
component or the FT-CLIP baseline from scratch.

Resolving this means adding the training script and publishing the checkpoint,
then replacing every `TODO` in `configs/lora_pp2.yaml`.

## The 65.7% win-rate evaluation is not reproducible

The held-out PP2 comparison against four vision-language baselines is reported
in one sentence of the paper. The script that computed it, the test split, and
the per-dimension numbers behind the macro-average are all missing. Follows
directly from the gap above.

## The paper names the wrong intent parser

Section 2.1 states that intent parsing uses ChatGPT-4o and cites the GPT-4o
system card. The released parses disagree: all thirteen `parsed_intent.json`
files under `queries/parsed/`, covering every one of the ten evaluation
queries, record `"model": "gpt-4.1"`, and `gpt-4.1` is also the default in
`src/intent/parse_queries_v2.py`. No run used a GPT-4o model.

`configs/models.yaml` records `gpt-4.1` because that is what the evidence
supports. The paper text is the thing that needs correcting.

## Model variants are underspecified

`configs/models.yaml` pins Qwen3-VL and OpenCLIP exactly, but three entries are
still `TODO`: the GroundingDINO checkpoint variant, the SigLIP SO400M
Hugging Face identifier, and the GPT-4o snapshot and temperature used for
intent parsing. Results are sensitive to all three, and "GPT-4o" without a
snapshot date is not reproducible in practice.

## Scripts still assume the original workspace layout

The pipeline scripts were written against a flat research workspace with
directories named `1.1_retrieval_Openclip`, `7_QueryTasks`, `3_Rerank` and so
on, and several resolve paths as `REPO_ROOT / "7_QueryTasks" / ...`. Those
defaults do not match the layout of this repository, so most scripts need their
input and output roots passed explicitly on the command line. Every script
exposes flags for this; none of them has been re-pointed at the new tree yet.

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
