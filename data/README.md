# Data

## What is here

`svi_index.csv` lists the Google Street View panoramas that make up the Milan
study area: one row per panorama, with its identifier and coordinates. The
paper's corpus is 31,956 locations sampled at 100 m intervals along the road
network, rendered into four perspective views each, for 127,824 images.

This index is the only part of the imagery pipeline that can be published.

## What is not here, and why

**The images themselves.** Google Maps Platform terms of service prohibit
redistributing Street View imagery, so no panorama or rendered view is included
in this repository. Use `svi_index.csv` with the Street View Static API and
your own API key to retrieve the same panoramas, then render four views per
location with `src/data_prep/batch_pano_to_views_4.py`. Faces and license
plates are blurred by the provider before delivery.

**Embeddings and intermediate artifacts.** The OpenCLIP and SigLIP embedding
memmaps, GroundingDINO detections, cropped regions and Qwen3-VL verification
outputs together run to tens of gigabytes. They are not in version control.
Regenerating them from the index is possible with the scripts under `src/`,
but requires a GPU and a Street View quota; contact the authors if you would
rather have the intermediate files directly.

**Place Pulse 2.0.** The affective encoder is trained on third-party pairwise
perception judgments from Dubey et al. (ECCV 2016), obtainable from the
original release. Nothing from it is redistributed here.

## Reproducing without the imagery

Two things can be checked without downloading a single image:

- the retrieval rankings and every reported metric, from `results/` and
  `eval/`, and
- the intent parses and prompt banks, from `queries/parsed/`.

See `docs/reproduce.md` for which claims each path supports.
