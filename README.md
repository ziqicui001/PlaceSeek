# PlaceSeek

**Human-Centered Geospatial Retrieval of Urban Outdoor Places via Semantic Grounding and Affective Alignment**

Ziqi Cui (University of British Columbia) · Shangyu Lou (UC Santa Barbara & San Diego State University)
SIGSPATIAL '26, Riverside, CA

[Paper](https://doi.org/10.1145/3841645.3843054) ·
[Extended version](https://arxiv.org/abs/2608.24133) ·
[Interactive map](https://placeseek-map-production-51f3.up.railway.app)

---

People look for urban outdoor places by what they can do there and how the
place feels, not by category. PlaceSeek maps a natural-language query to
geolocated street-view imagery by splitting it into two kinds of sub-intent. A
**Semantic Grounding Module** checks whether a candidate image actually
contains the physical evidence the intended activity needs — coarse
OpenCLIP retrieval, then GroundingDINO localization, then Qwen3-VL
verification of each cropped region. An **Affective Alignment Module** then
reranks the physically valid candidates with an OpenCLIP encoder LoRA-adapted
on human urban-perception judgments.

Over 31,956 street-view locations in Milan and ten diagnostic queries rated by
five annotators, PlaceSeek reaches 88.0% Precision@5 and 0.920 nDCG@5.

| Method | Mean match@5 | Precision@5 | nDCG@5 | Precision@20 |
|---|---|---|---|---|
| CLIP | 2.43 | 46.0% | 0.650 | 50.5% |
| FT-CLIP | 2.75 | 62.0% | 0.774 | 56.0% |
| SigLIP | 2.92 | 72.0% | 0.825 | 66.0% |
| VQA (Qwen3) | 2.93 | 74.0% | 0.884 | 61.5% |
| PlaceSeek w/o SGM | — | 38.0% | 0.466 | 46.5% |
| PlaceSeek w/o AAM | — | 88.0% | 0.914 | 74.5% |
| **PlaceSeek** | **3.39** | **88.0%** | **0.920** | **89.5%** |

Removing the grounding module costs more than half the precision, while
removing affective reranking mostly costs ordering quality — physical evidence
establishes validity, perception refines the ranking among already-valid
results.

## Start here

The conference paper is four pages, so parameters, prompts and per-query
results were cut from it and live here instead.
**[`docs/paper-to-artifact.md`](docs/paper-to-artifact.md)** is the index back:
every constant, claim and figure in the paper, and the file it comes from.

Three other entry points:

- [`configs/pipeline.yaml`](configs/pipeline.yaml) — every fixed parameter in
  one place, each block naming the script it was read back from
- [`docs/reproduce.md`](docs/reproduce.md) — what can be rerun with no GPU, with
  cached evidence, or from raw imagery
- [`docs/known-gaps.md`](docs/known-gaps.md) — what the paper claims that this
  repository does not yet support, LoRA training above all

## Layout

```
configs/     fixed parameters, LoRA settings, exact model identifiers
prompts/     intent parser, prompt-bank expander, Qwen3-VL verification
queries/     the ten evaluation queries and their parsed intent structures
src/
  intent/      query -> structured retrieval specification (LLM parser)
  sgm/         coarse CLIP retrieval, GroundingDINO, Qwen3-VL verification
  aam/         PP2 axis projection and affective scoring
    train_pp2/   LoRA adaptation of OpenCLIP on human perception judgments
  rerank/      hard physical gate, rule-aware scoring, final fusion
  baselines/   CLIP, FT-CLIP, SigLIP, VQA (Qwen3)
  data_prep/   panorama to four perspective views
eval/        annotation protocol, rating tool, metrics, element-level ablation
results/     per-query top-20 rankings and the aggregate tables
data/        street-view index (identifiers and coordinates only)
demo/        the interactive map application
```

## Query identifiers

The paper labels queries `AO1`–`PO2` by intent type; the code and every
intermediate file use an older scheme, `A1`–`P4`. `queries/queries.csv` maps
between them. Check it before searching for a paper query in the code —
`MI1` appears nowhere on disk, it is `A4`.

## Data

No Google Street View imagery is included; redistribution is not permitted
under the Maps Platform terms. `data/svi_index.csv` gives the panorama
identifiers and coordinates so the same corpus can be retrieved from the
provider, and `src/data_prep/` renders the four views per location.
Embeddings, detections and verification outputs run to tens of gigabytes and
are available from the authors on request. See
[`data/README.md`](data/README.md).

What is here and needs no imagery: the ranked lists, the human ratings, and the
scripts that turn them into every number in the paper.

## Install

```bash
pip install -r requirements.txt
```

GroundingDINO installs from source rather than PyPI; the command is in
`requirements.txt`. API keys for OpenAI and Street View are read from the
environment and must never be committed — see `.gitignore`.

## License

Code under [MIT](LICENSE). Queries, annotations, results and the street-view
index under [CC BY 4.0](LICENSE-DATA). Third-party models and Place Pulse 2.0
remain under their own terms.

## Citation

```bibtex
@inproceedings{cui2026placeseek,
  title     = {PlaceSeek: Human-Centered Geospatial Retrieval of Urban Outdoor
               Places via Semantic Grounding and Affective Alignment},
  author    = {Cui, Ziqi and Lou, Shangyu},
  booktitle = {Proceedings of the 34th ACM International Conference on Advances
               in Geographic Information Systems (SIGSPATIAL '26)},
  year      = {2026},
  doi       = {10.1145/3841645.3843054}
}
```

## Acknowledgements

We thank the five annotators. Perceptual supervision comes from Place Pulse 2.0
(Dubey et al., ECCV 2016).
