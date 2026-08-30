# Results

## Per-query rankings

`per_query_top20/all_queries_m5_final_ranking_top20.csv` is the artifact the
paper's footnote refers to as full per-query results: the top-20 ranked views
returned by every method for every one of the ten queries, with the score
components that produced each rank. Use `queries/queries.csv` to translate the
paper's query labels (`AO1`, `MI1`, …) into the `A1` / `M2` / `P4` identifiers
that appear in these files.

`per_query_top20/all_queries_m5_final_ranking_top20_method_summary.csv`
aggregates the same rows by method.

## Aggregate tables

`main_table.csv` and `element_ablation.csv` are the numbers printed in the
paper, transcribed here so they can be read and diffed without a PDF. They are
not the source of truth: both are produced by `eval/scripts/run_evaluation.py`
from the ranked lists plus the human ratings, and that script is what should be
re-run if anything is in doubt.

`main_table.csv` covers Table 1 — four baselines, two ablations and the full
model, at cutoffs 5, 10 and 20. Mean match is left blank for the two ablations
because it was not computed for them, matching the dashes in the paper.

`element_ablation.csv` covers the element-level test in which nine common
street-view elements are used directly as queries, isolating the contribution
of each SGM stage. Per-element detail lives in
`eval/ablation_elements/metrics/`.

## Numbers reported only in prose

Some results appear in the text rather than a table. Their provenance:

| Claim | Where it comes from |
|---|---|
| Top-5 physical match 3.63, affective match 3.41 | `eval/scripts/build_final_dashboard.py` |
| Margin over strongest baseline: 0.29 physical, 0.44 affective | same |
| MI1 hardest at 40.0% Precision@5, physical 3.31 vs affective 2.67 | same, per-query breakdown |
| 100% Precision@5 on six of ten tasks, best or tied on eight | same |
| Fleiss' kappa 0.522 overall, 0.631 physical, 0.430 affective, over 903 pairs | `eval/scripts/build_three_annotator_gt.py` |
| AAM pairwise win rate 65.7% vs 50.6–53.1% baselines | `pp2_winrate/metrics_summary.csv` |

## Perception adaptation

`pp2_winrate/` holds the Place Pulse 2.0 evaluation behind the AAM.
`metrics_summary.csv` is the test-split comparison against four baselines that
the paper condenses into one sentence, `per_concept.csv` breaks it down by
perception dimension, and `train_log.csv` is the training curve including the
learning rate at every logged step. The code is in `src/aam/train_pp2/`.

## Map

The geolocated top-5 results for all queries are browsable at
<https://placeseek-map-production-51f3.up.railway.app>. The application that
serves it is in `demo/`.
