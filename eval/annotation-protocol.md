# Annotation protocol

The full protocol behind the human evaluation, condensed to a paragraph in
Section 3 of the paper.

## Annotators

Five adult volunteers, none involved in the project, with backgrounds in urban
design, GIS, and no relevant specialism. They were told the purpose of the
study, received no compensation, and could withdraw at any point.

## Task

Each annotator independently rated the top 20 results returned by every
method–query pair. With four baselines, two ablations, the full model and ten
queries, that is 903 distinct candidate–query pairs after deduplication.

Presentation was one query–image pair at a time. Method identity was hidden and
image order randomized, so no annotator could tell which system produced a
result or infer rank from position. There was no formal training session and no
pilot round; instructions were given orally.

Three scores were collected per pair, each on a 1–4 scale:

| Score | Meaning |
|---|---|
| 1 | not a match |
| 2 | weak match |
| 3 | good match |
| 4 | perfect match |

- **overall match** — does this place satisfy the query as a whole
- **physical match** — are the required visible elements actually present
- **affective match** — does the place feel the way the query asks for

Separating the last two is what makes the paper's diagnostic claims possible:
MI1 fails on affective match (2.67) while its physical match is fine (3.31),
which is how "romantic" was identified as the bottleneck rather than the
statue detection.

## Aggregation

Scores 1–2 count as non-match, 3–4 as match. A pair's majority category
requires three of five votes. Graded relevance is then the mean rating among
the annotators in that majority category, not across all five, so a
contested pair is not dragged toward the middle by the dissenting minority.

Agreement was measured with Fleiss' κ over the binary match/non-match
categories: 0.522 overall, 0.631 on physical match, 0.430 on affective match.
The gap between the last two is expected — physical evidence is checkable,
perceived quality is not — and is reported rather than smoothed over.

Implemented in `scripts/build_three_annotator_gt.py`.

## Metrics

At cutoffs k ∈ {5, 10, 20}, averaged over the ten queries, with rᵢ the
aggregated relevance at rank i:

- **mean match** — average graded relevance in the top k
- **Precision@k** — fraction of results with rᵢ ≥ 3
- **nDCG@k** — gain gᵢ = max(rᵢ − 2, 0), so non-matches contribute nothing

Implemented in `scripts/metrics.py`.

## Ethics and data handling

Only anonymous numeric ratings were stored; no annotator identifiers, no
demographic data, no free text that could identify a rater. Street View faces
and license plates are blurred by the provider before delivery.

The study involved non-interventional judgments of publicly available imagery
and collected no identifiable data, so it was not submitted for formal ethical
review. Perceptual supervision for the affective module came from the published
Place Pulse 2.0 dataset; no new participants were recruited for training.

## Tooling

`annotation_tool/` holds the scripts that built the rating sheets from the
ranked lists and the web application annotators used. `annotation_templates/`
has the blank scoring sheet.
