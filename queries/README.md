# Evaluation queries

`queries.csv` is the complete set of ten diagnostic queries used in the paper,
with the intent type each one was written to probe.

## Two sets of identifiers

The paper labels queries by intent type (`AO1`–`AO3`, `MI1`–`MI3`, `OO1`–`OO2`,
`PO1`–`PO2`). The pipeline and every intermediate file on disk predate those
labels and use a different scheme (`A1`–`A5`, `M2`–`M4`, `P2`, `P4`). Both are
given in `queries.csv`, and directory names throughout this repository follow
the workspace scheme. Read the mapping first, or `MI1` from the paper will not
appear to exist anywhere in the code.

| Paper | Workspace | Intent type |
|---|---|---|
| AO1 | A1 | activity-oriented |
| AO2 | A2 | activity-oriented |
| AO3 | A3 | activity-oriented |
| MI1 | A4 | mixed-intent |
| MI2 | A5 | mixed-intent |
| MI3 | M2 | mixed-intent |
| OO1 | M3 | object-oriented |
| OO2 | P2 | object-oriented |
| PO1 | M4 | perception-oriented |
| PO2 | P4 | perception-oriented |

These are author-designed probes for individual framework components. They are
not a sample of real user queries, and the paper does not claim otherwise.

## Parsed output

`parsed/<workspace_id>/` holds what the intent parser returned for each query,
which is the input the rest of the pipeline actually consumes:

- `query.txt` — the raw query string
- `parsed_intent.json` — the full structured parse (physical requirements with
  rule types and requiredness, affective preferences, activities, constraints)
- `physical_terms.csv`, `affective_terms.csv` — flattened term tables
- `clip_prompt_banks.json` — the visual paraphrases used for coarse retrieval
- `prompt_banks/physical/rules.txt` — the must-have / more-better /
  less-better / not-exist rules that drive the hard gate

`parsed_v2/` contains re-parses of a few queries under the revised prompt
(`prompts/intent_parser.md`) and is kept for provenance; the reported results
come from `parsed/`.

## Directories that are not part of the ten

`parsed/M1` is an earlier phrasing of AO2 without the comma
("a safe and quiet place with greenery where people can read outdoors") and was
superseded by `A2`. `parsed/OLD_A1` and `parsed/OLD_A2` are drafts from an
earlier query design round. `parsed/json/` holds a single loose export from an
early run. None of these contributed to any reported number; they are retained
only so the query-design history stays inspectable.
