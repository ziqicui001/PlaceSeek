# PS1 LLM Parsing

This step has two traceable stages.

Stage 1 parses each human query into original intent terms:

- `physical_terms`: concrete visible requirements in street-view imagery.
- `affective_terms`: abstract perceptual or emotional requirements.
- `activities`: implied human activities.
- `constraints`: tensions such as shaded-but-bright or green-but-not-enclosed.

Stage 2 expands only those parsed terms into CLIP-ready prompt banks.

Inputs:

- Default manifest: `7_QueryTasks/metadata/tasks_manifest.csv`
- Runtime query text: `7_QueryTasks/prompt_banks/<task_id>.txt`
- Default prompt: `PS1_LLMParsing/intent_parser_prompt.md`

The manifest is a task registry and experiment record. The actual query text is read from the `prompt_file` column, so you can edit files such as `7_QueryTasks/prompt_banks/M2.txt` and rerun parsing without editing the CSV.

Outputs:

- Per-query folder: `7_QueryTasks/llm_parsed/<task_id>/`
- Per-query JSON: `7_QueryTasks/llm_parsed/<task_id>/parsed_intent.json`
- Split parsed-term tables: `physical_terms.csv` and `affective_terms.csv`
- Expansion record: `clip_prompt_banks.json` and `clip_prompt_banks.csv`
- CLIP prompt banks: `prompt_banks/physical/*_prompts.txt` and `prompt_banks/affective/*_prompts.txt`
- Aggregate CSV: `7_QueryTasks/llm_parsed/parsed_queries.csv`

Usage:

```powershell
# Preview selected tasks without calling the API
python PS1_LLMParsing/parse_queries.py --dry_run

# Parse all enabled query tasks
python PS1_LLMParsing/parse_queries.py

# Parse a single query by ID
python PS1_LLMParsing/parse_queries.py --query_id M1

# Parse multiple query IDs
python PS1_LLMParsing/parse_queries.py --query_id P1,A3,M4

# Parse an ad-hoc query
python PS1_LLMParsing/parse_queries.py --query_id custom_01 --query "a calm green corner with a bench"

# Use a different model if needed
python PS1_LLMParsing/parse_queries.py --query_id M1 --model gpt-4o-2024-08-06

# Use a different model for only the expansion stage
python PS1_LLMParsing/parse_queries.py --query_id M1 --expander_model gpt-4o-2024-08-06
```

API key:

- Paste your key into `PS1_LLMParsing/api_key.txt` for local use.
- Alternative: set `OPENAI_API_KEY` in your environment or pass `--api_key_file`.
- Do not share `PS1_LLMParsing/api_key.txt`; it is ignored by `PS1_LLMParsing/.gitignore`.

Default model:

- The script defaults to `gpt-4.1` for stronger instruction following and activity-support inference.
- If your API account cannot access that model, pass `--model gpt-4o-2024-08-06`.
- The parser no longer hard-codes fallback terms. If `bench` appears for a reading query, it should appear as an LLM-parsed term with source `inferred_from_activity` and a written inference chain.

