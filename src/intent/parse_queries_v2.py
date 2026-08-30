#python PS1_LLMParsing/parse_queries_v2.py --query_id M4
#python PS1_LLMParsing/parse_queries_v2.py
# pyright: reportMissingImports=false

"""
Batch LLM intent parsing for PlaceSeek query tasks — v2 (deep intent).

v2 vs v1 differences:
  - TermSource adds "inferred_from_concept" (Rule B: physical concept decomposition)
    and "inferred_from_archetype" (Rule C: latent affective inference from place archetype).
  - Default system prompt is intent_parser_prompt_v2.md.
  - Default output dir is 7_QueryTasks/llm_parsed_v2 to avoid overwriting v1 results.
  - Summary CSV is written to that same dir as parsed_queries.csv.

Examples:
    # Parse all enabled tasks
    python PS1_LLMParsing/parse_queries_v2.py

    # Parse one manifest query by ID
    python PS1_LLMParsing/parse_queries_v2.py --query_id A1

    # Parse an ad-hoc query without the manifest
    python PS1_LLMParsing/parse_queries_v2.py --query_id test_01 --query "a calm green corner with a bench"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "7_QueryTasks" / "metadata" / "tasks_manifest.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "7_QueryTasks" / "llm_parsed_v2"
DEFAULT_SYSTEM_PROMPT = Path(__file__).resolve().parent / "intent_parser_prompt_v2.md"
DEFAULT_EXPANDER_PROMPT = Path(__file__).resolve().parent / "clip_prompt_expander_prompt.md"
DEFAULT_API_KEY_FILE = Path(__file__).resolve().parent / "api_key.txt"
DEFAULT_PROMPT_BANKS_DIR = REPO_ROOT / "7_QueryTasks" / "prompt_banks"


Requiredness = Literal["must", "should", "optional", "avoid"]
Polarity = Literal["positive", "negative", "neutral"]
TermSource = Literal[
    "explicit",
    "inferred_from_activity",
    "inferred_from_concept",
    "inferred_from_archetype",
    "inferred_from_context",
]
TermKind = Literal["physical", "affective"]


class PhysicalTerm(BaseModel):
    term: str = Field(
        description=(
            "Normalized concrete visible element, e.g. bench, tree, shade, skyscraper. "
            "Do not use generic context words such as urban, place, space, environment, area, setting."
        )
    )
    requiredness: Requiredness = Field(description="Whether the element is required, preferred, optional, or avoided.")
    source: TermSource = Field(description="Whether the term is explicit or inferred by the LLM.")
    evidence_type: str = Field(description="Short visual cue category, e.g. object, vegetation, spatial affordance.")
    query_evidence: str = Field(description="Exact word/phrase or activity in the query that supports this term.")
    inference_chain: str = Field(description="Short explanation from query to visible physical requirement.")


class AffectiveTerm(BaseModel):
    term: str = Field(
        description=(
            "Normalized affective/perceptual/style quality, e.g. safe, quiet, open, modern, lively. "
            "Do not use generic context words such as urban, place, space, environment, area, setting."
        )
    )
    polarity: Polarity = Field(description="Whether the quality is desired, undesired, or neutral.")
    source: TermSource = Field(description="Whether the term is explicit or inferred by the LLM.")
    dimension: str = Field(description="Broader perception dimension, e.g. safety, quietness, comfort, openness.")
    query_evidence: str = Field(description="Exact word/phrase or context in the query that supports this term.")
    inference_chain: str = Field(description="Short explanation from query to affective requirement.")


class ParsedIntent(BaseModel):
    archetype: str = Field(
        default="",
        description=(
            "The place archetype identified from the query, e.g. 'historic pedestrian street', "
            "'quiet reading park', 'modern business district'. Empty string if no clear archetype."
        ),
    )
    physical_terms: list[PhysicalTerm] = Field(default_factory=list)
    affective_terms: list[AffectiveTerm] = Field(default_factory=list)
    activities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    negations: list[str] = Field(default_factory=list)
    search_phrases: list[str] = Field(
        default_factory=list,
        description="Short phrases useful for downstream object/attribute search.",
    )
    overall_confidence: float = Field(ge=0.0, le=1.0)


class PromptBankItem(BaseModel):
    term: str = Field(description="The original parsed term being expanded.")
    kind: TermKind = Field(description="Whether this expands a physical or affective term.")
    source: TermSource = Field(description="Copied from the parsed term for traceability.")
    prompts: list[str] = Field(description="CLIP-ready prompt variants derived from the original parsed term.")
    expansion_notes: str = Field(description="Brief note explaining the expansion strategy.")


class PromptBankExpansion(BaseModel):
    items: list[PromptBankItem] = Field(default_factory=list)


GENERIC_CONTEXT_TERMS = {
    "urban",
    "city",
    "place",
    "space",
    "area",
    "environment",
    "setting",
    "outdoor",
    "outdoors",
    "location",
    "spot",
    "scene",
    "urban place",
    "urban space",
    "city place",
    "city space",
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def get_api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key.strip()
    if args.api_key_file:
        return read_text(Path(args.api_key_file))
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    if DEFAULT_API_KEY_FILE.exists():
        key = read_text(DEFAULT_API_KEY_FILE)
        if key and not key.startswith("paste-your-"):
            return key
    raise ValueError(
        "No API key found. Set OPENAI_API_KEY, pass --api_key_file, "
        f"or paste your key into {DEFAULT_API_KEY_FILE}."
    )


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_query_from_prompt_file(row: dict[str, str]) -> str:
    prompt_file = row.get("prompt_file", "").strip()
    if not prompt_file:
        return row.get("primary_query", "").strip()

    prompt_path = resolve_project_path(prompt_file)
    lines = [
        line.strip()
        for line in prompt_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Prompt file is empty: {prompt_path}")
    if len(lines) > 1:
        raise ValueError(
            f"Prompt file should contain one canonical query for this stage, but got {len(lines)} lines: {prompt_path}"
        )
    return lines[0]


def attach_runtime_queries(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    resolved_rows: list[dict[str, str]] = []
    for row in rows:
        resolved = dict(row)
        resolved["primary_query"] = load_query_from_prompt_file(row)
        resolved_rows.append(resolved)
    return resolved_rows


def task_from_prompt_bank(query_id: str) -> dict[str, str]:
    """Build a minimal task dict by reading directly from prompt_banks/{query_id}.txt."""
    txt_path = DEFAULT_PROMPT_BANKS_DIR / f"{query_id}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(
            f"Query '{query_id}' not found in manifest and no prompt file at {txt_path}.\n"
            f"Either add '{query_id}' to tasks_manifest.csv or create "
            f"7_QueryTasks/prompt_banks/{query_id}.txt with one line containing the query."
        )
    lines = [l.strip() for l in txt_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if not lines:
        raise ValueError(f"Prompt file is empty: {txt_path}")
    if len(lines) > 1:
        raise ValueError(
            f"Prompt file should contain exactly one query line, but got {len(lines)} lines: {txt_path}"
        )
    print(f"  [prompt_banks fallback] Loaded '{query_id}' from {txt_path.relative_to(REPO_ROOT)}")
    return {
        "task_id": query_id,
        "query_id": query_id,
        "category": "adhoc",
        "primary_query": lines[0],
        "enabled": "1",
    }


def select_tasks(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.query:
        query_id = args.query_id or "custom_query"
        return [
            {
                "task_id": query_id,
                "query_id": query_id,
                "category": "custom",
                "primary_query": args.query,
                "enabled": "1",
            }
        ]

    rows = load_manifest(Path(args.manifest))
    enabled_rows = [row for row in rows if str(row.get("enabled", "1")).strip() != "0"]

    if not args.query_id:
        return attach_runtime_queries(enabled_rows)

    wanted = {item.strip().lower() for item in args.query_id.split(",") if item.strip()}
    selected = [
        row
        for row in enabled_rows
        if row.get("task_id", "").lower() in wanted or row.get("query_id", "").lower() in wanted
    ]

    if selected:
        return attach_runtime_queries(selected)

    # Manifest miss — try to load each requested ID directly from prompt_banks/
    tasks: list[dict[str, str]] = []
    for query_id in wanted:
        tasks.append(task_from_prompt_bank(query_id))
    return tasks


def parse_one(
    client: Any,
    model: str,
    system_prompt: str,
    query: str,
) -> ParsedIntent:
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
        text_format=ParsedIntent,
    )
    return response.output_parsed


def expand_prompt_banks(
    client: Any,
    model: str,
    system_prompt: str,
    query: str,
    parsed: ParsedIntent,
) -> PromptBankExpansion:
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "query": query,
                        "parsed_intent": parsed.model_dump(),
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        text_format=PromptBankExpansion,
    )
    return response.output_parsed


def build_openai_client(api_key: str) -> Any:
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The 'openai' package is not installed in this Python environment. "
            "Install it with: pip install openai"
        ) from exc
    return OpenAI(api_key=api_key)


def flatten_terms(items: list[BaseModel], field_name: str = "term") -> str:
    return "; ".join(str(getattr(item, field_name)) for item in items)


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "term"


def normalize_term(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def remove_generic_context_terms(parsed: ParsedIntent) -> ParsedIntent:
    parsed.physical_terms = [
        item for item in parsed.physical_terms if normalize_term(item.term) not in GENERIC_CONTEXT_TERMS
    ]
    parsed.affective_terms = [
        item for item in parsed.affective_terms if normalize_term(item.term) not in GENERIC_CONTEXT_TERMS
    ]
    return parsed


def remove_generic_context_prompt_items(expansion: PromptBankExpansion) -> PromptBankExpansion:
    expansion.items = [
        item for item in expansion.items if normalize_term(item.term) not in GENERIC_CONTEXT_TERMS
    ]
    return expansion


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    unique_lines = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    path.write_text("\n".join(unique_lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def term_rows_physical(parsed: ParsedIntent) -> list[dict[str, str]]:
    return [
        {
            "term": item.term,
            "requiredness": item.requiredness,
            "source": item.source,
            "evidence_type": item.evidence_type,
            "query_evidence": item.query_evidence,
            "inference_chain": item.inference_chain,
        }
        for item in parsed.physical_terms
    ]


def term_rows_affective(parsed: ParsedIntent) -> list[dict[str, str]]:
    return [
        {
            "term": item.term,
            "polarity": item.polarity,
            "source": item.source,
            "dimension": item.dimension,
            "query_evidence": item.query_evidence,
            "inference_chain": item.inference_chain,
        }
        for item in parsed.affective_terms
    ]


def expansion_rows(expansion: PromptBankExpansion) -> list[dict[str, str]]:
    return [
        {
            "term": item.term,
            "kind": item.kind,
            "source": item.source,
            "prompts": "; ".join(item.prompts),
            "expansion_notes": item.expansion_notes,
        }
        for item in expansion.items
    ]


def write_query_outputs(
    output_dir: Path,
    task: dict[str, str],
    parsed: ParsedIntent,
    expansion: PromptBankExpansion,
    parse_model: str,
    expansion_model: str,
    parsed_at: str,
) -> Path:
    task_id = task.get("task_id") or task.get("query_id") or "unknown"
    query_dir = output_dir / task_id
    prompt_dir = query_dir / "prompt_banks"
    physical_prompt_dir = prompt_dir / "physical"
    affective_prompt_dir = prompt_dir / "affective"

    payload = {
        "task": task,
        "parsed_intent": parsed.model_dump(),
        "model": parse_model,
        "parsed_at": parsed_at,
        "parser_version": "v2",
    }
    json_path = query_dir / "parsed_intent.json"
    write_json(json_path, payload)
    write_json(
        query_dir / "clip_prompt_banks.json",
        {
            "task_id": task_id,
            "query": task.get("primary_query", ""),
            "source_parsed_intent": str(json_path.relative_to(REPO_ROOT)),
            "prompt_banks": expansion.model_dump(),
            "model": expansion_model,
            "expanded_at": parsed_at,
            "parser_version": "v2",
        },
    )
    write_lines(query_dir / "query.txt", [task.get("primary_query", "")])

    if parsed.archetype:
        write_lines(query_dir / "archetype.txt", [parsed.archetype])

    physical_rows = term_rows_physical(parsed)
    affective_rows = term_rows_affective(parsed)
    write_csv(
        query_dir / "physical_terms.csv",
        physical_rows,
        ["term", "requiredness", "source", "evidence_type", "query_evidence", "inference_chain"],
    )
    write_csv(
        query_dir / "affective_terms.csv",
        affective_rows,
        ["term", "polarity", "source", "dimension", "query_evidence", "inference_chain"],
    )
    write_csv(
        query_dir / "clip_prompt_banks.csv",
        expansion_rows(expansion),
        ["term", "kind", "source", "prompts", "expansion_notes"],
    )

    all_physical_prompts: list[str] = []
    for item in expansion.items:
        if item.kind != "physical":
            continue
        prompts = item.prompts
        all_physical_prompts.extend(prompts)
        write_lines(physical_prompt_dir / f"{safe_name(item.term)}_prompts.txt", prompts)
    write_lines(prompt_dir / "all_physical_prompts.txt", all_physical_prompts)

    all_affective_prompts: list[str] = []
    for item in expansion.items:
        if item.kind != "affective":
            continue
        prompts = item.prompts
        all_affective_prompts.extend(prompts)
        write_lines(affective_prompt_dir / f"{safe_name(item.term)}_prompts.txt", prompts)
    write_lines(prompt_dir / "all_affective_prompts.txt", all_affective_prompts)

    write_lines(query_dir / "activities.txt", parsed.activities)
    write_lines(query_dir / "constraints.txt", parsed.constraints)
    write_lines(query_dir / "search_phrases.txt", parsed.search_phrases)
    return json_path


def upsert_csv(csv_path: Path, rows: list[dict[str, str]], key_fields: tuple[str, ...]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            existing = list(csv.DictReader(f))

    incoming_keys = {tuple(row.get(k, "") for k in key_fields) for row in rows}
    kept = [row for row in existing if tuple(row.get(k, "") for k in key_fields) not in incoming_keys]
    merged = kept + rows

    fieldnames = [
        "task_id",
        "query_id",
        "category",
        "primary_query",
        "archetype",
        "physical_terms",
        "affective_terms",
        "activities",
        "constraints",
        "negations",
        "search_phrases",
        "overall_confidence",
        "parse_model",
        "expansion_model",
        "parsed_at",
        "parser_version",
        "query_dir",
        "json_path",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fieldnames} for row in merged])


def build_summary_row(
    task: dict[str, str],
    parsed: ParsedIntent,
    parse_model: str,
    expansion_model: str,
    parsed_at: str,
    json_path: Path,
) -> dict[str, str]:
    query_dir = json_path.parent
    return {
        "task_id": task.get("task_id", ""),
        "query_id": task.get("query_id", task.get("task_id", "")),
        "category": task.get("category", ""),
        "primary_query": task.get("primary_query", ""),
        "archetype": parsed.archetype,
        "physical_terms": flatten_terms(parsed.physical_terms),
        "affective_terms": flatten_terms(parsed.affective_terms),
        "activities": "; ".join(parsed.activities),
        "constraints": "; ".join(parsed.constraints),
        "negations": "; ".join(parsed.negations),
        "search_phrases": "; ".join(parsed.search_phrases),
        "overall_confidence": f"{parsed.overall_confidence:.3f}",
        "parse_model": parse_model,
        "expansion_model": expansion_model,
        "parsed_at": parsed_at,
        "parser_version": "v2",
        "query_dir": str(query_dir.relative_to(REPO_ROOT)),
        "json_path": str(json_path.relative_to(REPO_ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse PlaceSeek query tasks into physical and affective needs (v2: deep intent)."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Path to tasks_manifest.csv.")
    parser.add_argument("--query_id", help="Comma-separated task/query IDs to parse, e.g. A1 or P1,A3.")
    parser.add_argument("--query", help="Ad-hoc query text. If set, manifest is not required.")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory for parsed results.")
    parser.add_argument("--system_prompt_file", default=str(DEFAULT_SYSTEM_PROMPT), help="Intent parser system prompt file.")
    parser.add_argument("--model", default="gpt-4.1", help="OpenAI model name.")
    parser.add_argument(
        "--expander_prompt_file",
        default=str(DEFAULT_EXPANDER_PROMPT),
        help="Prompt file used to expand parsed terms into CLIP prompt banks.",
    )
    parser.add_argument(
        "--expander_model",
        help="OpenAI model for CLIP prompt-bank expansion. Defaults to --model.",
    )
    parser.add_argument("--api_key", help="OpenAI API key. Prefer --api_key_file or OPENAI_API_KEY for safety.")
    parser.add_argument(
        "--api_key_file",
        help=f"Text file containing your OpenAI API key. Defaults to {DEFAULT_API_KEY_FILE} if it exists.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Show selected tasks without calling the API.")
    args = parser.parse_args()

    tasks = select_tasks(args)
    if args.dry_run:
        for task in tasks:
            print(f"{task.get('query_id', task.get('task_id'))}: {task.get('primary_query')}")
        return

    api_key = get_api_key(args)
    client = build_openai_client(api_key)
    system_prompt = read_text(Path(args.system_prompt_file))
    expander_prompt = read_text(Path(args.expander_prompt_file))
    expander_model = args.expander_model or args.model
    output_dir = Path(args.output_dir)
    parsed_at = datetime.now(timezone.utc).isoformat()

    summary_rows: list[dict[str, str]] = []
    for task in tasks:
        task_id = task.get("task_id") or task.get("query_id") or "unknown"
        query = task.get("primary_query", "").strip()
        if not query:
            raise ValueError(f"Task {task_id!r} has no primary_query.")

        print(f"Parsing {task_id}: {query}")
        parsed = parse_one(client, args.model, system_prompt, query)
        parsed = remove_generic_context_terms(parsed)
        if parsed.archetype:
            print(f"  Archetype: {parsed.archetype}")
        print(f"Expanding CLIP prompt banks for {task_id}")
        expansion = expand_prompt_banks(client, expander_model, expander_prompt, query, parsed)
        expansion = remove_generic_context_prompt_items(expansion)

        json_path = write_query_outputs(output_dir, task, parsed, expansion, args.model, expander_model, parsed_at)
        summary_rows.append(build_summary_row(task, parsed, args.model, expander_model, parsed_at, json_path))

    summary_csv = output_dir / "parsed_queries.csv"
    upsert_csv(summary_csv, summary_rows, key_fields=("task_id", "query_id"))
    print(f"Saved {len(summary_rows)} parsed result(s) to {output_dir}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
