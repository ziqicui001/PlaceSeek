# python 0_M3_Qwen3/run_m3_queries.py --query_id M4  该跑这个A2了预计得五个小时
# python 0_M3_Qwen3/run_m3_queries.py --query_id M4 --limit 20
# python 0_M3_Qwen3/run_m3_queries.py --all --limit 50

"""
Run M3 Qwen3-VL judge baseline for original-query CLIP candidates.

M3 baseline:
1. Use M1 OpenCLIP candidates for the original query.
2. Ask Qwen3-VL whether each candidate image matches the original query.
3. Save one result folder per query.

Examples:
    python 0_M3_Qwen3/run_m3_queries.py --query_id M2
    python 0_M3_Qwen3/run_m3_queries.py --query_id M2 --limit 50
    python 0_M3_Qwen3/run_m3_queries.py --all --limit 50
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
M3_SCRIPT = REPO_ROOT / "0_M3_Qwen3" / "M3_Search_Qwen3.py"
DEFAULT_MANIFEST = REPO_ROOT / "7_QueryTasks" / "metadata" / "tasks_manifest.csv"
DEFAULT_M1_RESULTS_ROOT = REPO_ROOT / "0_M1_CLIP" / "M1_Results"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "0_M3_Qwen3" / "M3_Results"
DEFAULT_PROMPT = REPO_ROOT / "0_M3_Qwen3" / "judge_prompt_generic.txt"
DEFAULT_SCHEMA = REPO_ROOT / "0_M3_Qwen3" / "output_schema_generic.json"
DEFAULT_IMAGE_ROOT = REPO_ROOT / "0_Dataprocessing"


def resolve_project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_tasks(manifest: Path, query_id: str | None, run_all: bool) -> list[dict[str, str]]:
    rows = [row for row in load_manifest(manifest) if str(row.get("enabled", "1")).strip() != "0"]
    if run_all:
        return rows
    if not query_id:
        raise ValueError("Pass --query_id P1 or --all.")

    wanted = {item.strip().lower() for item in query_id.split(",") if item.strip()}
    selected = [
        row
        for row in rows
        if row.get("task_id", "").lower() in wanted or row.get("query_id", "").lower() in wanted
    ]
    if not selected:
        raise ValueError(f"No enabled query matched --query_id {query_id!r}.")
    return selected


def infer_m1_csv(query_id: str, m1_results_root: Path, baseline_quantile: float) -> Path:
    q = int(baseline_quantile * 100)
    return m1_results_root / query_id / f"{query_id.lower()}_candidates_baseline_q{q}_top2mean.csv"


def run_one(task: dict[str, str], args: argparse.Namespace) -> None:
    task_id = task.get("task_id") or task.get("query_id")
    if not task_id:
        raise ValueError(f"Task row has no task_id/query_id: {task}")

    query_txt = resolve_project_path(task.get("prompt_file", ""))
    input_csv = resolve_project_path(args.input_csv) if args.input_csv else infer_m1_csv(
        task_id,
        resolve_project_path(args.m1_results_root),
        args.baseline_quantile,
    )
    if not input_csv.exists():
        raise FileNotFoundError(f"M1 candidate CSV not found: {input_csv}")

    output_dir = resolve_project_path(Path(args.output_root) / task_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"{task_id.lower()}_qwen_judged.csv"

    cmd = [
        sys.executable,
        str(M3_SCRIPT),
        "--input_csv",
        str(input_csv),
        "--output_csv",
        str(output_csv),
        "--prompt_txt",
        str(resolve_project_path(args.prompt_txt)),
        "--schema_json",
        str(resolve_project_path(args.schema_json)),
        "--query_txt",
        str(query_txt),
        "--image_col",
        args.image_col,
        "--image_root",
        str(resolve_project_path(args.image_root)),
        "--model_name",
        args.model_name,
        "--max_new_tokens",
        str(args.max_new_tokens),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])

    print(f"\n=== M3 Qwen judge baseline: {task_id} ===")
    print(f"Input CSV:  {input_csv}")
    print(f"Query txt:  {query_txt}")
    print(f"Output CSV: {output_csv}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 Qwen3-VL judge baseline for M1 candidates.")
    parser.add_argument("--query_id", help="Comma-separated query IDs, e.g. M2 or P1,A3,M2.")
    parser.add_argument("--all", action="store_true", help="Run all enabled queries from the manifest.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--m1_results_root", default=str(DEFAULT_M1_RESULTS_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--input_csv", help="Optional manual input CSV override. Use only with one query.")
    parser.add_argument("--prompt_txt", default=str(DEFAULT_PROMPT))
    parser.add_argument("--schema_json", default=str(DEFAULT_SCHEMA))
    parser.add_argument("--image_col", default="best_view_path")
    parser.add_argument("--image_root", default=str(DEFAULT_IMAGE_ROOT))
    parser.add_argument("--model_name", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, help="Only judge first N candidates.")
    parser.add_argument("--baseline_quantile", type=float, default=0.99)
    args = parser.parse_args()

    tasks = select_tasks(resolve_project_path(args.manifest), args.query_id, args.all)
    if args.input_csv and len(tasks) != 1:
        raise ValueError("--input_csv can only be used when a single query is selected.")
    for task in tasks:
        run_one(task, args)


if __name__ == "__main__":
    main()
