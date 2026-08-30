# python 0_M1_CLIP/run_m1_queries.py --query_id M4 --amp

"""
Run M1 OpenCLIP baseline for original query texts.

M1 uses each query's original full sentence as the prompt file, without LLM
decomposition, DINO grounding, or affective reranking.

Examples:
    # Run one query
    python 0_M1_CLIP/run_m1_queries.py --query_id M2 --amp

    # Run multiple queries
    python 0_M1_CLIP/run_m1_queries.py --query_id P1,A3,M2 --amp

    # Run all enabled queries in 7_QueryTasks/metadata/tasks_manifest.csv
    python 0_M1_CLIP/run_m1_queries.py --all --amp
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
M1_SCRIPT = REPO_ROOT / "0_M1_CLIP" / "M1_Search_OpenCLIP.py"
DEFAULT_MANIFEST = REPO_ROOT / "7_QueryTasks" / "metadata" / "tasks_manifest.csv"

DEFAULT_EMB_DIR = REPO_ROOT / "1.1_retrieval_Openclip" / "emb_out_4_L"
DEFAULT_EMB_MMAP = DEFAULT_EMB_DIR / "embeddings.f16.mmap"
DEFAULT_SHAPE_JSON = DEFAULT_EMB_DIR / "embeddings.shape.json"
DEFAULT_META_CSV = DEFAULT_EMB_DIR / "emb_meta.csv"
DEFAULT_VIEWS_DIR = REPO_ROOT / "0_Dataprocessing" / "views_4"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "0_M1_CLIP" / "M1_Results"


def resolve_project_path(path_text: str) -> Path:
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


def assert_single_query(prompt_file: Path) -> None:
    lines = [line.strip() for line in prompt_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"M1 expects one original query per file, got {len(lines)} line(s): {prompt_file}")


def run_one(task: dict[str, str], args: argparse.Namespace) -> None:
    task_id = task.get("task_id") or task.get("query_id")
    if not task_id:
        raise ValueError(f"Task row has no task_id/query_id: {task}")

    prompt_file = resolve_project_path(task.get("prompt_file", ""))
    assert_single_query(prompt_file)

    out_dir = Path(args.output_root) / task_id
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    cmd = [
        sys.executable,
        str(M1_SCRIPT),
        "--emb_mmap",
        str(args.emb_mmap),
        "--shape_json",
        str(args.shape_json),
        "--meta_csv",
        str(args.meta_csv),
        "--views_dir",
        str(args.views_dir),
        "--prompt_file",
        str(prompt_file),
        "--baseline_n",
        str(args.baseline_n),
        "--baseline_quantile",
        str(args.baseline_quantile),
        "--batch_size",
        str(args.batch_size),
        "--device",
        args.device,
        "--out_dir",
        str(out_dir),
    ]
    if args.amp:
        cmd.append("--amp")

    print(f"\n=== M1 baseline: {task_id} ===")
    print(f"Prompt file: {prompt_file}")
    print(f"Output dir:  {out_dir}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 baseline for original query prompt files.")
    parser.add_argument("--query_id", help="Comma-separated query IDs, e.g. M2 or P1,A3,M2.")
    parser.add_argument("--all", action="store_true", help="Run all enabled queries from the manifest.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--emb_mmap", default=str(DEFAULT_EMB_MMAP))
    parser.add_argument("--shape_json", default=str(DEFAULT_SHAPE_JSON))
    parser.add_argument("--meta_csv", default=str(DEFAULT_META_CSV))
    parser.add_argument("--views_dir", default=str(DEFAULT_VIEWS_DIR))
    parser.add_argument("--baseline_n", type=int, default=3000)
    parser.add_argument("--baseline_quantile", type=float, default=0.99)
    parser.add_argument("--batch_size", type=int, default=65536)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    tasks = select_tasks(Path(args.manifest), args.query_id, args.all)
    for task in tasks:
        run_one(task, args)


if __name__ == "__main__":
    main()
