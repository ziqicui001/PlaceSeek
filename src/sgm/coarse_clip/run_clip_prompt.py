# python 1.1_retrieval_Openclip/run_clip_prompt.py --prompt_file 7_QueryTasks/llm_parsed/M4/prompt_banks/physical/mural_prompts.txt --amp
"""
Run OpenCLIP retrieval for one prompt bank file.

This is a thin wrapper around `Search_CLIP.py` for the PlaceSeek multi-query
workflow. It lets you pass a prompt txt generated under 7_QueryTasks and writes
retrieval outputs under `1.1_retrieval_Openclip/retrieval_results`.

Examples:
    python 1.1_retrieval_Openclip/run_clip_prompt.py ^
      --prompt_file 7_QueryTasks/llm_parsed/M2/prompt_banks/physical/skyscraper_prompts.txt ^
      --amp

    python 1.1_retrieval_Openclip/run_clip_prompt.py ^
      --prompt_file 7_QueryTasks/llm_parsed/M2/prompt_banks/physical/skyscraper_prompts.txt ^
      --out_dir 1.1_retrieval_Openclip/retrieval_results/M2/physical/skyscraper
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SEARCH_SCRIPT = REPO_ROOT / "1.1_retrieval_Openclip" / "Search_CLIP.py"

DEFAULT_EMB_DIR = REPO_ROOT / "1.1_retrieval_Openclip" / "emb_out_4_L"
DEFAULT_EMB_MMAP = DEFAULT_EMB_DIR / "embeddings.f16.mmap"
DEFAULT_SHAPE_JSON = DEFAULT_EMB_DIR / "embeddings.shape.json"
DEFAULT_META_CSV = DEFAULT_EMB_DIR / "emb_meta.csv"
DEFAULT_VIEWS_DIR = REPO_ROOT / "0_Dataprocessing" / "views_4"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "1.1_retrieval_Openclip" / "retrieval_results"


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "prompt_bank"


def infer_output_dir(prompt_file: Path, output_root: Path) -> Path:
    parts = prompt_file.parts
    task_id = "unknown_query"
    kind = "prompt_bank"

    if "llm_parsed" in parts:
        idx = parts.index("llm_parsed")
        if idx + 1 < len(parts):
            task_id = parts[idx + 1]

    if "physical" in parts:
        kind = "physical"
    elif "affective" in parts:
        kind = "affective"

    term = prompt_file.stem
    if term.endswith("_prompts"):
        term = term[: -len("_prompts")]

    return output_root / task_id / kind / safe_name(term)


def infer_run_tag(prompt_file: Path) -> str:
    parts = prompt_file.parts
    task_id = "query"
    kind = "prompt"

    if "llm_parsed" in parts:
        idx = parts.index("llm_parsed")
        if idx + 1 < len(parts):
            task_id = parts[idx + 1]

    if "physical" in parts:
        kind = "physical"
    elif "affective" in parts:
        kind = "affective"

    term = prompt_file.stem
    if term.endswith("_prompts"):
        term = term[: -len("_prompts")]

    return safe_name(f"{task_id}_{kind}_{term}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Search_CLIP.py for a single prompt bank.")
    parser.add_argument("--prompt_file", required=True, help="Prompt txt/json file to retrieve with.")
    parser.add_argument("--out_dir", help="Output directory. If omitted, inferred from prompt_file.")
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT), help="Root used when inferring out_dir.")
    parser.add_argument("--run_tag", help="Output file prefix. If omitted, inferred as queryid_kind_term.")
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

    prompt_file = Path(args.prompt_file)
    if not prompt_file.is_absolute():
        prompt_file = REPO_ROOT / prompt_file

    out_dir = Path(args.out_dir) if args.out_dir else infer_output_dir(prompt_file, Path(args.output_root))
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    run_tag = args.run_tag or infer_run_tag(prompt_file)

    cmd = [
        sys.executable,
        str(SEARCH_SCRIPT),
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
        "--run_tag",
        run_tag,
    ]
    if args.amp:
        cmd.append("--amp")

    print("Running OpenCLIP retrieval:")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    print(f"\nOutput directory: {out_dir}")
    print(f"Output file prefix: {run_tag}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
