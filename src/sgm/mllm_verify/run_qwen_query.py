# python 1.3_Qwen3/run_qwen_query.py --query_id M4 --mode m5 --term bench --limit 20 --save_crops
# python 1.3_Qwen3/run_qwen_query.py --query_id M2 --mode m4 --term skyscraper --limit 20 --save_crops

"""
Run Qwen verification for one query/mode/physical term after DINO.

Visual descriptions for Qwen are auto-loaded from the same prompt bank used by DINO:
    7_QueryTasks/llm_parsed/{query_id}/prompt_banks/physical/{term}_prompts.txt

This means maintaining only one set of per-term visual descriptions covers both stages.
Override with --descriptions_file if needed.

Examples:
    python 1.3_Qwen3/run_qwen_query.py --query_id A3 --mode m5 --term runway --save_crops
    python 1.3_Qwen3/run_qwen_query.py --query_id M2 --mode m4 --term skyscraper --limit 20 --save_crops
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_DIR = REPO_ROOT / "1.3_Qwen3"
VERIFY_SCRIPT = QWEN_DIR / "verify_qwen.py"
DEFAULT_LLM_PARSED_ROOT = REPO_ROOT / "7_QueryTasks" / "llm_parsed"
DEFAULT_DINO_ROOT = REPO_ROOT / "1.2_DINO" / "DINO_Results"
DEFAULT_OUTPUT_ROOT = QWEN_DIR / "Qwen_Results"
DEFAULT_PROMPT = QWEN_DIR / "prompt_generic.txt"
DEFAULT_SCHEMA = QWEN_DIR / "output_generic.json"


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def infer_input_csv(dino_root: Path, query_id: str, mode: str, term: str) -> Path:
    return dino_root / query_id / mode / term / f"{query_id.lower()}_{mode}_{term}_dino.csv"


def infer_descriptions_file(parsed_root: Path, query_id: str, term: str) -> Path:
    return parsed_root / query_id / "prompt_banks" / "physical" / f"{term}_prompts.txt"


def infer_negative_descriptions_file(parsed_root: Path, query_id: str, term: str) -> Path:
    return parsed_root / query_id / "prompt_banks" / "physical" / f"{term}_negative.txt"


def infer_purpose_file(parsed_root: Path, query_id: str, term: str) -> Path:
    return parsed_root / query_id / "prompt_banks" / "physical" / f"{term}_purpose.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generic Qwen target verification for one DINO result.")
    parser.add_argument("--query_id", required=True, help="Query ID, e.g. A3.")
    parser.add_argument("--mode", required=True, choices=["m4", "m5"], help="DINO result mode.")
    parser.add_argument("--term", required=True, help="Target physical term, e.g. runway.")
    parser.add_argument("--input_csv", help="Optional manual DINO CSV override.")
    parser.add_argument("--descriptions_file", default="",
                        help="Per-term visual descriptions txt (one per line). "
                             "Defaults to 7_QueryTasks/llm_parsed/{query_id}/prompt_banks/physical/{term}_prompts.txt")
    parser.add_argument("--negative_descriptions_file", default="",
                        help="Per-term negative descriptions txt (one per line). "
                             "Defaults to 7_QueryTasks/llm_parsed/{query_id}/prompt_banks/physical/{term}_negative.txt")
    parser.add_argument("--purpose_file", default="",
                        help="Per-term intended purpose txt. "
                             "Defaults to 7_QueryTasks/llm_parsed/{query_id}/prompt_banks/physical/{term}_purpose.txt")
    parser.add_argument("--parsed_root", default=str(DEFAULT_LLM_PARSED_ROOT))
    parser.add_argument("--dino_root", default=str(DEFAULT_DINO_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--prompt_file", default=str(DEFAULT_PROMPT))
    parser.add_argument("--schema_file", default=str(DEFAULT_SCHEMA))
    parser.add_argument("--model_name", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--crop_expand", type=float, default=0.25,
                        help="Bbox expansion ratio for crop context (default 0.25).")
    parser.add_argument("--save_crops", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Only run first N rows; 0 means all.")
    args = parser.parse_args()

    dino_root = resolve_path(args.dino_root)
    input_csv = resolve_path(args.input_csv) if args.input_csv else infer_input_csv(dino_root, args.query_id, args.mode, args.term)
    if not input_csv.exists():
        raise FileNotFoundError(f"DINO CSV not found: {input_csv}")

    # Resolve descriptions file: explicit override > auto-inferred from prompt bank
    if args.descriptions_file:
        descriptions_file = resolve_path(args.descriptions_file)
    else:
        descriptions_file = infer_descriptions_file(resolve_path(args.parsed_root), args.query_id, args.term)

    if not descriptions_file.exists():
        print(f"[WARN] Descriptions file not found, Qwen will receive no visual hints: {descriptions_file}")
        descriptions_file_str = ""
    else:
        print(f"Descriptions: {descriptions_file}")
        descriptions_file_str = str(descriptions_file)

    # Resolve negative descriptions file: explicit override > auto-inferred
    if args.negative_descriptions_file:
        negative_file = resolve_path(args.negative_descriptions_file)
    else:
        negative_file = infer_negative_descriptions_file(resolve_path(args.parsed_root), args.query_id, args.term)

    if not negative_file.exists():
        print(f"[INFO] Negative descriptions file not found, using generic fallback only: {negative_file}")
        negative_file_str = ""
    else:
        print(f"Negative descriptions: {negative_file}")
        negative_file_str = str(negative_file)

    # Resolve intended purpose file: explicit override > auto-inferred
    if args.purpose_file:
        purpose_file = resolve_path(args.purpose_file)
    else:
        purpose_file = infer_purpose_file(resolve_path(args.parsed_root), args.query_id, args.term)

    if not purpose_file.exists():
        print(f"[INFO] Purpose file not found, falling back to target term only: {purpose_file}")
        purpose_file_str = ""
    else:
        print(f"Purpose: {purpose_file}")
        purpose_file_str = str(purpose_file)

    output_dir = resolve_path(args.output_root) / args.query_id / args.mode / args.term
    output_csv = output_dir / f"{args.query_id.lower()}_{args.mode}_{args.term}_qwen_verified.csv"
    crop_dir = output_dir / "crops"
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        "--input_csv",
        str(input_csv),
        "--output_csv",
        str(output_csv),
        "--prompt_file",
        str(resolve_path(args.prompt_file)),
        "--schema_file",
        str(resolve_path(args.schema_file)),
        "--target_term",
        args.term,
        "--model_name",
        args.model_name,
        "--crop_expand",
        str(args.crop_expand),
        "--limit",
        str(args.limit),
    ]
    if descriptions_file_str:
        cmd.extend(["--descriptions_file", descriptions_file_str])
    if negative_file_str:
        cmd.extend(["--negative_descriptions_file", negative_file_str])
    if purpose_file_str:
        cmd.extend(["--purpose_file", purpose_file_str])
    if args.save_crops:
        cmd.extend(["--save_crops", "--crop_dir", str(crop_dir)])

    print("Running Qwen target verification:")
    print(f"Input CSV:  {input_csv}")
    print(f"Output CSV: {output_csv}")
    if args.save_crops:
        print(f"Crop dir:   {crop_dir}")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
