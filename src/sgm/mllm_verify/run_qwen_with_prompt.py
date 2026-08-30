# python 1.3_Qwen3/run_qwen_with_prompt.py --query_id A3 --mode m5 --term runway --prompt_file 1.3_Qwen3/prompt_runway.txt --limit 20 --save_crops

"""
Run Qwen verification with a user-specified prompt template.

This wrapper is useful for prompt experiments. It keeps outputs separate by
including the prompt file stem in the output CSV name, so different prompt runs
do not overwrite each other.

Examples:
    python 1.3_Qwen3/run_qwen_with_prompt.py --query_id A3 --mode m5 --term runway --prompt_file 1.3_Qwen3/prompt_runway.txt --limit 20 --save_crops
    python 1.3_Qwen3/run_qwen_with_prompt.py --query_id A3 --mode m5 --term runway --prompt_file path/to/another_prompt.txt --output_tag strict_v2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_DIR = REPO_ROOT / "1.3_Qwen3"
VERIFY_SCRIPT = QWEN_DIR / "verify_qwen.py"
DEFAULT_DINO_ROOT = REPO_ROOT / "1.2_DINO" / "DINO_Results"
DEFAULT_OUTPUT_ROOT = QWEN_DIR / "Qwen_Results"
DEFAULT_SCHEMA = QWEN_DIR / "output_generic.json"


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def infer_input_csv(dino_root: Path, query_id: str, mode: str, term: str) -> Path:
    return dino_root / query_id / mode / term / f"{query_id.lower()}_{mode}_{term}_dino.csv"


def safe_tag(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in text.strip())
    return safe.strip("_") or "custom_prompt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen verification with a specified prompt file.")
    parser.add_argument("--query_id", required=True, help="Query ID, e.g. A3.")
    parser.add_argument("--mode", required=True, choices=["m4", "m5"], help="DINO result mode.")
    parser.add_argument("--term", required=True, help="Target physical term, e.g. runway.")
    parser.add_argument("--prompt_file", required=True, help="Prompt txt file to use for Qwen verification.")
    parser.add_argument("--input_csv", help="Optional manual DINO CSV override.")
    parser.add_argument("--output_csv", help="Optional manual output CSV path override.")
    parser.add_argument("--output_tag", help="Optional tag for output filename. Defaults to prompt file stem.")
    parser.add_argument("--dino_root", default=str(DEFAULT_DINO_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--schema_file", default=str(DEFAULT_SCHEMA))
    parser.add_argument("--model_name", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--crop_expand", type=float, default=0.35)
    parser.add_argument("--save_crops", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Only run first N rows; 0 means all.")

    # Optional files are only needed if your custom prompt contains these placeholders.
    parser.add_argument("--descriptions_file", default="", help="Optional file for {{TARGET_DESCRIPTIONS}}.")
    parser.add_argument("--negative_descriptions_file", default="", help="Optional file for {{NEGATIVE_DESCRIPTIONS}}.")
    parser.add_argument("--purpose_file", default="", help="Optional file for {{INTENDED_PURPOSE}}.")
    args = parser.parse_args()

    prompt_file = resolve_path(args.prompt_file)
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    dino_root = resolve_path(args.dino_root)
    input_csv = resolve_path(args.input_csv) if args.input_csv else infer_input_csv(dino_root, args.query_id, args.mode, args.term)
    if not input_csv.exists():
        raise FileNotFoundError(f"DINO CSV not found: {input_csv}")

    output_dir = resolve_path(args.output_root) / args.query_id / args.mode / args.term
    tag = safe_tag(args.output_tag or prompt_file.stem)
    output_csv = resolve_path(args.output_csv) if args.output_csv else (
        output_dir / f"{args.query_id.lower()}_{args.mode}_{args.term}_qwen_{tag}_verified.csv"
    )
    crop_dir = output_dir / f"crops_{tag}"
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(VERIFY_SCRIPT),
        "--input_csv",
        str(input_csv),
        "--output_csv",
        str(output_csv),
        "--prompt_file",
        str(prompt_file),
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

    if args.descriptions_file:
        cmd.extend(["--descriptions_file", str(resolve_path(args.descriptions_file))])
    if args.negative_descriptions_file:
        cmd.extend(["--negative_descriptions_file", str(resolve_path(args.negative_descriptions_file))])
    if args.purpose_file:
        cmd.extend(["--purpose_file", str(resolve_path(args.purpose_file))])
    if args.save_crops:
        cmd.extend(["--save_crops", "--crop_dir", str(crop_dir)])

    print("Running Qwen verification with custom prompt:")
    print(f"Input CSV:   {input_csv}")
    print(f"Prompt file: {prompt_file}")
    print(f"Output CSV:  {output_csv}")
    if args.save_crops:
        print(f"Crop dir:    {crop_dir}")

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
