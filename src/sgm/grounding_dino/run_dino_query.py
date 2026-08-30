# python 1.2_DINO/run_dino_query.py --mode m5 --query_id M4 --term bench
# python 1.2_DINO/run_dino_query.py --mode m4 --query_id M2 --all_terms
# python 1.2_DINO/run_dino_query.py --mode m5 --query_id t1 --all_terms
"""
Run GroundingDINO filtering for one query and its physical prompt banks.

Modes follow the current script column contracts:

- m4: input comes from 1.1_retrieval_Openclip/Search_CLIP.py results.
      It uses M4_DINO_on_views.py and expects `best_view_score`.

- m5: input comes from 0_M1_CLIP/M1_Search_OpenCLIP.py results.
      It uses M5_DINO_on_views.py and expects `score_bank_top2mean`.

Examples:
    # DINO on physical-CLIP retrieval result for M2/skyscraper
    python 1.2_DINO/run_dino_query.py --mode m4 --query_id M2 --term skyscraper

    # DINO on M1 original-query baseline candidates for M2/skyscraper
    python 1.2_DINO/run_dino_query.py --mode m5 --query_id M2 --term skyscraper

    # Run all physical terms parsed for M2
    python 1.2_DINO/run_dino_query.py --mode m4 --query_id M2 --all_terms
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DINO_DIR = REPO_ROOT / "1.2_DINO"
M4_SCRIPT = DINO_DIR / "M4_DINO_on_views.py"
M5_SCRIPT = DINO_DIR / "M5_DINO_on_views.py"

DEFAULT_LLM_PARSED_ROOT = REPO_ROOT / "7_QueryTasks" / "llm_parsed"
DEFAULT_CLIP_RETRIEVAL_ROOT = REPO_ROOT / "1.1_retrieval_Openclip" / "retrieval_results"
DEFAULT_M1_RESULTS_ROOT = REPO_ROOT / "0_M1_CLIP" / "M1_Results"
DEFAULT_OUTPUT_ROOT = DINO_DIR / "DINO_Results"
DEFAULT_IMAGE_ROOT = REPO_ROOT / "0_Dataprocessing"
DEFAULT_CONFIG = Path(r"D:\AAG\DINO\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py")
DEFAULT_WEIGHTS = Path(r"D:\AAG\DINO\weights\groundingdino_swint_ogc.pth")


def safe_term_from_prompt_file(prompt_file: Path) -> str:
    term = prompt_file.stem
    if term.endswith("_prompts"):
        term = term[: -len("_prompts")]
    return term


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def physical_prompt_files(query_id: str, parsed_root: Path, term: str | None, all_terms: bool) -> list[Path]:
    prompt_dir = parsed_root / query_id / "prompt_banks" / "physical"
    if term:
        path = prompt_dir / f"{term}_prompts.txt"
        if not path.exists():
            raise FileNotFoundError(f"Physical prompt file not found: {path}")
        return [path]

    files = sorted(prompt_dir.glob("*_prompts.txt"))
    if not files:
        raise FileNotFoundError(f"No physical prompt files found in: {prompt_dir}")
    if not all_terms and len(files) > 1:
        names = ", ".join(safe_term_from_prompt_file(path) for path in files)
        raise ValueError(f"Multiple physical terms found ({names}). Pass --term TERM or --all_terms.")
    return files


def infer_m4_input_csv(query_id: str, term: str, clip_root: Path, q: int) -> Path:
    return (
        clip_root
        / query_id
        / "physical"
        / term
        / f"{query_id.lower()}_physical_{term}_pano_ranked_baseline_q{q}.csv"
    )


def infer_m5_input_csv(query_id: str, m1_root: Path, q: int) -> Path:
    return m1_root / query_id / f"{query_id.lower()}_candidates_baseline_q{q}_top2mean.csv"


def run_one(prompt_file: Path, args: argparse.Namespace) -> None:
    query_id = args.query_id
    term = safe_term_from_prompt_file(prompt_file)
    q = int(args.baseline_quantile * 100)

    output_dir = resolve_path(args.output_root) / query_id / args.mode / term
    output_csv = output_dir / f"{query_id.lower()}_{args.mode}_{term}_dino.csv"
    fail_log = output_dir / f"{query_id.lower()}_{args.mode}_{term}_dino_failures.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_csv:
        input_csv = resolve_path(args.input_csv)
    elif args.mode == "m4":
        input_csv = infer_m4_input_csv(query_id, term, resolve_path(args.clip_retrieval_root), q)
    else:
        input_csv = infer_m5_input_csv(query_id, resolve_path(args.m1_results_root), q)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    script = M4_SCRIPT if args.mode == "m4" else M5_SCRIPT
    cmd = [
        sys.executable,
        str(script),
        "--input_csv",
        str(input_csv),
        "--output_csv",
        str(output_csv),
        "--prompt_file",
        str(prompt_file),
        "--image_root",
        str(resolve_path(args.image_root)),
        "--config",
        str(resolve_path(args.config)),
        "--weights",
        str(resolve_path(args.weights)),
        "--device",
        args.device,
        "--box_threshold",
        str(args.box_threshold),
        "--text_threshold",
        str(args.text_threshold),
        "--fail_log",
        str(fail_log),
    ]
    if args.max_rows is not None:
        cmd.extend(["--max_rows", str(args.max_rows)])

    print(f"\n=== DINO {args.mode.upper()}: {query_id} / {term} ===")
    print(f"Input CSV:   {input_csv}")
    print(f"Prompt file: {prompt_file}")
    print(f"Output CSV:  {output_csv}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M4/M5 DINO filtering with query-level output folders.")
    parser.add_argument("--mode", required=True, choices=["m4", "m5"])
    parser.add_argument("--query_id", required=True, help="Query ID, e.g. M2.")
    parser.add_argument("--term", help="Physical term, e.g. skyscraper. If omitted, use --all_terms for all.")
    parser.add_argument("--all_terms", action="store_true", help="Run every physical prompt bank for this query.")
    parser.add_argument("--input_csv", help="Optional manual input CSV override.")
    parser.add_argument("--parsed_root", default=str(DEFAULT_LLM_PARSED_ROOT))
    parser.add_argument("--clip_retrieval_root", default=str(DEFAULT_CLIP_RETRIEVAL_ROOT))
    parser.add_argument("--m1_results_root", default=str(DEFAULT_M1_RESULTS_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--image_root", default=str(DEFAULT_IMAGE_ROOT))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--box_threshold", type=float, default=0.35)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--baseline_quantile", type=float, default=0.99)
    parser.add_argument("--max_rows", type=int, help="Debug limit; omit for all rows.")
    args = parser.parse_args()

    prompt_files = physical_prompt_files(
        query_id=args.query_id,
        parsed_root=resolve_path(args.parsed_root),
        term=args.term,
        all_terms=args.all_terms,
    )
    for prompt_file in prompt_files:
        run_one(prompt_file, args)


if __name__ == "__main__":
    main()
