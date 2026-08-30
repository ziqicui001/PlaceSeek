# python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench tree --methods all --max_rows 20 --qwen_limit 20
# python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench tree --methods all --max_rows 20 --qwen_limit 20
# python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements graffiti pedestrian shaded_area --methods all --max_rows 20 --qwen_limit 20
# python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements shaded_area --methods all
"""
Run the Semantic Grounded Module ablation experiment.

Methods:
  - clip_only: OpenCLIP prompt-bank retrieval.
  - clip_dino: CLIP candidates reranked/annotated by GroundingDINO evidence.
  - clip_dino_qwen: DINO evidence verified by Qwen3-VL on cropped boxes.

Example:
  python 8_Ablation_SemanticGrounded/scripts/run_all_ablation.py --elements bench tree --methods all --max_rows 20 --qwen_limit 20
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
ABLATION_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[2]

DEFAULT_PROMPT_DIR = ABLATION_ROOT / "prompts" / "physical"
DEFAULT_CONFIG = ABLATION_ROOT / "configs" / "ablation_config.json"
DEFAULT_RESULTS_ROOT = ABLATION_ROOT / "results"

CLIP_SCRIPT = REPO_ROOT / "1.1_retrieval_Openclip" / "Search_CLIP.py"
DINO_SCRIPT = REPO_ROOT / "1.2_DINO" / "M4_DINO_on_views.py"
QWEN_SCRIPT = REPO_ROOT / "1.3_Qwen3" / "verify_qwen.py"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def term_from_prompt_file(prompt_file: Path) -> str:
    term = prompt_file.stem
    if term.endswith("_prompts"):
        term = term[: -len("_prompts")]
    return term


def discover_prompt_files(prompt_dir: Path, elements: list[str] | None) -> list[Path]:
    if elements:
        files = []
        for element in elements:
            prompt_file = prompt_dir / f"{element}_prompts.txt"
            if not prompt_file.exists():
                raise FileNotFoundError(f"Prompt bank not found: {prompt_file}")
            files.append(prompt_file)
        return files

    files = sorted(prompt_dir.glob("*_prompts.txt"))
    if not files:
        raise FileNotFoundError(f"No prompt banks found in: {prompt_dir}")
    return files


def run_cmd(cmd: list[str]) -> None:
    print("\n" + " ".join(f'"{part}"' if " " in part else part for part in cmd))
    subprocess.run(cmd, check=True)


def clip_raw_csv(term: str, result_dir: Path, baseline_quantile: float) -> Path:
    q = int(baseline_quantile * 100)
    return result_dir / f"{term}_pano_ranked_baseline_q{q}.csv"


def run_clip_only(term: str, prompt_file: Path, result_dir: Path, config: dict, args: argparse.Namespace) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    ranking_csv = result_dir / "ranking.csv"
    raw_csv = clip_raw_csv(term, result_dir, float(config["baseline_quantile"]))

    if args.reuse_existing and ranking_csv.exists():
        print(f"[reuse] CLIP only: {ranking_csv}")
        return ranking_csv

    clip_cfg = config["clip"]
    cmd = [
        sys.executable,
        str(CLIP_SCRIPT),
        "--emb_mmap",
        str(resolve_path(clip_cfg["emb_mmap"])),
        "--shape_json",
        str(resolve_path(clip_cfg["shape_json"])),
        "--meta_csv",
        str(resolve_path(clip_cfg["meta_csv"])),
        "--views_dir",
        str(resolve_path(clip_cfg["views_dir"])),
        "--prompt_file",
        str(prompt_file),
        "--baseline_n",
        str(config["baseline_n"]),
        "--baseline_quantile",
        str(config["baseline_quantile"]),
        "--batch_size",
        str(config["batch_size"]),
        "--device",
        args.device or config["device"],
        "--out_dir",
        str(result_dir),
        "--run_tag",
        term,
    ]
    if bool(config.get("amp", False)) and not args.no_amp:
        cmd.append("--amp")

    print(f"\n=== CLIP only: {term} ===")
    run_cmd(cmd)

    if not raw_csv.exists():
        raise FileNotFoundError(f"Expected CLIP output not found: {raw_csv}")
    shutil.copyfile(raw_csv, ranking_csv)
    return ranking_csv


def run_clip_dino(term: str, prompt_file: Path, clip_csv: Path, result_dir: Path, config: dict, args: argparse.Namespace) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    ranking_csv = result_dir / "ranking.csv"
    fail_log = result_dir / "dino_failures.csv"

    if args.reuse_existing and ranking_csv.exists():
        print(f"[reuse] CLIP + DINO: {ranking_csv}")
        return ranking_csv

    dino_cfg = config["dino"]
    cmd = [
        sys.executable,
        str(DINO_SCRIPT),
        "--input_csv",
        str(clip_csv),
        "--output_csv",
        str(ranking_csv),
        "--prompt_file",
        str(prompt_file),
        "--image_root",
        str(resolve_path(config["image_root"])),
        "--config",
        str(resolve_path(dino_cfg["config"])),
        "--weights",
        str(resolve_path(dino_cfg["weights"])),
        "--device",
        args.device or config["device"],
        "--box_threshold",
        str(dino_cfg["box_threshold"]),
        "--text_threshold",
        str(dino_cfg["text_threshold"]),
        "--fail_log",
        str(fail_log),
    ]
    if args.max_rows is not None:
        cmd.extend(["--max_rows", str(args.max_rows)])

    print(f"\n=== CLIP + DINO: {term} ===")
    run_cmd(cmd)
    return ranking_csv


def run_clip_dino_qwen(term: str, dino_csv: Path, result_dir: Path, config: dict, args: argparse.Namespace) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    ranking_csv = result_dir / "ranking.csv"
    crop_dir = result_dir / "crops"

    if args.reuse_existing and ranking_csv.exists():
        print(f"[reuse] CLIP + DINO + Qwen: {ranking_csv}")
        return ranking_csv

    qwen_cfg = config["qwen"]
    cmd = [
        sys.executable,
        str(QWEN_SCRIPT),
        "--input_csv",
        str(dino_csv),
        "--output_csv",
        str(ranking_csv),
        "--prompt_file",
        str(resolve_path(qwen_cfg["prompt_file"])),
        "--schema_file",
        str(resolve_path(qwen_cfg["schema_file"])),
        "--target_term",
        term.replace("_", " "),
        "--model_name",
        args.qwen_model or qwen_cfg["model_name"],
        "--crop_expand",
        str(qwen_cfg["crop_expand"]),
        "--limit",
        str(args.qwen_limit or 0),
    ]
    if bool(qwen_cfg.get("save_crops", True)):
        cmd.extend(["--save_crops", "--crop_dir", str(crop_dir)])

    print(f"\n=== CLIP + DINO + Qwen: {term} ===")
    run_cmd(cmd)
    return ranking_csv


def parse_methods(value: str) -> set[str]:
    if value == "all":
        return {"clip_only", "clip_dino", "clip_dino_qwen"}
    methods = {item.strip() for item in value.split(",") if item.strip()}
    valid = {"clip_only", "clip_dino", "clip_dino_qwen"}
    unknown = methods - valid
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}. Valid: {sorted(valid)}")
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PlaceSeek Semantic Grounded Module ablation.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--prompt_dir", default=str(DEFAULT_PROMPT_DIR))
    parser.add_argument("--results_root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--elements", nargs="+", help="Element names without _prompts.txt, e.g. bench tree.")
    parser.add_argument("--methods", default="all", help="all or comma-separated: clip_only,clip_dino,clip_dino_qwen")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Override config device.")
    parser.add_argument("--no_amp", action="store_true", help="Disable CLIP AMP even if config enables it.")
    parser.add_argument("--max_rows", type=int, help="Debug limit for DINO rows.")
    parser.add_argument("--qwen_limit", type=int, default=0, help="Only verify first N DINO rows; 0 means all.")
    parser.add_argument("--qwen_model", help="Override Qwen model name/path.")
    parser.add_argument("--reuse_existing", action="store_true", help="Skip a stage if its ranking.csv already exists.")
    args = parser.parse_args()

    config = load_config(resolve_path(args.config))
    prompt_dir = resolve_path(args.prompt_dir)
    results_root = resolve_path(args.results_root)
    methods = parse_methods(args.methods)
    prompt_files = discover_prompt_files(prompt_dir, args.elements)

    for prompt_file in prompt_files:
        term = term_from_prompt_file(prompt_file)
        term_root = results_root / term

        clip_csv = run_clip_only(
            term=term,
            prompt_file=prompt_file,
            result_dir=term_root / "clip_only",
            config=config,
            args=args,
        )

        dino_csv = None
        if "clip_dino" in methods or "clip_dino_qwen" in methods:
            dino_csv = run_clip_dino(
                term=term,
                prompt_file=prompt_file,
                clip_csv=clip_csv,
                result_dir=term_root / "clip_dino",
                config=config,
                args=args,
            )

        if "clip_dino_qwen" in methods:
            if dino_csv is None:
                raise RuntimeError("Qwen stage requires DINO output.")
            run_clip_dino_qwen(
                term=term,
                dino_csv=dino_csv,
                result_dir=term_root / "clip_dino_qwen",
                config=config,
                args=args,
            )

        if methods == {"clip_only"}:
            print(f"[done] {term}: CLIP only -> {clip_csv}")
        else:
            print(f"[done] {term}: {term_root}")


if __name__ == "__main__":
    main()
