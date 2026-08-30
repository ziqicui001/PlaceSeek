# python 2.1_PP2CLIP/fix_qwen_raw_response_fields.py --input_csv 2.1_PP2CLIP/PP2CLIP_Results/M2/m5/skyscraper/m2_m5_skyscraper_pp2clip_affective_scores.csv --in_place

"""
Repair Qwen parsed columns from qwen_raw_response.

Some Qwen outputs are valid JSON but wrapped in markdown fences, and some put the
actual values under a copied JSON-schema-like `properties` object. This script
re-parses qwen_raw_response and backfills qwen_confidence, qwen_reason, and the
generic target label column without re-running Qwen.
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip() == ""


def is_blank_or_uncertain(value: Any) -> bool:
    if is_blank(value):
        return True
    return str(value).strip().lower() == "uncertain"


def json_candidates(text: str) -> list[str]:
    text = text.strip()
    candidates: list[str] = []

    if text:
        candidates.append(text)

    fence_pattern = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
    candidates.extend(match.group(1).strip() for match in fence_pattern.finditer(text))

    # Extract balanced JSON object candidates, handling braces inside strings.
    starts = [idx for idx, char in enumerate(text) if char == "{"]
    for start in starts:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : idx + 1])
                    break

    seen = set()
    unique_candidates = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique_candidates.append(candidate)
    return unique_candidates


def extract_first_json_object(text: Any) -> dict[str, Any] | None:
    if is_blank(text):
        return None

    for candidate in json_candidates(str(text)):
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def normalize_qwen_object(obj: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "is_target": "uncertain",
        "confidence": None,
        "reason": "",
    }
    if not isinstance(obj, dict):
        return out

    # Qwen sometimes echoes a JSON-schema wrapper:
    # {"type": "object", "properties": {"is_target": "yes", ...}}
    props = obj.get("properties")
    if "is_target" not in obj and "is_bench" not in obj and isinstance(props, dict):
        if any(key in props for key in ("is_target", "is_bench", "confidence", "reason")):
            obj = props

    label = str(obj.get("is_target", obj.get("is_bench", "uncertain"))).strip().lower()
    if label not in {"yes", "no", "uncertain"}:
        label = "uncertain"

    confidence = obj.get("confidence")
    try:
        confidence = float(confidence)
        confidence = max(0.0, min(1.0, confidence))
    except Exception:
        confidence = None

    reason = str(obj.get("reason", "")).strip()

    out["is_target"] = label
    out["confidence"] = confidence
    out["reason"] = reason
    return out


def choose_target_column(fieldnames: list[str]) -> str | None:
    if "qwen_is_target" in fieldnames:
        return "qwen_is_target"
    if "qwen_is_bench" in fieldnames:
        return "qwen_is_bench"
    return None


def repair_rows(rows: list[dict[str, str]], fieldnames: list[str], overwrite: bool) -> tuple[list[dict[str, str]], dict[str, int]]:
    if "qwen_raw_response" not in fieldnames:
        raise ValueError("Input CSV does not contain qwen_raw_response.")

    repaired = [dict(row) for row in rows]
    target_col = choose_target_column(fieldnames)
    stats = {
        "rows": len(repaired),
        "parsed_raw_response": 0,
        "filled_target": 0,
        "filled_confidence": 0,
        "filled_reason": 0,
        "marked_json_ok": 0,
    }

    for row in repaired:
        obj = extract_first_json_object(row.get("qwen_raw_response"))
        if obj is None:
            continue

        normalized = normalize_qwen_object(obj)
        stats["parsed_raw_response"] += 1

        if target_col:
            current = row.get(target_col)
            if overwrite or is_blank_or_uncertain(current):
                row[target_col] = str(normalized["is_target"])
                stats["filled_target"] += 1

        if "qwen_confidence" in fieldnames and normalized["confidence"] is not None:
            current = row.get("qwen_confidence")
            if overwrite or is_blank(current):
                row["qwen_confidence"] = str(normalized["confidence"])
                stats["filled_confidence"] += 1

        if "qwen_reason" in fieldnames and normalized["reason"]:
            current = row.get("qwen_reason")
            if overwrite or is_blank(current):
                row["qwen_reason"] = str(normalized["reason"])
                stats["filled_reason"] += 1

        if "qwen_json_ok" in fieldnames:
            current = row.get("qwen_json_ok")
            if overwrite or is_blank(current):
                row["qwen_json_ok"] = "1"
                stats["marked_json_ok"] += 1

    return repaired, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Repair Qwen columns from qwen_raw_response in an existing CSV.")
    parser.add_argument("--input_csv", required=True, help="CSV to repair.")
    parser.add_argument("--output_csv", help="Output CSV. Defaults to *_qwen_fixed.csv unless --in_place is used.")
    parser.add_argument("--in_place", action="store_true", help="Overwrite input CSV after creating a .bak copy.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing non-empty parsed Qwen fields.")
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    if args.in_place:
        output_csv = input_csv
        backup_csv = input_csv.with_suffix(input_csv.suffix + ".bak")
        shutil.copy2(input_csv, backup_csv)
        print(f"[INFO] Backup saved: {backup_csv}")
    else:
        output_csv = Path(args.output_csv) if args.output_csv else input_csv.with_name(f"{input_csv.stem}_qwen_fixed{input_csv.suffix}")

    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {input_csv}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    repaired, stats = repair_rows(rows, fieldnames, overwrite=args.overwrite)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(repaired)

    print(f"[DONE] Saved: {output_csv}")
    for key, value in stats.items():
        print(f"[INFO] {key}: {value}")


if __name__ == "__main__":
    main()
