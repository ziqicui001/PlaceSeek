#  python D:\AAG\Milano_SVI\lang2img\0_M3_Qwen3\M3_Search_Qwen3.py `
#    --input_csv D:\AAG\Milano_SVI\lang2img\0_M1_CLIP\M1_Output\prompts_candidates_baseline_q99_top2mean.csv `
#    --output_csv D:\AAG\Milano_SVI\lang2img\0_M3_Qwen3\qwen_results_2.csv `
#    --prompt_txt D:\AAG\Milano_SVI\lang2img\0_M3_Qwen3\judge_prompt.txt `
#    --schema_json D:\AAG\Milano_SVI\lang2img\0_M3_Qwen3\output_schema.json `
#    --query_txt D:\AAG\Milano_SVI\lang2img\0_M3_Qwen3\query.txt `
#    --image_col best_view_path `
#    --image_root D:\AAG\Milano_SVI\lang2img\0_Dataprocessing `
#    --max_new_tokens 512 `
#    --limit 2

import re
import json
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor


def load_prompt(prompt_path: str):
    return Path(prompt_path).read_text(encoding="utf-8").strip()


def load_query_txt(query_txt_path: str):
    return Path(query_txt_path).read_text(encoding="utf-8").strip()


def load_schema(schema_path: str):
    return json.loads(Path(schema_path).read_text(encoding="utf-8"))


def safe_json_loads(text: str):
    text = text.strip()

    # 1) direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2) strip markdown fences like ```json ... ```
    text_clean = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text_clean = re.sub(r"\s*```\s*$", "", text_clean, flags=re.IGNORECASE)

    try:
        return json.loads(text_clean)
    except Exception:
        pass

    # 3) extract the first plausible {...} block
    match = re.search(r"\{.*\}", text_clean, flags=re.DOTALL)
    if match:
        candidate = match.group(0).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass

    raise ValueError("Could not parse JSON from model output.")


def resolve_image_path(img_path_str: str, image_root: str = None):
    p = Path(str(img_path_str))
    if p.is_file():
        return str(p)

    if image_root is not None:
        p2 = Path(image_root) / p
        if p2.is_file():
            return str(p2)

    return None


def build_query(row_dict, query_col=None, query_text=None, query_txt_value=None):
    if query_text is not None and str(query_text).strip():
        return str(query_text).strip()

    if query_txt_value is not None and str(query_txt_value).strip():
        return str(query_txt_value).strip()

    if query_col and query_col in row_dict and pd.notna(row_dict[query_col]):
        return str(row_dict[query_col]).strip()

    raise ValueError("No valid query source found.")


def normalize_by_schema(value, default_value):
    """
    Normalize model output using the type/range implied by the schema default.
    """
    if value is None:
        return None

    # string
    if isinstance(default_value, str):
        return str(value).strip()

    # list
    if isinstance(default_value, list):
        if isinstance(value, list):
            cleaned = []
            for item in value:
                s = str(item).strip()
                if s:
                    cleaned.append(s)
            return cleaned

        if isinstance(value, str):
            text = value.strip()

            # try JSON list string first
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass

            # split by common delimiters
            parts = re.split(r"[;,|\n]+", text)
            parts = [p.strip(" -•\t\r\n") for p in parts if p.strip(" -•\t\r\n")]
            if parts:
                return parts

            return [text] if text else []

        return [str(value).strip()] if str(value).strip() else []

    # int
    if isinstance(default_value, int) and not isinstance(default_value, bool):
        try:
            x = float(value)
            if 0.0 <= x <= 1.0 and default_value == 0:
                return int(round(x * 100))
            return int(round(x))
        except Exception:
            return None

    # float
    if isinstance(default_value, float):
        try:
            x = float(value)
            if x > 1.0:
                x = x / 100.0
            x = max(0.0, min(1.0, x))
            return round(x, 4)
        except Exception:
            return None

    return value


def normalize_field(field_name, value, default_value):
    """
    Slightly smarter field-specific normalization.
    """
    if value is None:
        return None

    if field_name == "reason_short":
        text = str(value).strip()
        m = re.split(r"(?<=[.!?])\s+", text)
        if m and m[0]:
            first = m[0].strip()
            return first[:300]
        return text[:300]

    if field_name == "overall_score":
        try:
            x = float(value)
            if 0.0 <= x <= 1.0:
                x *= 100.0
            x = max(0.0, min(100.0, x))
            return int(round(x))
        except Exception:
            return None

    if field_name.endswith("_score") and field_name != "overall_score":
        try:
            x = float(value)
            if x > 1.0:
                x /= 100.0
            x = max(0.0, min(1.0, x))
            return round(x, 4)
        except Exception:
            return None

    if field_name.endswith("_label"):
        try:
            x = float(value)
            return 1 if x >= 0.5 else 0
        except Exception:
            v = str(value).strip().lower()
            if v in {"yes", "true", "match"}:
                return 1
            if v in {"no", "false", "not_match"}:
                return 0
            return None

    return normalize_by_schema(value, default_value)


def apply_schema(parsed: dict, schema: dict):
    cleaned = {}
    status_flags = []

    for field_name, default_value in schema.items():
        raw_value = parsed.get(field_name, default_value)
        cleaned_value = normalize_field(field_name, raw_value, default_value)

        if field_name not in parsed:
            status_flags.append(f"missing_{field_name}")

        if field_name.endswith("_score") and field_name != "overall_score":
            try:
                if raw_value is not None and float(raw_value) > 1.0:
                    status_flags.append(f"scaled_{field_name}")
            except Exception:
                pass

        if isinstance(default_value, list) and raw_value is not None and not isinstance(raw_value, list):
            status_flags.append(f"repaired_list_{field_name}")

        cleaned[field_name] = cleaned_value

    deduped_flags = []
    seen = set()
    for f in status_flags:
        if f not in seen:
            deduped_flags.append(f)
            seen.add(f)

    status = "ok" if not deduped_flags else "ok|" + "|".join(deduped_flags)
    return cleaned, status


def flatten_for_csv(cleaned: dict):
    """
    Convert nested/list fields into CSV-safe values.
    """
    flat = {}
    for k, v in cleaned.items():
        if isinstance(v, (list, dict)):
            flat[k] = json.dumps(v, ensure_ascii=False)
        else:
            flat[k] = v
    return flat


def run_single_inference(model, processor, image_path: str, prompt_text: str, max_new_tokens: int = 256):
    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return output_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--prompt_txt", type=str, required=True)
    parser.add_argument("--schema_json", type=str, required=True)

    parser.add_argument("--image_col", type=str, default="best_view_path")
    parser.add_argument("--query_col", type=str, default="prompt_best")
    parser.add_argument("--query_text", type=str, default=None)
    parser.add_argument("--query_txt", type=str, default=None)
    parser.add_argument("--image_root", type=str, default=None)

    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    print("Loading CSV...")
    df = pd.read_csv(args.input_csv)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    print("Loading prompt...")
    prompt_template = load_prompt(args.prompt_txt)

    print("Loading schema...")
    output_schema = load_schema(args.schema_json)
    dynamic_fields = list(output_schema.keys())

    query_txt_value = None
    if args.query_txt is not None and str(args.query_txt).strip():
        print("Loading query from txt...")
        query_txt_value = load_query_txt(args.query_txt)
        print("Loaded query from txt:", query_txt_value)

    print("Dynamic output fields:", dynamic_fields)

    print("Loading model...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = model.to("cuda")
    model.eval()

    results = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Qwen3-VL judging"):
        row_dict = row.to_dict()
        out = dict(row_dict)

        query = None
        raw_output = None

        try:
            query = build_query(
                row_dict,
                query_col=args.query_col,
                query_text=args.query_text,
                query_txt_value=query_txt_value,
            )

            schema_text = json.dumps(output_schema, ensure_ascii=False, indent=2)

            final_prompt = (
                prompt_template.replace("{QUERY}", query)
                + "\n\nReturn ONLY valid JSON using exactly this schema:\n"
                + schema_text
                + "\n\nDo not include any extra keys."
                + "\nDo not write any text before or after the JSON object."
                + "\nIf uncertain, still return the full JSON object with best-effort values."
            )

            img_path_raw = row_dict.get(args.image_col)
            if img_path_raw is None or pd.isna(img_path_raw):
                raise FileNotFoundError(f"Missing image path in column {args.image_col}")

            image_path = resolve_image_path(img_path_raw, args.image_root)
            if image_path is None:
                raise FileNotFoundError(f"Image not found: {img_path_raw}")

            raw_output = run_single_inference(
                model=model,
                processor=processor,
                image_path=image_path,
                prompt_text=final_prompt,
                max_new_tokens=args.max_new_tokens,
            )

            parsed = safe_json_loads(raw_output)
            cleaned, status = apply_schema(parsed, output_schema)
            flat_cleaned = flatten_for_csv(cleaned)

            for field_name in dynamic_fields:
                out[f"qwen_{field_name}"] = flat_cleaned.get(field_name)

            out["qwen_query_used"] = query
            out["qwen_raw_text"] = raw_output
            out["qwen_raw_json"] = json.dumps(parsed, ensure_ascii=False)
            out["qwen_status"] = status

        except Exception as e:
            for field_name in dynamic_fields:
                out[f"qwen_{field_name}"] = None
            out["qwen_query_used"] = query
            out["qwen_raw_text"] = raw_output
            out["qwen_raw_json"] = None
            out["qwen_status"] = f"error: {e}"

        results.append(out)

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()