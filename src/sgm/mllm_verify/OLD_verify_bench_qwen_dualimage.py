# # -*- coding: utf-8 -*-
# """
# verify_bench_qwen_dualimage.py

# 用途：
# - 读取 DINO pano-level CSV
# - 每行从 bboxes_json 中取 score 最高的主框
# - 从原图裁剪该 bbox（可扩边）
# - 将【crop图 + 原图】同时送给 Qwen/Qwen3-VL-2B-Instruct 判断是否为 bench
# - 输出新 CSV，不剔除原图，只新增判断结果

# 示例命令（PowerShell）：
# python verify_bench_qwen_dualimage.py `
#   --input_csv "D:\AAG\Milano_SVI\lang2img\your_input.csv" `
#   --output_csv "D:\AAG\Milano_SVI\lang2img\your_output_qwen_dual.csv" `
#   --prompt_file "D:\AAG\Milano_SVI\lang2img\1.3_Clean\prompt_bench_verify_dual.txt" `
#   --schema_file "D:\AAG\Milano_SVI\lang2img\1.3_Clean\bench_verify_schema.json" `
#   --model_name "Qwen/Qwen3-VL-2B-Instruct" `
#   --crop_expand 0.35 `
#   --save_crops `
#   --crop_dir "D:\AAG\Milano_SVI\lang2img\qwen_crops_test" `
#   --limit 5
# """

import os
import re
import ast
import json
import math
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText
    MODEL_CLASS = AutoModelForImageTextToText
except Exception:
    try:
        from transformers import AutoModelForVision2Seq
        MODEL_CLASS = AutoModelForVision2Seq
    except Exception:
        from transformers import AutoModelForCausalLM
        MODEL_CLASS = AutoModelForCausalLM


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_bboxes_json(s):
    if pd.isna(s):
        return []

    if isinstance(s, list):
        return s

    s = str(s).strip()
    if not s:
        return []

    try:
        data = json.loads(s)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    try:
        data = ast.literal_eval(s)
        if isinstance(data, list):
            return data
    except Exception:
        pass

    return []


def pick_main_bbox(bboxes):
    if not bboxes:
        return None

    def safe_score(b):
        try:
            return float(b.get("score", -1))
        except Exception:
            return -1

    return max(bboxes, key=safe_score)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def expand_bbox(x1, y1, x2, y2, img_w, img_h, expand_ratio=0.35):
    bw = x2 - x1
    bh = y2 - y1

    ex = bw * expand_ratio
    ey = bh * expand_ratio

    nx1 = clamp(int(math.floor(x1 - ex)), 0, img_w - 1)
    ny1 = clamp(int(math.floor(y1 - ey)), 0, img_h - 1)
    nx2 = clamp(int(math.ceil(x2 + ex)), 1, img_w)
    ny2 = clamp(int(math.ceil(y2 + ey)), 1, img_h)

    if nx2 <= nx1:
        nx2 = min(img_w, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(img_h, ny1 + 1)

    return nx1, ny1, nx2, ny2


def crop_main_bbox(img_path, bbox, expand_ratio=0.35):
    image = Image.open(img_path).convert("RGB")
    img_w, img_h = image.size

    x1 = float(bbox["x1"])
    y1 = float(bbox["y1"])
    x2 = float(bbox["x2"])
    y2 = float(bbox["y2"])

    x1, y1, x2, y2 = expand_bbox(x1, y1, x2, y2, img_w, img_h, expand_ratio)
    crop = image.crop((x1, y1, x2, y2))

    return image, crop, (x1, y1, x2, y2)


def build_user_prompt(prompt_template: str, schema_dict: dict) -> str:
    schema_str = json.dumps(schema_dict, ensure_ascii=False, indent=2)
    return prompt_template.replace("{{JSON_SCHEMA}}", schema_str)


def extract_first_json_block(text: str):
    if not text:
        return None

    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    fence_pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
    m = fence_pattern.search(text)
    if m:
        candidate = m.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            pass

    return None


def normalize_output(obj):
    out = {
        "is_bench": "uncertain",
        "confidence": None,
        "reason": "",
    }

    if not isinstance(obj, dict):
        return out

    is_bench = str(obj.get("is_bench", "uncertain")).strip().lower()
    if is_bench not in {"yes", "no", "uncertain"}:
        is_bench = "uncertain"

    conf = obj.get("confidence", None)
    try:
        conf = float(conf)
        conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = None

    reason = str(obj.get("reason", "")).strip()

    out["is_bench"] = is_bench
    out["confidence"] = conf
    out["reason"] = reason
    return out


class QwenBenchVerifier:
    def __init__(self, model_name: str, device: str = None, max_new_tokens: int = 180):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[INFO] Loading processor from: {model_name}")
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        print(f"[INFO] Loading model from: {model_name}")
        if self.device == "cuda":
            self.model = MODEL_CLASS.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                device_map="auto",
            )
        else:
            self.model = MODEL_CLASS.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            ).to(self.device)

        self.model.eval()

    @torch.inference_mode()
    def infer_one(self, crop_image: Image.Image, full_image: Image.Image, user_prompt: str) -> str:
        """
        双图输入：
        - 第一张图：crop 图
        - 第二张图：原图
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": crop_image},
                    {"type": "image", "image": full_image},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ]

        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[prompt_text],
            images=[crop_image, full_image],
            padding=True,
            return_tensors="pt"
        )

        if self.device == "cuda":
            inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        else:
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = generated_ids[:, input_len:]
        output_text = self.processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]

        return output_text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--schema_file", type=str, required=True)
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="Qwen VL model id or local path"
    )
    parser.add_argument("--crop_expand", type=float, default=0.35)
    parser.add_argument("--save_crops", action="store_true")
    parser.add_argument("--crop_dir", type=str, default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    prompt_template = load_text(args.prompt_file)
    schema_dict = load_json(args.schema_file)
    user_prompt = build_user_prompt(prompt_template, schema_dict)

    if args.save_crops:
        if not args.crop_dir:
            raise ValueError("使用 --save_crops 时，必须提供 --crop_dir")
        Path(args.crop_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)

    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    verifier = QwenBenchVerifier(model_name=args.model_name)

    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Verifying bbox crops with Qwen dual-image"):
        out_row = row.to_dict()

        out_row["qwen_bbox_status"] = ""
        out_row["qwen_crop_path"] = ""
        out_row["qwen_is_bench"] = ""
        out_row["qwen_confidence"] = None
        out_row["qwen_reason"] = ""
        out_row["qwen_raw_response"] = ""
        out_row["qwen_json_ok"] = 0

        try:
            img_path = str(row["img_path"])
            if not os.path.isfile(img_path):
                out_row["qwen_bbox_status"] = f"image_not_found: {img_path}"
                results.append(out_row)
                continue

            bboxes = parse_bboxes_json(row.get("bboxes_json", ""))
            if not bboxes:
                out_row["qwen_bbox_status"] = "no_bbox_in_bboxes_json"
                results.append(out_row)
                continue

            main_bbox = pick_main_bbox(bboxes)
            if main_bbox is None:
                out_row["qwen_bbox_status"] = "failed_to_pick_main_bbox"
                results.append(out_row)
                continue

            full_img, crop_img, crop_xyxy = crop_main_bbox(
                img_path=img_path,
                bbox=main_bbox,
                expand_ratio=args.crop_expand
            )

            x1, y1, x2, y2 = crop_xyxy
            out_row["qwen_main_bbox_x1"] = x1
            out_row["qwen_main_bbox_y1"] = y1
            out_row["qwen_main_bbox_x2"] = x2
            out_row["qwen_main_bbox_y2"] = y2
            out_row["qwen_main_bbox_score"] = main_bbox.get("score", None)
            out_row["qwen_main_bbox_label"] = main_bbox.get("label", "")
            out_row["qwen_main_bbox_area_ratio"] = main_bbox.get("area_ratio", None)

            if args.save_crops:
                pano_id = str(row.get("pano_id", f"row_{idx}"))
                best_yaw = str(row.get("best_yaw", "na"))
                crop_name = f"{idx:06d}_{pano_id}_{best_yaw}_crop.jpg"
                crop_path = str(Path(args.crop_dir) / crop_name)
                crop_img.save(crop_path, quality=95)
                out_row["qwen_crop_path"] = crop_path

            raw_text = verifier.infer_one(crop_img, full_img, user_prompt)
            out_row["qwen_raw_response"] = raw_text

            parsed = extract_first_json_block(raw_text)
            norm = normalize_output(parsed)

            if parsed is not None:
                out_row["qwen_json_ok"] = 1

            out_row["qwen_is_bench"] = norm["is_bench"]
            out_row["qwen_confidence"] = norm["confidence"]
            out_row["qwen_reason"] = norm["reason"]
            out_row["qwen_bbox_status"] = "ok"

        except Exception as e:
            out_row["qwen_bbox_status"] = f"error: {repr(e)}"

        results.append(out_row)

    out_df = pd.DataFrame(results)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] saved to: {args.output_csv}")


if __name__ == "__main__":
    main()